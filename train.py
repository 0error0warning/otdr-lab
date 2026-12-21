"""Train matched raw and difference CNNs on a fixed training-internal split."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.io import savemat
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cascade import PAIRS, aggregate, align, sha256, write_csvs
from evaluate import score, score_matrix
from model import SHAPE, load_signal, network, preprocess
from split import FOLDERS, describe, fingerprint, group, verified_plan


class TraceWindows(Dataset):
    def __init__(self, data, keys, labels):
        self.data = data
        self.keys = keys
        self.targets = [labels[k] for k in keys]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        x = torch.from_numpy(self.data[i].astype(np.float32))[None, :, :]
        return x, self.targets[i], self.keys[i]


def preload(base, labels, plan):
    """Read only listed train windows. Refuse bad files and cross-split duplicates."""
    if set(map(group, plan['fit'])).intersection(map(group, plan['val'])):
        raise ValueError('Prefix overlap')
    root = base.resolve(strict=True)
    if base.is_symlink():
        raise ValueError('Use a physical training directory')
    fit_hashes = set()
    sets = []
    for fold in ('fit', 'val'):
        keys = plan[fold]
        data = np.empty((len(keys), *SHAPE), dtype=np.uint16)
        for i, key in enumerate(keys):
            path = (root / key).resolve(strict=True)
            if path != root / key or not path.is_relative_to(root):
                raise ValueError('Unexpected path outside the training layout')
            data[i] = load_signal(path)
            digest = hashlib.sha256(data[i].tobytes()).digest()
            if fold == 'fit':
                fit_hashes.add(digest)
            elif digest in fit_hashes:
                raise ValueError('Identical decoded signal in fit and validation')
        sets.append(TraceWindows(data, keys, labels))
    return sets


def fixture(base):
    """Generated in a temporary directory; never combined with measured inputs."""
    rng = np.random.default_rng(123)
    labels, plan = {}, {'fit': [], 'val': []}
    for label, name in enumerate(FOLDERS):
        (base / name).mkdir()
        for fold, size in [('fit', 2), ('val', 1)]:
            for i in range(size):
                key = f'{name}/{fold}_single_data_{i}.mat'
                x = rng.integers(0, 1000, size=SHAPE, dtype=np.uint16)
                savemat(base / key, {'data': x})
                labels[key] = label
                plan[fold].append(key)
    return labels, plan


@torch.inference_mode()
def validate(net, loader, device, role, scaling):
    net.eval()
    ids, truth, scores = [], [], []
    for x, y, keys in loader:
        logits = net(preprocess(x.to(device), role, scaling))
        p = logits.softmax(dim=1)
        if not torch.isfinite(p).all() or not torch.equal(logits.argmax(1), p.argmax(1)):
            raise ValueError('Non-finite or ambiguous Softmax prediction')
        ids.extend(keys)
        truth.extend(y.tolist())
        scores.append(p.cpu().numpy())
    prob = np.concatenate(scores)
    measured = score(dict(zip(ids, zip(truth, prob.argmax(1).tolist()))))
    return measured, (ids, np.asarray(truth), prob)


def dump(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def train_branch(pair, role, sets, device, epochs, out, smoke):
    scaling, seed = pair.split('-')
    # Reseeding before each arm also matches the CPU DataLoader shuffle stream.
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    fit, val = [
        DataLoader(data, batch_size=100, shuffle=(i == 0), num_workers=0, pin_memory=device.type == 'cuda')
        for i, data in enumerate(sets)
    ]
    net = network().to(device)
    if sum(p.numel() for p in net.parameters()) != 7421:
        raise RuntimeError('Unexpected architecture')
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-5)
    history, best = [], None
    if epochs < 1:
        raise ValueError('Empty training schedule')
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        net.train()
        order = hashlib.sha256()
        for x, y, keys in fit:
            order.update(('\n'.join(keys) + '\n').encode('utf-8'))
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(preprocess(x.to(device), role, scaling)), y.to(device))
            if not math.isfinite(loss.item()):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            optimizer.step()
        metrics, rows = validate(net, val, device, role, scaling)
        f1 = metrics['macro_f1']
        history.append(
            dict(epoch=epoch, order=order.hexdigest(), macro_f1=f1, accuracy=metrics['accuracy'])
        )
        if best is None or f1 > best['metrics']['macro_f1'] + 1e-12:
            best = dict(epoch=epoch, metrics=metrics)
            torch.save(
                {k: v.detach().cpu() for k, v in net.state_dict().items()}, out / (role + '-selected.pt')
            )
        if not smoke:
            print(f'{pair} {role}  epoch {epoch:2d}  validation macro-F1 {f1:.4f}', flush=True)
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out / (role + '-final.pt'))
    ids, y, p = rows
    np.savez_compressed(out / (role + '-final.npz'), ids=ids, y=y, p=p, role=role, pair=pair)
    dump(
        out / (role + '.json'),
        dict(selected=best, final=metrics, history=history, elapsed_seconds=time.perf_counter() - start),
    )
    return rows, [h['order'] for h in history]


def train_pair(pair, out, sets, labels, plan, device, smoke):
    out.mkdir(mode=0o700, exist_ok=False)
    epochs = 2 if smoke else 50
    raw, order_a = train_branch(pair, 'raw', sets, device, epochs, out, smoke)
    diff, order_b = train_branch(pair, 'diff', sets, device, epochs, out, smoke)
    if order_a != order_b:
        raise RuntimeError('Minibatch orders differ')
    ids, truth, r, d = align(raw, diff)
    if ids != plan['val'] or truth.tolist() != [labels[k] for k in ids]:
        raise RuntimeError('Validation labels or order differ from the locked plan')
    summary = aggregate(ids, truth, r, d, boots=32 if smoke else 10000)
    kind = 'synthetic-smoke' if smoke else 'grouped-validation'
    dump(out / 'summary.json', {'kind': kind, 'pair': pair, **summary})
    write_csvs(out, ids, truth, r, d)
    capture = {p.name: sha256(p) for p in out.iterdir() if p.is_file()}
    dump(
        out / 'run.json',
        dict(
            kind=kind,
            pair=pair,
            epochs=epochs,
            sha256=capture,
            torch=torch.__version__,
            device=str(device),
            plan_sha256=fingerprint(plan),
            split=describe(labels, plan),
            batch_size=100,
            optimizer='Adam',
            lr=1e-4,
            weight_decay=1e-5,
        ),
    )
    if smoke:
        print(f'{pair}: synthetic pipeline check only; no benchmark scores.')
    else:
        for tag in ('R', 'D', 'DR'):
            m = score_matrix(summary['matrices'][tag])
            print(
                f'{tag}: missed {m["missed_events"]}, false {m["false_alarms"]}, '
                f'wrong type {m["wrong_type"]}, macro-F1 {m["macro_f1"]:.4f}'
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--data', type=Path, help='upstream directory containing train/')
    source.add_argument('--smoke', action='store_true', help='two epochs on generated test fixtures')
    parser.add_argument('--out', type=Path, required=True, help='new, local output directory')
    parser.add_argument('--pair', choices=(*PAIRS, 'all'), default='round-29')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('Requested CUDA but this PyTorch environment has no available GPU')
    if args.out.exists():
        parser.error('--out must be a new directory')
    if args.smoke:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            labels, plan = fixture(base)
            sets = preload(base, labels, plan)
    else:
        root = args.data.resolve(strict=True)
        if args.out.resolve().is_relative_to(root):
            parser.error('Keep experiment outputs outside the data directory')
        base = root / 'train'
        labels, plan = verified_plan(base / 'label.txt')
        print('Checking and loading training windows only...', flush=True)
        sets = preload(base, labels, plan)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for pair in PAIRS if args.pair == 'all' else (args.pair,):
        train_pair(pair, args.out / pair, sets, labels, plan, device, args.smoke)


if __name__ == '__main__':
    main()
