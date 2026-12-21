"""Combine aligned final validation scores. No model fitting or threshold search."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_grouped import arrange, bootstrap, cm_of
from evaluate import score_matrix
from split import PLAN_SHA256

PAIRS = ('round-17', 'cont-17', 'z-17', 'round-29', 'round-43')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(folder):
    meta = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
    if meta['pair'] not in PAIRS:
        raise ValueError('Unknown seed and scaling combination')
    if meta['kind'] == 'grouped-validation':
        if meta['plan_sha256'] != PLAN_SHA256 or meta['epochs'] != 50:
            raise ValueError('Wrong partition or checkpoint')
    elif meta['kind'] != 'synthetic-smoke':
        raise ValueError('Unknown run kind')
    return meta


def checked_file(folder, meta, name):
    path = folder / name
    if sha256(path) != meta['sha256'][name]:
        raise ValueError(f'{name} does not match this run')
    return path


def probabilities(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or x.shape[1] != 6:
        raise ValueError('Expected one six-class probability vector per window')
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError('Invalid probability')
    if not np.allclose(x.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError('Class probabilities must sum to one')
    return x


def event_type(scores):
    return 1 + scores[:, 1:].argmax(axis=1)


def decisions(raw, diff):
    r, d = probabilities(raw), probabilities(diff)
    if r.shape != d.shape:
        raise ValueError('Different score shapes')
    mean = (r + d) / 2

    def gate(detector, classifier):
        # At exactly 0.5 we stay in background. The first index wins type ties.
        return np.where(detector[:, 0] >= 0.5, 0, event_type(classifier))

    return {
        'R': r.argmax(1),
        'D': d.argmax(1),
        'RR': gate(r, r),
        'RD': gate(r, d),
        'DD': gate(d, d),
        'DR': gate(d, r),
        'M': mean.argmax(1),
        'MM': gate(mean, mean),
    }


def validate_rows(ids, y, p):
    if len(ids) != len(set(ids)) or not all(isinstance(s, str) and s.strip() for s in ids):
        raise ValueError('Duplicate or empty validation ID')
    if y.shape != (len(ids),) or y.dtype.kind not in 'iu' or not np.isin(y, np.arange(6)).all():
        raise ValueError('Expected integer labels 0 through 5')
    if len(probabilities(p)) != len(ids):
        raise ValueError('Inconsistent score count')


def align(raw_side, diff_side):
    for side in (raw_side, diff_side):
        validate_rows(*side)
    ids, y, r = raw_side
    keys, truth, d = diff_side
    index = {key: i for i, key in enumerate(keys)}
    if set(ids) != set(index):
        raise ValueError('Validation IDs differ')
    order = [index[key] for key in ids]
    if not np.array_equal(y, truth[order]):
        raise ValueError('Labels differ for the same ID')
    return ids, y, r, d[order]


def saved_scores(folder):
    meta = read_run(folder)
    sides = []
    for role in ('raw', 'diff'):
        path = checked_file(folder, meta, role + '-final.npz')
        with np.load(path, allow_pickle=False) as data:
            if str(data['role']) != role or str(data['pair']) != meta['pair']:
                raise ValueError('Model role or run mismatch')
            sides.append((data['ids'].tolist(), data['y'], data['p']))
    ids, truth, r, d = align(*sides)
    if meta['kind'] == 'grouped-validation':
        digest = hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()
        if digest != '80455114cd2e7ab984a300412d8f5f27e97c7e0e2c39fe3ea11224acfb4811c3':
            raise ValueError('Wrong validation IDs or order')
    return ids, truth, r, d


def aggregate(ids, y, raw, diff, boots=10000):
    """Return only class counts and summary statistics, never per-window output."""
    validate_rows(ids, y, raw)
    pred = decisions(raw, diff)
    truth = y.tolist()
    rows = {tag: dict(zip(ids, zip(truth, p.tolist()))) for tag, p in pred.items()}
    cms = {tag: cm_of(records.values()).tolist() for tag, records in rows.items()}
    cube = np.zeros((6, 6, 6), dtype=np.int64)
    np.add.at(cube, (y, pred['R'], pred['DR']), 1)
    hits = {}
    for label, scores in [('R', raw), ('D', diff)]:
        hits[label] = np.bincount(y[event_type(scores) == y], minlength=6)[1:].tolist()
    groups, ca, cb, _ = arrange(rows['R'], rows['DR'])
    changes = (ca - cb)[:, 1:, 0].sum(1)
    interval = bootstrap(ca, cb, boots, seed=7)
    return {
        'matrices': cms,
        'joint': cube.tolist(),
        'type_hits': hits,
        'group_count': len(groups),
        'min_saved_omit_one': int(changes.sum() - changes.max()),
        'intervals': {
            k: [v['p2_5'], v['p97_5'], v['boots']] for k, v in interval.items() if k in ('fnr', 'macro_f1')
        },
    }


def write_csvs(out, ids, y, r, d):
    for tag, predictions in decisions(r, d).items():
        with (out / f'{tag}.csv').open('x', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'true', 'pred'])
            writer.writerows(zip(ids, y, predictions, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='pair directory produced by train.py')
    parser.add_argument('--out', type=Path, help='new private directory for CSVs and summary')
    args = parser.parse_args()
    meta = read_run(args.run)
    ids, y, r, d = saved_scores(args.run)
    smoke = meta['kind'] == 'synthetic-smoke'
    summary = aggregate(ids, y, r, d, boots=32 if smoke else 10000)
    print(meta['kind'], meta['pair'], 'final checkpoint')
    if not smoke:
        for tag, cm in summary['matrices'].items():
            m = score_matrix(cm)
            print(
                f'{tag:2s}  missed {m["missed_events"]:4d}  false {m["false_alarms"]:4d}  '
                f'wrong type {m["wrong_type"]:4d}  macro-F1 {m["macro_f1"]:.4f}'
            )
    else:
        print('Pipeline check only. Synthetic scores are not validation results.')
    if args.out:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        write_csvs(args.out, ids, y, r, d)
        with (args.out / 'summary.json').open('x', encoding='utf-8') as f:
            json.dump({'kind': meta['kind'], 'pair': meta['pair'], **summary}, f, allow_nan=False)


if __name__ == '__main__':
    main()
