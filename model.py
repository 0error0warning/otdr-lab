"""Two-convolution φ-OTDR model and single-window inference with local checkpoints."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch
from torch import nn

from cascade import checked_file, decisions, read_run
from evaluate import LABELS

SHAPE = (10_000, 12)


def load_signal(path):
    x = loadmat(path, variable_names=['data'], appendmat=False).get('data')
    if x is None or x.shape != SHAPE or x.dtype != np.uint16:
        raise ValueError('Expected a 10000 by 12 uint16 matrix named data')
    return x


def preprocess(x, role, scaling):
    """Input is [batch, 1, time, space]. Normalize each window, not each channel."""
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError('Expected [batch, 1, time, space]')
    x = x.float()  # avoid uint16 wraparound before differencing
    if role == 'diff':
        change = x[:, :, 1:, :] - x[:, :, :-1, :]
        x = torch.cat((torch.zeros_like(x[:, :, :1, :]), change), dim=2)
    elif role != 'raw':
        raise ValueError(f'Unknown model role: {role}')
    if scaling == 'z':
        mu = x.mean((1, 2, 3), keepdim=True)
        sigma = x.std((1, 2, 3), correction=0, keepdim=True)
        return (x - mu) / (sigma + 1e-6)
    if scaling not in ('round', 'cont'):
        raise ValueError(f'Unknown scaling: {scaling}')
    lo, hi = torch.aminmax(x.flatten(1), dim=1)
    span = (hi - lo).view(-1, 1, 1, 1)
    scaled = (x - lo.view(-1, 1, 1, 1)) * 255 / torch.where(span > 0, span, torch.ones_like(span))
    return scaled.round() if scaling == 'round' else scaled


def network():
    """Independent implementation of the 2-D baseline; see PROTOCOL.md for attribution."""
    return nn.Sequential(
        nn.Conv2d(1, 5, kernel_size=(200, 3), stride=(50, 1), padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, padding=1),
        nn.Conv2d(5, 10, kernel_size=(20, 2), stride=(4, 1), padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Flatten(),
        nn.Linear(400, 6),
    )


@torch.inference_mode()
def infer(folder, sample):
    meta = read_run(folder)
    scaling, _ = meta['pair'].split('-')
    x = torch.from_numpy(load_signal(sample).astype(np.float32))[None, None]
    scores = []
    for role in ('raw', 'diff'):
        path = checked_file(folder, meta, role + '-final.pt')
        model = network()
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'), strict=True)
        logits = model.eval()(preprocess(x, role, scaling))
        scores.append(logits.softmax(1).numpy())
    return decisions(*scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='pair directory produced by train.py')
    parser.add_argument('sample', type=Path, help='one local, non-test .mat window')
    args = parser.parse_args()
    meta = read_run(args.run)
    print(meta['kind'], meta['pair'], 'final checkpoint, CPU inference')
    result = infer(args.run, args.sample)
    if meta['kind'] == 'synthetic-smoke':
        print('Synthetic model. Inference ran; no scientific result.')
    else:
        for key in ('R', 'D', 'DR'):
            print(f'{key:2s}  {LABELS[result[key].item()]}')
