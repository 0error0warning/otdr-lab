"""Paired prefix-cluster bootstrap for local validation CSVs; output includes IDs."""

import argparse
from collections import defaultdict
import json

import numpy as np

from evaluate import K, compare, read_predictions as read, score_matrix


def cluster(key):
    if '_single_data_' in key:
        return key.rsplit('_single_data_', 1)[0]
    return key.rsplit('.', 1)[0]


def cm_of(pairs):
    matrix = np.zeros((K, K), dtype=np.int64)
    for t, p in pairs:
        matrix[t, p] += 1
    return matrix


def metrics(cm):
    result = score_matrix(np.asarray(cm).tolist())
    result['support'] = list(result['support'].values())
    return result


def arrange(a, b):
    compare(a, b)  # checks IDs and true labels before any grouping
    groups = defaultdict(list)
    for key in a:
        groups[cluster(key)].append(key)
    prefixes = sorted(groups)

    def matrices(records):
        return np.stack([cm_of(records[q] for q in groups[g]) for g in prefixes])

    sizes = np.array([len(groups[g]) for g in prefixes])
    return prefixes, matrices(a), matrices(b), sizes


def _rates(batch):
    support = batch.sum(axis=2)
    predicted = batch.sum(axis=1)
    diagonal = batch.diagonal(axis1=1, axis2=2)
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = (2 * diagonal / (support + predicted)).mean(axis=1)
        f1[(support == 0).any(axis=1)] = np.nan
        return {
            'accuracy': diagonal.sum(axis=1) / support.sum(axis=1),
            'macro_f1': f1,
            'fnr': batch[:, 1:, 0].sum(axis=1) / support[:, 1:].sum(axis=1),
            'nar': batch[:, 0, 1:].sum(axis=1) / predicted[:, 1:].sum(axis=1),
        }


def bootstrap(ca, cb, boots=10000, seed=7):
    """Resample complete validation groups, using the same draw for both models."""
    if boots <= 0 or not len(ca) or ca.shape != cb.shape or ca.shape[1:] != (K, K):
        raise ValueError('Expected matching groups of 6 by 6 counts and a positive draw count')
    if not np.array_equal(ca.sum(axis=2), cb.sum(axis=2)):
        raise ValueError('True class support differs within groups')
    rng = np.random.default_rng(seed)
    n = len(ca)
    before, after = metrics(ca.sum(axis=0)), metrics(cb.sum(axis=0))
    deltas = defaultdict(list)
    for start in range(0, boots, 512):
        draw = rng.integers(0, n, size=(min(512, boots - start), n))
        weights = np.stack([np.bincount(row, minlength=n) for row in draw]).astype(float)
        a, b = [_rates((weights @ group.reshape(n, -1)).reshape(-1, K, K)) for group in (ca, cb)]
        for key in a:
            deltas[key].append(b[key] - a[key])
    results = {}
    for key, parts in deltas.items():
        values = np.concatenate(parts)
        valid = values[np.isfinite(values)]
        point = None if None in (before[key], after[key]) else after[key] - before[key]
        if valid.size:
            lo, mid, hi = np.percentile(valid, [2.5, 50, 97.5]).tolist()
        else:
            lo = mid = hi = None
        results[key] = {
            'delta': point,
            'boot_mean': float(valid.mean()) if valid.size else None,
            'p2_5': lo,
            'median': mid,
            'p97_5': hi,
            'boots': int(valid.size),
        }
    return results


def transitions(a, b):
    fixed, broken, other = [], [], 0
    for key, (truth, old) in a.items():
        new = b[key][1]
        if old != truth and new == truth:
            fixed.append((key, truth, old, new))
        elif old == truth and new != truth:
            broken.append((key, truth, old, new))
        elif old != new:
            other += 1
    return fixed, broken, other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline')
    parser.add_argument('candidate')
    parser.add_argument('--boots', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    a, b = read(args.baseline), read(args.candidate)
    keys, ca, cb, sizes = arrange(a, b)
    fixed, broken, other = transitions(a, b)
    changes = []
    for g, n, x, y in zip(keys, sizes, ca, cb, strict=True):
        acc0 = float(x.trace() / n)
        acc1 = float(y.trace() / n)
        changes.append(
            dict(
                cluster=g,
                n=int(n),
                baseline_accuracy=acc0,
                candidate_accuracy=acc1,
                delta_accuracy=acc1 - acc0,
                baseline_errors=int(n - x.trace()),
                candidate_errors=int(n - y.trace()),
            )
        )
    output = {
        'assumption': 'Filename prefix is a dependence proxy, not verified session metadata.',
        'clusters': len(keys),
        'rows': len(a),
        'cluster_size': dict(
            min=int(sizes.min()),
            median=float(np.median(sizes)),
            max=int(sizes.max()),
            mean=float(sizes.mean()),
        ),
        'baseline': metrics(ca.sum(0)),
        'candidate': metrics(cb.sum(0)),
        'paired': {**compare(a, b), 'other_changed_wrong_to_wrong': other},
        'cluster_bootstrap_delta_candidate_minus_baseline': bootstrap(ca, cb, args.boots, args.seed),
        'worst_regressions': sorted(changes, key=lambda c: c['delta_accuracy'])[:10],
        'largest_gains': sorted(changes, key=lambda c: -c['delta_accuracy'])[:10],
        'fixed_examples': fixed[:20],
        'broken_examples': broken[:20],
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
