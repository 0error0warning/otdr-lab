"""Regenerate the fixed fit/validation partition from the upstream training labels.

Only the label file is needed. The program prints counts and a fingerprint,
not individual names or the private partition. See PROTOCOL.md.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

FOLDERS = ('01_background', '02_dig', '03_knock', '04_water', '05_shake', '06_walk')
# Within each class, these zero-based sorted prefix ranks were seen by the pilot.
# Keep them on the fitting side. These are not the validation groups.
FIT_ONLY = ((0, 1), (0, 1, 2, 3), (0, 1), (0, 1, 2), (0, 1, 2), (3, 4))
PLAN_SHA256 = '05942795941789907cf1b898d6d58724f37a45f14de32004f233635aa206da3f'
LABEL_SHA256 = '8c9342a2a8bdf7548d8e11d974c5117c2a869a63ec3e7ecb80db2084e2da184d'


def group(key):
    return key.rsplit('_single_data_', 1)[0]


def read_labels(path):
    labels = {}
    for n, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        parts = line.split()
        if len(parts) != 2 or parts[1] not in {'0', '1', '2', '3', '4', '5'}:
            raise ValueError(f'Invalid training label on line {n}')
        key = parts[0].removeprefix('/')
        label = int(parts[1])
        expected = FOLDERS[label] + r'/[A-Za-z0-9_]+_single_data_[0-9]+\.mat'
        if key in labels or not re.fullmatch(expected, key):
            raise ValueError(f'Duplicate, malformed or mislabeled entry on line {n}')
        labels[key] = label
    if not labels:
        raise ValueError('Empty training labels')
    return labels


def choose_groups(items, target):
    """First subset with exact total in the supplied order; never split a group."""
    reached: dict[int, tuple[str, ...]] = {0: ()}
    for prefix, size in items:
        for total, chosen in list(reached.items()):
            if total + size <= target:
                reached.setdefault(total + size, chosen + (prefix,))
        if target in reached:
            return reached[target]
    raise ValueError('Cannot hit the class target with whole groups')


def partition(labels):
    rng = random.Random(42)
    sizes = Counter(labels.values())
    classes = range(len(FOLDERS))
    # Largest-remainder allocation, with class ID as the tie breaker.
    target = [sizes[i] // 5 for i in classes]
    priority = sorted(classes, key=lambda i: (-(sizes[i] % 5), i))
    for i in priority[: round(len(labels) / 5) - sum(target)]:
        target[i] += 1

    held_out = set()
    for i in classes:
        counts = Counter(group(k) for k, y in labels.items() if y == i)
        candidates = [pair for j, pair in enumerate(sorted(counts.items())) if j not in FIT_ONLY[i]]
        rng.shuffle(candidates)
        held_out.update(choose_groups(candidates, target[i]))
    plan = {'fit': [], 'val': []}
    for key in sorted(labels):
        plan['val' if group(key) in held_out else 'fit'].append(key)
    if set(map(group, plan['val'])).intersection(map(group, plan['fit'])):
        raise ValueError('Prefix overlap')
    return plan


def fingerprint(plan):
    return hashlib.sha256(json.dumps(plan, indent=1).encode('utf-8')).hexdigest()


def verified_plan(label_path):
    labels = read_labels(label_path)
    plan = partition(labels)
    if fingerprint(plan) != PLAN_SHA256:
        raise ValueError('Unexpected train labels or partition. Check the data release.')
    return labels, plan


def describe(labels, plan):
    result = {}
    for name in ('fit', 'val'):
        keys = plan[name]
        counts = Counter(labels[key] for key in keys)
        result[name] = {
            'classes': [counts[i] for i in range(6)],
            'groups': len(set(map(group, keys))),
            'n': len(keys),
        }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path, help='path to train/label.txt')
    args = parser.parse_args()
    labels, plan = verified_plan(args.labels)
    print(
        json.dumps(
            {
                **describe(labels, plan),
                'plan_sha256': fingerprint(plan),
                'label_bytes_match': hashlib.sha256(args.labels.read_bytes()).hexdigest() == LABEL_SHA256,
            },
            indent=2,
        )
    )
