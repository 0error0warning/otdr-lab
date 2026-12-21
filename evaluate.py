"""Score six-class phi-OTDR predictions, optionally in matched pairs."""

import argparse
import csv
import json
from pathlib import Path

LABELS = ('background', 'digging', 'knocking', 'watering', 'shaking', 'walking')
K = len(LABELS)


def read_predictions(path):
    records = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != ['id', 'true', 'pred']:
            raise ValueError('expected CSV header: id,true,pred')
        for row in reader:
            key = (row['id'] or '').strip()
            if None in row or not key or key in records:
                raise ValueError(f'invalid row or duplicate id on line {reader.line_num}')
            if any(row[k] not in '0 1 2 3 4 5'.split() for k in ('true', 'pred')):
                raise ValueError(f'expected class IDs 0..5 on line {reader.line_num}')
            records[key] = (int(row['true']), int(row['pred']))
    if not records:
        raise ValueError('empty predictions')
    return records


def ratio(num, den):
    return num / den if den else None


def score(records):
    matrix = [[0] * K for _ in LABELS]
    for truth, pred in records.values():
        matrix[truth][pred] += 1
    return score_matrix(matrix)


def score_matrix(matrix):
    """Use exactly the same denominators for public counts and private rows."""
    if len(matrix) != K or any(len(row) != K for row in matrix):
        raise ValueError('expected a 6 by 6 confusion matrix')
    if any(type(n) is not int or n < 0 for row in matrix for n in row):
        raise ValueError('expected nonnegative integer counts')
    support = list(map(sum, matrix))
    n = sum(support)
    if not n:
        raise ValueError('empty confusion matrix')
    predicted = list(map(sum, zip(*matrix)))
    hits = [matrix[i][i] for i in range(K)]
    f1 = [ratio(2 * hits[i], support[i] + predicted[i]) for i in range(K)]
    false_alarms = support[0] - hits[0]
    missed = predicted[0] - hits[0]
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            count = matrix[i][j] + matrix[j][i]
            if count:
                pairs.append({'labels': [LABELS[i], LABELS[j]], 'count': count})
    return {
        'n': n,
        'accuracy': sum(hits) / n,
        'macro_f1': sum(v for v in f1 if v is not None) / K if all(support) else None,
        'class_f1': dict(zip(LABELS, f1)),
        'support': dict(zip(LABELS, support)),
        'false_alarms': false_alarms,
        'missed_events': missed,
        'wrong_type': n - sum(hits) - missed - false_alarms,
        'nar': ratio(false_alarms, n - predicted[0]),
        'fnr': ratio(missed, n - support[0]),
        'confusion': matrix,
        'pairs': sorted(pairs, key=lambda p: -p['count']),
    }


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError('sample IDs differ')
    fixed = broken = 0
    for key, (truth, old) in a.items():
        other, new = b[key]
        if truth != other:
            raise ValueError('ground truth differs for a matched ID')
        fixed += old != truth and new == truth
        broken += old == truth and new != truth
    return {'fixed': fixed, 'broken': broken, 'net_correct': fixed - broken}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path, nargs='?')
    args = parser.parse_args()
    try:
        a = read_predictions(args.baseline)
        out = {'labels': LABELS, 'baseline': score(a)}
        if args.candidate:
            b = read_predictions(args.candidate)
            out.update(paired=compare(a, b), candidate=score(b))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
