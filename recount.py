"""Rebuild the validation tables from anonymous counts; Python standard library only."""

import argparse
from itertools import product
import json
from pathlib import Path

from evaluate import LABELS, score_matrix

ROOT = Path(__file__).resolve().parent
ROUND = ('round-17', 'round-29', 'round-43')
REPEATS = ROUND[1:]
SCALE = ('round-17', 'cont-17', 'z-17')
ALL = SCALE + REPEATS


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def transitions(cube, raw_cm, gated_cm):
    """Axes: true label, raw six-way decision and fixed cascade decision."""
    require(len(cube) == 6, 'Invalid count tensor')
    for layer in cube:
        score_matrix(layer)  # each true class is present, counts are integers
    old = [[sum(row) for row in layer] for layer in cube]
    new = [[sum(col) for col in zip(*layer)] for layer in cube]
    require(old == raw_cm and new == gated_cm, 'Paired counts disagree with the confusion matrices')

    def count(test):
        return sum(cube[t][a][b] for t, a, b in product(range(6), repeat=3) if test(t, a, b))

    require(not count(lambda t, a, b: a > 0 and b > 0 and a != b), 'Type rule changed')
    return {
        'recovered': count(lambda t, a, b: t > 0 and a == 0 and b > 0),
        'new_misses': count(lambda t, a, b: t > 0 and a > 0 and b == 0),
        'fixed': count(lambda t, a, b: a != t and b == t),
        'broken': count(lambda t, a, b: a == t and b != t),
        'changed_true_digging': count(lambda t, a, b: t == 1 and a != b),
        'removed_background_as_digging': count(lambda t, a, b: t == 0 and a == 1 and b != 1),
        'new_background_as_digging': count(lambda t, a, b: t == 0 and a != 1 and b == 1),
    }


def digging_queue(matrix):
    column = [row[1] for row in matrix]
    return [column[1], sum(column[2:]), column[0], sum(column)]


def compute(data):
    require(tuple(data['labels']) == LABELS and data['epochs'] == 50, 'Wrong labels or epoch')
    require(
        set(data['runs']) == set(ALL) and set(data['paired']) == set(ALL[1:]),
        'Expected five comparisons and four pairs with final scores',
    )
    for part in data['split'].values():
        require(sum(part['classes']) == part['n'], 'Split totals disagree')
    val = data['split']['val']

    def checked(cm):
        result = score_matrix(cm)
        require(list(result['support'].values()) == val['classes'], 'Validation supports differ')
        return result

    results = {}
    for key in ALL:
        run = data['runs'][key]
        row = {tag: checked(run[tag]['final']) for tag in ('R', 'D')}
        for tag in ('R', 'D'):
            selected = checked(run[tag]['selected'])
            require(1 <= run[tag]['selected_epoch'] <= data['epochs'], 'Selection epoch out of range')
            require(selected['macro_f1'] + 1e-12 >= row[tag]['macro_f1'], 'Inconsistent selection')
            row[tag + '_selected'] = selected
        results[key] = row
        if key not in data['paired']:
            continue
        paired = data['paired'][key]
        require(paired['group_count'] == val['groups'], 'Group count differs')
        for tag in ('RR', 'RD', 'DD', 'DR', 'M', 'MM'):
            row[tag] = checked(paired['matrices'][tag])
        for a, b in [('RR', 'RD'), ('DD', 'DR')]:
            require(
                [x[0] for x in row[a]['confusion']] == [x[0] for x in row[b]['confusion']],
                'A fixed gate must keep the same background counts',
            )
        before, after = row['R'], row['DR']
        movement = transitions(paired['joint'], before['confusion'], after['confusion'])
        require(
            before['missed_events'] - movement['recovered'] + movement['new_misses']
            == after['missed_events'],
            'Miss accounting failed',
        )
        require(
            before['confusion'][0][1]
            - movement['removed_background_as_digging']
            + movement['new_background_as_digging']
            == after['confusion'][0][1],
            'Digging queue accounting failed',
        )
        row['movement'] = movement
    return results


def f1(row):
    return f'{row["macro_f1"]:.4f}'


def errors(row):
    return [row['missed_events'], row['false_alarms'], row['wrong_type']]


def paper_tables(data, results):
    """Seven lists in report order. Ratios are rounded only at display time."""
    split = [[fold, *part['classes'], part['n'], part['groups']] for fold, part in data['split'].items()]
    direct, scaling, roles, movement, queues, means = [], [], [], [], [], []
    for key in ROUND:
        for tag in ('R', 'D'):
            m = results[key][tag]
            direct.append(
                [key.split('-')[1], tag, f'{m["accuracy"]:.2%}', f1(m), *errors(m), sum(errors(m))]
            )
    for key in SCALE:
        r, d = results[key]['R'], results[key]['D']
        scaling.append(
            [
                key.split('-')[0],
                f1(r),
                f1(d),
                f'{d["macro_f1"] - r["macro_f1"]:+.4f}',
                r['missed_events'],
                d['missed_events'],
            ]
        )
    for tag in ('RR', 'RD', 'DD', 'DR'):
        row = list(tag)
        for key in REPEATS:
            m = results[key][tag]
            row.extend([*errors(m), f1(m)])
        roles.append(row)
    for key in REPEATS:
        seed = key.split('-')[1]
        row = results[key]
        r, dr, z = row['R'], row['DR'], row['movement']
        movement.append(
            [
                seed,
                r['missed_events'],
                z['recovered'],
                z['new_misses'],
                dr['missed_events'],
                r['false_alarms'],
                dr['false_alarms'],
                z['fixed'],
                z['broken'],
            ]
        )
        for tag in ('R', 'DR'):
            queues.append([seed, tag, *digging_queue(row[tag]['confusion'])])
        for tag in ('M', 'DR', 'MM'):
            means.append([seed, tag, *errors(row[tag]), f1(row[tag])])
    return [split, direct, scaling, roles, movement, queues, means]


TITLES = [
    ('Partition by filename prefix', ['Fold', *LABELS, 'Total', 'Prefixes']),
    (
        'Six-way decisions, rounded scaling',
        ['Seed', 'Input', 'Accuracy', 'Macro-F1', 'Misses', 'False alarms', 'Wrong type', 'Errors'],
    ),
    ('Preprocessing sensitivity, seed 17', ['Scaling', 'F1 R', 'F1 D', 'D − R', 'Misses R', 'Misses D']),
    (
        'Gate and event-type assignment at 0.5',
        ['Gate', 'Type']
        + [f'{s} {k}' for s in ('29', '43') for k in ('miss', 'false', 'type errors', 'F1')],
    ),
    (
        'Paired changes from R to DR',
        [
            'Seed',
            'Old misses',
            'Recovered',
            'New misses',
            'Misses DR',
            'False R',
            'False DR',
            'Fixed',
            'Broken',
        ],
    ),
    (
        'Alerts labeled digging, by true class',
        ['Seed', 'Method', 'Digging', 'Other events', 'Background', 'Queue'],
    ),
    (
        'Probability averaging vs the fixed cascade',
        ['Seed', 'Method', 'Misses', 'False alarms', 'Wrong type', 'Macro-F1'],
    ),
]


def table(header, rows):
    def line(cells):
        return '| ' + ' | '.join(map(str, cells)) + ' |'

    return '\n'.join([line(header), line(['---'] + ['---:'] * (len(header) - 1)), *map(line, rows)])


def markdown(data, results):
    text = [
        '# Grouped validation · numerical companion',
        'Generated by `python recount.py --all` from [aggregate counts](results/validation.json). '
        'Every comparison uses the same validation windows. Counts are windows, not incidents.',
        '**R** is raw, **D** first difference. A single letter is a six-way argmax. In a two-letter '
        'rule, the first model gates on background and the second assigns an event type. '
        '**M** is a six-way argmax of the mean probabilities, **MM** gates and labels from that mean.',
        'F1 denotes macro-F1. Tables 1–7 follow the report. Only epoch 50 is used below, '
        'except in the two selection columns under All ten training runs. [Protocol and data source](PROTOCOL.md).',
    ]
    for i, ((title, header), rows) in enumerate(zip(TITLES, paper_tables(data, results), strict=True), 1):
        text.extend([f'## {i}. {title}', table(header, rows)])
        if i == 5:
            text.append(
                'Recovered means a previously missed window now triggers an alarm. Fixed requires its exact label '
                'to be correct; a missed event becoming a wrong type is not fixed.'
            )
        if i == 6:
            changed = [results[k]['movement']['changed_true_digging'] for k in REPEATS]
            text.append(
                f'True digging windows whose decisions changed: {changed[0]} and {changed[1]}. '
                'A shorter review queue does not mean better digging recognition.'
            )
            for key in REPEATS:
                z = results[key]['movement']
                text.append(
                    f'Seed {key.split("-")[1]}: of the background windows in the digging queue, '
                    f'{z["removed_background_as_digging"]} left the queue and '
                    f'{z["new_background_as_digging"]} newly entered it.'
                )
    extra = []
    for key in ALL:
        for tag in ('R', 'D'):
            row = results[key][tag]
            extra.append(
                [
                    key,
                    tag,
                    f'{row["accuracy"]:.2%}',
                    f1(row),
                    *errors(row),
                    data['runs'][key][tag]['selected_epoch'],
                    f1(results[key][tag + '_selected']),
                ]
            )
    text.extend(
        [
            '## All ten training runs',
            'The last two columns use the epoch with the highest validation macro-F1 on this same '
            'split, not an independent holdout. All preceding performance columns use the final epoch.',
            table(
                [
                    'Pair',
                    'Branch',
                    'Accuracy',
                    'F1',
                    'Misses',
                    'False',
                    'Type errors',
                    'Selected epoch',
                    'Selected F1',
                ],
                extra,
            ),
        ]
    )
    bounds = []
    for key in (*REPEATS, 'cont-17', 'z-17'):
        row = results[key]
        for metric in ('fnr', 'macro_f1'):
            lo, hi, n = data['paired'][key]['intervals'][metric]
            mid = row['DR'][metric] - row['R'][metric]
            bounds.append([key, metric, *[f'{100 * z:+.3f}' for z in (mid, lo, hi)], n])
    text.extend(
        [
            '## Paired differences: DR minus R',
            'Point estimates are recomputed. Bounds are saved 95% prefix-bootstrap percentiles; '
            'they cannot be re-estimated from pooled counts. FNR in percentage points, macro-F1 × 100.',
            table(['Pair', 'Metric', 'Difference', 'Lower', 'Upper', 'Valid draws'], bounds),
        ]
    )
    return '\n\n'.join(text) + '\n'


def preview(data, results, zh=False):
    n = data['split']['val']['n']
    print(
        f'分组验证集：同一批 {n:,} 个窗口，第 50 轮。仅复核汇总计数，不重新训练。'
        if zh
        else f'Grouped validation: same {n:,} windows, epoch 50. Aggregate recount, not retraining.'
    )
    for key in REPEATS:
        seed = key.split('-')[1]
        row = results[key]
        a, b, c = [errors(row[tag]) for tag in ('R', 'DR', 'D')]
        z = row['movement']
        removed = z['removed_background_as_digging']
        added = z['new_background_as_digging']
        if zh:
            print(f'\n种子 {seed}　原始六分类与固定级联对照')
            print(f'漏报 {a[0]} 减至 {b[0]}（重新检出 {z["recovered"]}，新增漏报 {z["new_misses"]}）')
            print(f'误报 {a[1]} 减至 {b[1]}，事件间错分 {a[2]} 变为 {b[2]}。')
            print(f'作为对照，差分直接六分类有 {c[2]} 个事件间错分。')
            print(f'真实挖掘窗口中判决改变数：{z["changed_true_digging"]}。')
            print(f'背景被误判为挖掘：消除 {removed} 个，新增 {added} 个。')
        else:
            print(f'\nSeed {seed} | raw six-way vs fixed cascade')
            print(f'Misses {a[0]} to {b[0]} ({z["recovered"]} recovered, {z["new_misses"]} new misses)')
            print(f'False alarms {a[1]} to {b[1]}; wrong event type {a[2]} to {b[2]}.')
            print(
                f'Difference alone: {c[2]} wrong types. Changed decisions on true digging: '
                f'{z["changed_true_digging"]}.'
            )
            print(f'Background called digging: {removed} removed, {added} added.')
    print('\n全部表格：python recount.py --all' if zh else '\nAll tables: python recount.py --all')


def load():
    return json.loads((ROOT / 'results' / 'validation.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument('--all', action='store_true', help='print all Markdown tables')
    formats.add_argument('--json', action='store_true', help='emit the seven table bodies in order')
    formats.add_argument('--check', action='store_true', help='check the included numerical companion')
    formats.add_argument('--zh', action='store_true', help='show the quick summary in Chinese')
    args = parser.parse_args()
    data = load()
    results = compute(data)
    if args.json:
        print(json.dumps(paper_tables(data, results), allow_nan=False))
    elif args.all:
        print(markdown(data, results), end='')
    elif args.check:
        require(
            (ROOT / 'RESULTS.md').read_text(encoding='utf-8') == markdown(data, results),
            'RESULTS.md differs from recomputed tables',
        )
        print('All count checks passed; RESULTS.md matches.')
    else:
        preview(data, results, args.zh)
