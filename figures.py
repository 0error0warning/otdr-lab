"""Rebuild aggregate charts; optional private inputs enable the two individual examples.

Nothing is downloaded. Use --out with a new directory; keep local figures private
when supplying training data or validation scores.
"""

import argparse
from pathlib import Path
import math

import numpy as np
from PIL import Image
from scipy.io import loadmat

from cascade import decisions, read_run, saved_scores
from recount import compute, load, REPEATS
from split import FOLDERS, verified_plan

labels = ['背景', '挖掘', '敲击', '浇水', '摇晃', '行走']


def fmt(x):
    return ('%.4f' % x).rstrip('0').rstrip('.') if abs(x) > 0.00001 else '0'


def xy(x, y):
    return f'({fmt(x)},{fmt(y)})'


class Plot:
    def __init__(self, out, name, title):
        self.out = out
        self.name = name
        self.lines = [
            '% ' + title,
            r'\begin{tikzpicture}[x=1mm,y=1mm,line cap=butt,line join=round,',
            r'  every node/.style={inner sep=0pt,outer sep=0pt,font=\fontsize{9}{10.5}\selectfont},',
            r'  tick/.style={font=\fontsize{8.4}{9.6}\selectfont},',
            r'  panel/.style={font=\fontsize{9.6}{11}\selectfont}]',
        ]

    def label(self, x, y, s, anchor='center', extra=''):
        op = ('anchor=' + anchor) + (',' + extra if extra else '')
        self.lines.append(r'\node[' + op + '] at ' + xy(x, y) + ' {' + str(s) + '};')

    def line(self, x, y, x1, y1, opt='line width=.42pt'):
        self.lines.append(r'\draw[' + opt + '] ' + xy(x, y) + ' -- ' + xy(x1, y1) + ';')

    def mark(self, x, y, shape='disc', size=0.82):
        if shape == 'disc':
            self.lines.append(r'\fill[black] ' + xy(x, y) + ' circle[radius=' + fmt(size) + 'mm];')
        elif shape == 'square':
            self.rect(x - size, y - size, x + size, y + size, 'draw,fill=white,line width=.64pt')
        elif shape == 'open':
            self.lines.append(
                r'\draw[fill=white,line width=.65pt] ' + xy(x, y) + ' circle[radius=' + fmt(size) + 'mm];'
            )

    def rect(self, x, y, x1, y1, opt):
        self.lines.append(r'\path[' + opt + '] ' + xy(x, y) + ' rectangle ' + xy(x1, y1) + ';')

    def image(self, x, y, w, h, name):
        self.label(
            x,
            y,
            rf'\includegraphics[width={fmt(w)}mm,height={fmt(h)}mm]{{figures/{name}.png}}',
            'south west',
        )

    def axis(self, x0, x1, y, a, b, ticks, grid=None):
        def scale(t):
            return x0 + (x1 - x0) * (t - a) / (b - a)

        for v in ticks:
            x = scale(v)
            if grid and v != 0:
                self.line(x, y, x, grid, 'black!18,line width=.27pt')
            self.line(x, y - 1.08, x, y)
            lab = (r'$-$' + str(-v)) if v < 0 else str(v)
            self.label(x, y - 2.15, lab, 'north', 'tick')
        self.line(x0, y, x1, y)
        return scale

    def key(self, x, y):
        self.mark(x, y)
        self.label(x + 2.2, y, '原始输入', 'west')
        self.mark(x + 21, y, 'square')
        self.label(x + 23.2, y, '差分输入', 'west')

    def end(self):
        self.lines.append(r'\end{tikzpicture}%')
        (self.out / (self.name + '.tex')).write_text('\n'.join(self.lines) + '\n', encoding='utf-8')


# All paired plots use identical scales between panels. Axes and all numerals
# are TeX text. There is no white rectangle, theme layer or page tint.
def knock_example(y, raw, diff):
    pred = decisions(raw, diff)
    idx = np.flatnonzero((y == 2) & (pred['R'] != 2) & (pred['D'] != 2) & (pred['DR'] == 2))
    if not len(idx):
        raise ValueError('No rescued dual-error knock in these predictions; no example to draw')
    chosen = idx[np.argsort(raw[idx, 0], kind='stable')[len(idx) // 2]]
    return {'R': raw[chosen], 'D': diff[chosen]}


def case(out, ex):
    f = Plot(out, 'case', '图 1：同一敲击窗口的六类模型输出。数值为百分数。')
    for j, (model, cap) in enumerate([('R', '(a) 原始输入'), ('D', '(b) 差分输入')]):
        x0 = 10 + 79 * j
        w = 61.7
        v = np.array(ex[model]) * 100
        if abs(sum(v) - 100) > 0.001:
            raise ValueError('Not a probability vector')
        sx = f.axis(x0, x0 + w, 0, 0, 100, [0, 25, 50, 75, 100])
        f.line(x0, 0, x0, 34.3)
        f.label(x0 + w / 2, 38.1, cap, 'center', 'panel')
        for i, t in enumerate(labels):
            yy = (5.5 - i) * 5.66
            f.label(x0 - 1.75, yy, t, 'east')
            end = sx(float(v[i]))
            f.rect(x0, yy - 1.04, end, yy + 1.04, 'fill=black!75')
            text = f'{v[i]:.2f}' + r'\%' if v[i] >= 0.01 else r'$<$0.01\%'
            f.label(end + 1.35, yy, text, 'west', 'tick')
    f.end()


def signal(out, root):
    f = Plot(out, 'wave', '图 2：原始光强与一阶时间差分。各列独立使用相同的灰度范围。')
    base = root / 'train'
    truth, plan = verified_plan(base / 'label.txt')
    windows = {}
    # Zero-based within-class rank in the sorted validation list. Only background
    # and knocking are plotted. All six chosen traces are checked for inversion.
    for label, rank in enumerate((0, 0, 0, 2, 0, 1)):
        k = FOLDERS[label]
        path = base / [s for s in plan['val'] if truth[s] == label][rank]
        x = loadmat(path, variable_names=['data'])['data']
        if x.dtype != np.uint16 or x.shape != (10000, 12):
            raise ValueError('Expected a 10000 by 12 uint16 matrix named data')
        x = x.astype(np.float64)
        d = np.diff(x, axis=0, prepend=x[:1])
        reconstructed = x[0] + d.cumsum(axis=0)
        if not np.array_equal(x, reconstructed):
            raise ValueError('Reconstruction from the first value and signed differences failed')
        windows[k] = [x.reshape(500, 20, 12).mean(1).T, np.abs(d).reshape(500, 20, 12).max(1).T]
    ids = ['01_background', '03_knock']
    ramp = np.arange(255, -1, -1, dtype=np.uint8)[None, :]
    Image.fromarray(ramp).save(out / 'scale.png')
    for j, cap in enumerate(['(a) 原始光强均值', '(b) 时间差分绝对值的最大值']):
        x0 = 14.5 + 73.9 * j
        w = 62
        z = np.concatenate([windows[k][j] for k in ids])
        lo = 0 if j else int(np.floor(z.min() / 100) * 100)
        hi = int(np.ceil(z.max() / 100) * 100)
        f.label(x0 + w / 2, 46.8, cap, 'center', 'panel')
        for i, k in enumerate(ids):
            y = 29 - i * 16.2
            h = 14.1
            name = ('raw', 'diff')[j] + '-' + ('bkg', 'knock')[i]
            raster = np.rint(255 * (hi - windows[k][j]) / (hi - lo)).astype('uint8')
            # Repeat rows only so PDF viewers do not smooth away the 12 spatial channels.
            Image.fromarray(raster.repeat(13, axis=0)).save(out / (name + '.png'))
            f.image(x0, y, w, h, name)
            f.rect(x0, y, x0 + w, y + h, 'draw=black!72,line width=.28pt')
            for t in [1, 12]:
                f.label(x0 - 1.15, y + h * (12.5 - t) / 12, t, 'east', 'tick')
            if j == 0:
                f.label(x0 - 5.8, y + h / 2, ['背景', '敲击'][i], 'east')
        f.axis(x0, x0 + w, 12.8, 0, 10000, [0, 2500, 5000, 7500, 10000])
        x1 = x0 + 3
        wt = w - 6
        f.image(x1, 2.45, wt, 2.0, 'scale')
        f.rect(x1, 2.45, x1 + wt, 4.45, 'draw=black!70,line width=.27pt')
        for v in np.linspace(lo, hi, 4).astype(int):
            xx = x1 + wt * (v - lo) / (hi - lo)
            f.line(xx, 2.45, xx, 1.73, 'line width=.33pt')
            f.label(xx, 1.08, v, 'north', 'tick')
    f.end()


def matrix(out, data):
    f = Plot(out, 'matrix', '图 3：同一灰度标度的混淆矩阵。行表示真实类别，列表示预测类别。')
    for j, tag in enumerate(('R', 'D')):
        c = np.array(data['runs']['round-17'][tag]['final'])
        x0 = 10 + 79 * j
        w = 10.35
        h = 7.45
        f.label(x0 + 3 * w, 6 * h + 3.95, ['(a) 原始输入', '(b) 差分输入'][j], 'center', 'panel')
        for i, lbl in enumerate(labels):
            f.label(x0 + (i + 0.5) * w, -3.35, lbl)
            f.label(x0 - 1.74, (5.5 - i) * h, lbl, 'east')
        for (i, jj), v in np.ndenumerate(c):
            t = v / c[i].sum()
            shade = round(86 * math.sqrt(t))
            x = x0 + jj * w
            y = (5 - i) * h
            if shade:
                f.rect(x + 0.09, y + 0.09, x + w - 0.09, y + h - 0.09, 'fill=black!' + str(shade))
            textopt = 'text=white' if shade >= 55 else ('text=black' if v else 'text=black!58')
            if i == jj:
                textopt += r',font=\fontsize{9.4}{10}\selectfont\bfseries'
            f.label(x + w / 2, y + h / 2, str(v), 'center', textopt)
        f.rect(x0, 0, x0 + 6 * w, 6 * h, 'draw=black!48,line width=.3pt')
    f.end()


def width(out, data):
    f = Plot(out, 'width', '图 4：逐窗极差缩放后、取整前的平均四分位距。')
    sx = f.axis(12, 149, 0, -3.0, 125, [0, 20, 40, 60, 80, 100, 120], 39.5)
    f.line(12, 0, 12, 39.5)
    f.key(62.5, 43.2)
    for i, (r, d) in enumerate(data['mean_iqr']):
        y = (5.5 - i) * 6.53
        f.label(9.7, y, labels[i], 'east')
        f.line(sx(d), y, sx(r), y, 'line width=.62pt,black!70')
        f.mark(sx(r), y)
        f.mark(sx(d), y, 'square')
        f.label(sx(d) - 1.9, y, f'{d:.2f}', 'east', 'tick')
        f.label(sx(r) + 1.9, y, f'{r:.2f}', 'west', 'tick')
    f.end()


def types(out, data):
    f = Plot(out, 'types', '图 5：已知窗口中有事件时的分类正确率，单位为百分数。')
    f.key(60.4, 43.6)
    for j, s in enumerate(['29', '43']):
        x0 = 10 + 79 * j
        w = 62.5
        sx = f.axis(x0, x0 + w, 0, 40, 105, [40, 60, 80, 100], 33.2)
        f.line(x0, 0, x0, 33.2)
        f.label(x0 + w / 2, 37.25, f'({"ab"[j]}) 种子 {s}', 'center', 'panel')
        hits = data['paired']['round-' + s]['type_hits']
        base = np.array(data['split']['val']['classes'][1:])
        r, d = [np.array(hits[k]) / base * 100 for k in ['R', 'D']]
        for i, (right, left) in enumerate(zip(r, d)):
            y = (4.5 - i) * 6.55
            if right <= left:
                raise ValueError('Check fixed label positions for new data')
            f.label(x0 - 1.9, y, labels[i + 1], 'east')
            dy = 1.03 if right - left < 2.2 else 0
            f.line(sx(left), y - dy, sx(right), y + dy, 'line width=.55pt,black!70')
            f.mark(sx(right), y + dy)
            f.mark(sx(left), y - dy, 'square')
            f.label(sx(left) - 1.75, y - dy, f'{left:.1f}', 'east', 'tick')
            f.label(sx(right) + 1.75, y + dy, f'{right:.1f}', 'west', 'tick')
    f.end()


def intervals(out, data, results):
    f = Plot(out, 'ci', '图 6：点为差值，横线为 95% 配对组重抽样区间；两列的虚线均为零。')
    for j, (_measure, metric, title, low, high, ticks) in enumerate(
        [
            ('fn', 'fnr', '(a) 漏报率差（百分点）', -4.25, 1.2, [-4, -3, -2, -1, 0, 1]),
            ('macro', 'macro_f1', r'(b) 宏 $F_1$ 差（$\times 100$）', -1.2, 5.15, [-1, 0, 1, 2, 3, 4, 5]),
        ]
    ):
        x0 = 19 + 78 * j
        w = 54
        sx = f.axis(x0, x0 + w, 0, low, high, ticks)
        f.line(sx(0), 0, sx(0), 32.2, 'black!74,line width=.45pt,dash pattern=on 2.4pt off 1.8pt')
        f.label(x0 + w / 2, 36.3, title, 'center', 'panel')
        for i, k in enumerate((*REPEATS, 'cont-17', 'z-17')):
            y = (3.5 - i) * 8
            b = results[k]
            mid = 100 * (b['DR'][metric] - b['R'][metric])
            start, end, n = data['paired'][k]['intervals'][metric]
            p, q = start * 100, end * 100
            if n != 10000 or not (low < p < mid < q < high):
                raise ValueError('Interval outside the figure limits')
            f.label(x0 - 2, y, ['取整 29', '取整 43', '连续 17', '标准化 17'][i], 'east')
            f.line(sx(p), y, sx(q), y, 'line width=.68pt')
            for u in (p, q):
                f.line(sx(u), y - 1.11, sx(u), y + 1.11, 'line width=.61pt')
            f.mark(sx(mid), y, 'disc' if i < 2 else 'open', 0.94)
    f.end()


def overview(out, results):
    """An SVG for GitHub, with separate axes and printed counts."""
    ink = '#182731'
    gray = '#455660'
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="400" viewBox="0 0 980 400" role="img" aria-labelledby="title desc">',
        '<title id="title">Misses versus wrong event types</title>',
        '<desc id="desc">Each row is a method on the same validation windows. The cascade recovers most misses at the cost of one additional wrong event type per seed.</desc>',
        '<rect width="980" height="400" fill="white"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif">',
    ]

    def text(x, y, value, size=17, weight=400, color=ink, align='start'):
        lines.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{weight}" font-size="{size}" fill="{color}">{value}</text>'
        )

    def line(x, y, x2, y2):
        lines.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="#dae0e3"/>')

    terms = [('R', 'Raw', '#657680'), ('D', 'Difference', '#a6afb6'), ('DR', 'Cascade', '#124765')]
    panels = [(242, 30, 'Missed events', 'missed_events'), (611, 600, 'Wrong event types', 'wrong_type')]
    text(24, 34, 'Validation', 18, 700)
    for x, limit, title, _ in panels:
        text(x, 34, title, 19, 700)
        for fraction in (0, 0.5, 1):
            point = x + 300 * fraction
            line(point, 71, point, 351)
            text(point, 60, int(limit * fraction), 14, 400, gray, 'middle')
    for i, key in enumerate(REPEATS):
        start = 99 + 147 * i
        text(24, start, 'Seed', 15, 400, gray)
        text(24, start + 32, key.split('-')[1], 26, 700)
        for row, (tag, title, color) in enumerate(terms):
            center = start + row * 42
            text(96, center + 6, title, 17, 700 if tag == 'DR' else 400)
            for x, limit, _, measure in panels:
                value = results[key][tag][measure]
                if value > limit:
                    raise ValueError('Chart scale is too small')
                width = 300 * value / limit
                lines.append(
                    f'<rect x="{x}" y="{center - 9}" width="{width:.3f}" height="18" fill="{color}"/>'
                )
                text(round(x + width + 9, 1), center + 6, value, 17, 700 if tag == 'DR' else 400)
    line(24, 212, 947, 212)
    line(24, 357, 947, 357)
    n = results[REPEATS[0]]['R']['n']
    text(
        24,
        384,
        f'{n:,} windows per method   ·   Epoch 50   ·   Rounded scaling   ·   Counts use separate axes',
        15,
        400,
        gray,
    )
    (out / 'tradeoff.svg').write_text('\n'.join([*lines, '</g>', '</svg>']) + '\n', encoding='utf-8')


def gallery(out, names):
    head = r"""\documentclass[a4paper]{article}
\usepackage[margin=21mm]{geometry}
\usepackage{fontspec,unicode-math,xeCJK,graphicx,tikz}
\defaultCJKfontfeatures{}
\setmainfont{texgyretermes-regular.otf}[BoldFont=texgyretermes-bold.otf]
\setmathfont{latinmodern-math.otf}
\setCJKmainfont{FandolSong-Regular.otf}[BoldFont=FandolSong-Bold.otf]
\pagestyle{empty}
\begin{document}
"""
    content = [head]
    for i, name in enumerate(names):
        title = (
            (out / 'figures' / (name + '.tex'))
            .read_text(encoding='utf-8')
            .splitlines()[0][2:]
            .replace('%', r'\%')
        )
        if i and i % 2 == 0:
            content.append(r'\clearpage')
        content.extend(
            [
                r'\begin{center}',
                r'\input{figures/' + name + r'.tex}\par\medskip',
                r'{\small ' + title + '}',
                r'\end{center}\bigskip',
            ]
        )
    (out / 'plots.tex').write_text('\n'.join([*content, r'\end{document}']) + '\n', encoding='utf-8')


def render_public(out):
    """Compile only the aggregate gallery generated here, never a supplied file."""
    import subprocess
    from PIL import ImageChops
    import pypdfium2 as pdf

    subprocess.run(
        ['xelatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', 'plots.tex'],
        cwd=out,
        check=True,
        stdout=subprocess.DEVNULL,
        timeout=120,
    )
    rows = []
    with pdf.PdfDocument(out / 'plots.pdf') as pages:
        for page in pages:
            bitmap = page.render(scale=3).to_pil().convert('L')
            area = ImageChops.invert(bitmap).getbbox()
            if not area:
                raise ValueError('Blank plot page')
            rows.append(bitmap.crop(area))
    if len(rows) != 2:
        raise ValueError('Expected two pages of aggregate plots')
    canvas = Image.new('L', (max(r.width for r in rows) + 80, sum(r.height for r in rows) + 160), 255)
    y = 40
    for img in rows:
        canvas.paste(img, ((canvas.width - img.width) // 2, y))
        y += img.height + 80
    canvas.save(out / 'charts.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='new plot directory')
    parser.add_argument('--data', type=Path, help='optional data root containing train/ for Figure 2')
    parser.add_argument('--case-run', type=Path, help='optional local round-29 run for Figure 1')
    parser.add_argument(
        '--render', action='store_true', help='create the public PNG with XeLaTeX and pypdfium2'
    )
    args = parser.parse_args()
    if args.render and (args.data or args.case_run):
        parser.error('--render is for public aggregate figures only; compile private plots.tex separately')
    data = load()
    results = compute(data)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    dest = args.out / 'figures'
    dest.mkdir()
    overview(args.out, results)
    names = []
    if args.case_run:
        meta = read_run(args.case_run)
        if meta['kind'] != 'grouped-validation' or meta['pair'] != 'round-29':
            parser.error('Figure 1 needs final validation scores for round-29')
        _, y, r, d = saved_scores(args.case_run)
        case(dest, knock_example(y, r, d))
        names.append('case')
    if args.data:
        signal(dest, args.data)
        names.append('wave')
    matrix(dest, data)
    width(dest, data)
    types(dest, data)
    intervals(dest, data, results)
    names.extend(('matrix', 'width', 'types', 'ci'))
    gallery(args.out, names)
    if args.render:
        render_public(args.out)
    print('Wrote tradeoff.svg and plots.tex:', ', '.join(names))


if __name__ == '__main__':
    main()
