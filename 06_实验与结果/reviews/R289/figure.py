"""E057 T pool, observed aggregates and a separate teaching diagram. Offline only."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import warnings

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[1] / 'records'
LOCAL = HERE.parents[2] / 'local/fig289'
for var in ('OMP', 'NUMEXPR', 'OPENBLAS', 'MKL', 'BLIS'):
    os.environ[var + '_NUM_THREADS'] = '1'
os.environ['MPLCONFIGDIR'] = str(LOCAL / 'mpl')
os.environ['MPLBACKEND'] = 'Agg'
import numpy as np
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import FancyArrowPatch

W, H = 183, 179
INK, NOTE, RULE = '#142f40', '#486373', '#c7d6dc'
BLUE, ORANGE, TEAL = '#195a87', '#b7441c', '#00746b'
GRAY, GOLD = '#8198a5', '#92580d'
PAIRS = ('A_30', 'A_270', 'B_30', 'B_270')
STATES = ('absent', 'behind', 'outside', 'invalid', 'missing', 'rough',
          'occluded', 'agree', 'conflict')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(name, digest):
    raw = (RECORDS / name).read_text(encoding='utf-8')
    check(sha256(raw.encode()).hexdigest() == digest, name)
    return raw


def numbers():
    table = read('E057/trials.csv', '816f347db627c28ec9e0991a970eb95dbaf79f89e654bdde00f0cbfb4036bde3')
    summary = json.loads(read('E057/summary.json',
                              '05a507d0bf9112f4a31931d4fdd38d3a7c4fcd857dcc2d0e2655a466aeb814a4'))['T']
    rows = [r for r in csv.DictReader(table.splitlines()) if r['pool'] == 'T']
    idx = {(r['pair'], r['layer']): r for r in rows}
    check(len(idx) == len(rows) and {p for p, _ in idx} == set(PAIRS), 'pairs')

    def total(group, layer):
        keys = [p for p in PAIRS if group in (p, p[0], 'both')]
        sub = [idx[p, layer] for p in keys]
        return {k: sum(int(r[k]) for r in sub) for k in sub[0]
                if k not in ('pair', 'pool', 'layer', 'best_px') and not k.startswith(('error_', 'pixel_'))}

    compared = 0
    for station in ('A', 'B', 'both'):
        s = summary[station]
        for layer, expected in s['coverage'].items():
            actual = total(station, layer)
            for k, target in expected.items():
                check(actual[k] == target, (station, layer, k))
                compared += 1
        for arm in ('raw', 'G', 'H'):
            for key, layer, prefix in [('moves', 'all', 'choose'), ('hit', 'rescue', 'choose'),
                                       ('gross', 'all', 'gross'), ('rescued', 'all', 'rescued')]:
                check(total(station, layer)[prefix+'_'+arm] == s['arms'][arm][key], (arm, key))
                compared += 1
    print('summary counts checked:', compared)
    result = {}
    for pair in (*PAIRS, 'both'):
        full, target, alt, joint = (total(pair, k) for k in ('all', 'rescue', 'alt', 'eligible'))
        check(full['available'] == alt['n'] and full['eligible'] == joint['n'], pair)
        check(joint['base_conflict'] - joint['s_conflict'] == full['choose_G'], pair)
        for r in (full, target):
            for prefix in ('base_', 'alt_', 's_'):
                check(sum(r[prefix+k] for k in STATES) == r['n'], (pair, prefix))
            check(r['s_agree'] + r['s_conflict'] == r['eligible'], pair)
            check(r['choose_H'] <= r['choose_G'] <= r['eligible'] <= r['available'], pair)
        check(target['available'] == target['n'] and target['base_conflict'] == 0, pair)
        check(target['eligible'] <= target['base_agree'] and target['choose_G'] == 0, pair)
        print(pair, [(r['eligible'], r['n']) for r in (full, target)])
        result[pair] = full, target
    check((full['n'], full['available'], full['eligible'], full['choose_G'], full['choose_H'])
          == (811896, 771907, 353971, 952, 7), 'full')
    check((target['n'], target['eligible'], target['base_agree'], target['alt_conflict'])
          == (10276, 20, 21, 715), 'rescue')
    check(full['gross_raw'] == full['gross_H'] == 45704 and not summary['passed'], 'endpoint')
    return result


def cameras():
    poses = json.loads(read('E042/poses.json',
                            'cd051b7c8348f65cd32e817e999a22b27f1a94d14030e7d0b9fb8658982a0bf1'))
    # A -> B for the 30 degree lamp uses the pose from 270 degrees.
    pose = poses['B']['270']
    t = np.array(pose['transform'])
    rot = t[:3, :3]
    center = -rot.T @ t[:3, 3]
    axis = rot.T @ [0., 0., 1.]
    check(np.max(abs(rot.T @ rot - np.eye(3))) < 1e-10, 'rotation')
    check(np.max(abs(center - pose['center_in_source_m'])) < 1e-9, 'baseline')
    check(center[1] > 0 > center[2] and axis[2] > .99, 'orientation')
    print('B center and +Z in A:', center, axis)
    return center, axis


def page():
    warnings.filterwarnings('error', 'Glyph .* missing')
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ('Microsoft YaHei', 'Noto Sans SC', 'Noto Sans CJK SC') if f in fonts)
    plt.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'svg.fonttype': 'none',
                         'svg.hashsalt': 'space289', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis('off')
    return fig, ax


def txt(a, x, y, s, size=7.4, col=INK, bold=False, ha='left'):
    a.text(x, y, s, va='center', ha=ha, color=col, fontsize=size,
           weight='bold' if bold else 'normal', zorder=6)


def line(a, p, q, c=RULE, lw=.65, ls='-'):
    a.plot(*zip(p, q), color=c, lw=lw, ls=ls, solid_capstyle='butt')


def arrow(a, p, q, c=INK, lw=.85):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', color=c, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=8, zorder=3))


def mark(a, p, c, shape='o', size=5):
    a.plot(*p, shape, ms=size, mec='white', mew=.65, mfc=c, zorder=4)


def geometry(a, data):
    u, v = data['both']
    title = (f"异站能比较两解的位置占全域 {u['eligible']/u['n']:.2%}，"
             f"占可修组 {v['eligible']/v['n']:.2%}")
    txt(a, 3, 5.4, title, 11.7, bold=True)
    txt(a, 180, 5.4, 'E057   /   T 候选池', 8, NOTE, True, 'right')
    txt(a, 3, 12, 'NASA Ames POLAR 地形 11  实拍开发集     可修组按评分参考事后划分，原解轴深差 > 1 m，备选轴深差 < 50 mm。', 7.65, NOTE)
    line(a, (3, 16), (180, 16))
    txt(a, 3, 21, 'a   同一源射线上的两解，在异站沿不同射线核查', 8.85, bold=True)
    txt(a, 3, 27, 'A → B  30°    左相机侧视投影，位姿估自另一灯，候选为示意', 7.35, NOTE)
    center, axis = cameras()

    def project(x):
        return np.array([34, 37]) + 10*np.asarray(x)[[2, 1]]

    src = project([0., 0., 0.])
    eye = project(center)
    old, new = [project([0., 0., z]) for z in (1.8, 5.0)]
    arrow(a, src, new + [6, 0], BLUE, 1.15)
    arrow(a, (6, 32), (6, 40), NOTE)
    arrow(a, eye, project(center+1.55*axis), GRAY)
    for pt in (old, new):
        line(a, eye, pt, TEAL, 1)
        arrow(a, eye + .55*(pt-eye), eye + .71*(pt-eye), TEAL, 1)
    for pt, c in ((src, BLUE), (eye, TEAL)):
        mark(a, pt, c, 's', 6.4)
    for pt, label in ((old, '原解'), (new, '备选')):
        mark(a, pt, INK)
        txt(a, pt[0], 33, label, 7.5, INK, True, 'center')
    txt(a, 34, 33, 'A', 8.2, BLUE, True, 'center')
    txt(a, 8, eye[1], 'B', 8.2, TEAL, True, 'right')
    txt(a, 67, 33, '+Z 向前', 7.2, BLUE, ha='center')
    txt(a, 8, 36, '+Y 向下', 7.2, NOTE)
    txt(a, 12, 51, 'B 光轴', 7, NOTE)
    line(a, (69, 51), (79, 51), INK, 1.4)
    txt(a, 81, 51, '1 m', 7.2)
    xyz = ', '.join(f'{v:+.3f}' for v in center).replace('-', '−')
    txt(a, 3, 58, f'B 在 A 坐标系 (X, Y, Z) 中约为 ({xyz}) m', 7.25, NOTE)
    line(a, (93, 19), (93, 59))
    txt(a, 97, 21, '如何判读另一站的射线', 8.85, bold=True)
    txt(a, 97, 27, 'Δd = 候选投到该站的视差 − 该站双目预测视差', 7.55)
    txt(a, 97, 33, '近', 7.2, NOTE)
    txt(a, 180, 33, '远', 7.2, NOTE, ha='right')
    arrow(a, (102, 33), (175, 33), NOTE)
    for x, label, cond, c, shape in [(111, '自由空间冲突', 'Δd > 2 px', ORANGE, 'D'),
                                     (138.5, '相容', '|Δd| ≤ 2 px', TEAL, 'o'),
                                     (166, '疑似被遮挡', 'Δd < −2 px', GOLD, 's')]:
        mark(a, (x, 33), c, shape, 5.8)
        txt(a, x, 38.5, label, 7.55, c, True, 'center')
        txt(a, x, 44, cond, 7.25, NOTE, ha='center')
    txt(a, 97, 51, '两解各自相容或冲突，才可比较。几何规则 G 只在', 7.45)
    txt(a, 97, 57, '原解冲突且备选相容时换解。遮挡与冲突均为预测。', 7.45, bold=True)


def rates(a, data):
    line(a, (3, 62), (180, 62))
    txt(a, 3, 67, 'b   两解同时可比的位置占多少？', 8.85, bold=True)
    txt(a, 180, 67, '方向为源站 → 作证站，角度为照明方位。两列同尺度。', 7.25, NOTE, ha='right')
    txt(a, 3, 74, '方向 / 灯', 7.3, NOTE)
    labels = ['A → B   30°', 'A → B   270°', 'B → A   30°', 'B → A   270°', '合计']
    for i, label in enumerate(labels):
        txt(a, 3, 81+i*6, label, 7.6, bold=i == 4)
    for col, title, x, c in [(0, '全评分域', 25, BLUE), (1, '可修组', 105, ORANGE)]:
        txt(a, x, 74, title, 7.8, c, True)
        txt(a, x+23, 74, '0', 6.9, NOTE, ha='center')
        txt(a, x+47, 74, '60%', 6.9, NOTE, ha='center')
        txt(a, x+74, 74, '可比数 / 组内总数', 7.1, NOTE, ha='right')
        for i, key in enumerate((*PAIRS, 'both')):
            r = data[key][col]
            n, k = r['n'], r['eligible']
            rate = k/n
            check(rate <= .6, key)
            y = 81+6*i
            # Exact bar lengths. No minimum positive width.
            txt(a, x+13, y, f'{rate:.2%}', 7.7, c, i == 4, 'right')
            line(a, (x+23, y), (x+47, y), '#e3ebed', 5)
            if k:
                line(a, (x+23, y), (x+23+40*rate, y), c, 5)
            txt(a, x+74, y, f'{k:,} / {n:,}', 7.5, INK, i == 4, 'right')
    line(a, (3, 102), (180, 102))
    line(a, (102, 72), (102, 107))
    u = data['both'][0]
    txt(a, 3, 111, f"全域包括 {u['n']-u['available']:,} 处没有备选的位置。"
        f"若只在有备选的 {u['available']:,} 处统计，两解可比率为 {u['eligible']/u['available']:.2%}。", 7.45, NOTE)


def states(a, data):
    full, target = data['both']
    line(a, (3, 115), (180, 115))
    txt(a, 3, 120, 'c   为什么可修组没有触发几何换解？', 8.85, bold=True)
    txt(a, 180, 120, '分别统计两解，每列 10,276 处。条长为组内占比。', 7.25, NOTE, ha='right')
    txt(a, 3, 126, '他站判断', 7.25, NOTE)
    for x, name in [(34, '原解'), (76, '备选')]:
        txt(a, x, 126, name, 7.6, bold=True)
        txt(a, x+37, 126, '个数', 7.1, NOTE, ha='right')
    rows = [('镜后', 'behind', GRAY), ('未入幅', 'outside', GRAY),
            ('邻域预测不全', 'missing', GRAY), ('邻域不稳定', 'rough', GRAY),
            ('疑似被遮挡', 'occluded', GOLD), ('相容', 'agree', TEAL),
            ('自由空间冲突', 'conflict', ORANGE)]
    for i, (label, k, c) in enumerate(rows):
        y = 132+5.65*i
        txt(a, 3, y, label, 7.45, NOTE if c == GRAY else c, i >= 4)
        for x, field in [(34, 'base_'), (76, 'alt_')]:
            check(target[field+'invalid'] == target[field+'absent'] == 0, field)
            num = target[field+k]
            line(a, (x, y), (x+25, y), '#e7edef', 5.3)
            if num:
                line(a, (x, y), (x+25*num/target['n'], y), c, 5.3)
            txt(a, x+37, y, f'{num:,}', 7.65, INK if i < 4 else c, i >= 4, 'right')
    line(a, (117, 125), (117, 168))
    txt(a, 121, 128, f"原解冲突   {target['base_conflict']} / {target['n']:,}", 9, ORANGE, True)
    txt(a, 121, 135, f"原解相容的 {target['base_agree']} 处中，有 {target['eligible']} 处", 7.4)
    txt(a, 121, 141, '两解可比，但都不满足换解条件。', 7.4)
    txt(a, 121, 147, f"备选的 {target['alt_conflict']} 次冲突不能否决原解。", 7.4)
    txt(a, 121, 155, f"全域 G 换解 {full['choose_G']} 处，主方案 H", 7.4, NOTE)
    txt(a, 121, 161, f"再查纹理后只换了 {full['choose_H']} 处。两者都", 7.4, NOTE)
    txt(a, 121, 167, '没有选中可修组的备选。', 7.4, NOTE)
    line(a, (3, 170), (180, 170))
    txt(a, 3, 174.5, '主方案 H 未通过。全域轴深差超过 1 m 的位置仍为 45,704 处。缺少他站证据时保留原解，不能据此认定原解正确。', 7.5, bold=True)


def verify(fig):
    fig.canvas.draw()
    items = [(t.get_text(), t.get_window_extent()) for t in fig.findobj(plt.Text)
             if t.get_visible() and t.get_text()]
    hits = [(a, c) for (a, b), (c, d) in combinations(items, 2) if b.overlaps(d)]
    out = [a for a, b in items if not all(fig.bbox.contains(*p) for p in b.get_points())]
    print('labels', len(items), 'overlaps', hits, 'outside', out)
    check(not hits and not out, 'layout')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare PNG and SVG without writing')
    opts = parser.parse_args()
    data = numbers()
    fig, a = page()
    geometry(a, data)
    rates(a, data)
    states(a, data)
    verify(fig)
    for ext in ('png', 'svg', 'pdf'):
        local = ext == 'pdf'
        if local and opts.check:
            continue
        dest = (LOCAL if local else HERE) / ('space57.'+ext)
        dest.parent.mkdir(parents=True, exist_ok=True)
        buf = BytesIO()
        meta = {'Date': None} if ext == 'svg' else {'CreationDate': None} if local else {}
        fig.savefig(buf, format=ext, dpi=300, metadata=meta)
        raw = buf.getvalue()
        if ext == 'svg':
            check(b'<text ' in raw and b'<image ' not in raw, 'editable vector')
            raw = b"\n".join(b.rstrip() for b in raw.splitlines())+b"\n"
        if opts.check:
            old = dest.read_text(encoding='utf8').encode() if ext == 'svg' else dest.read_bytes()
            check(raw == old, dest.name)
        else:
            dest.write_bytes(raw)
        print(dest.name, len(raw), sha256(raw).hexdigest())
    plt.close(fig)


if __name__ == '__main__':
    main()
