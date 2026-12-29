"""Produce only aggregated, non-invertible views of the A_30 development pair."""
import argparse
import io
import itertools
import json
import os
from pathlib import Path
import sys
import warnings

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2]/'local'
for key in ('OMP', 'MKL', 'OPENBLAS', 'NUMEXPR'):
    os.environ[key+'_NUM_THREADS'] = '1'
os.environ['MPLCONFIGDIR'] = str(LOCAL/'fig355/mpl')
os.environ['MPLBACKEND'] = 'Agg'
sys.path.insert(0, str(HERE))
import numpy as np
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Rectangle
from source import collect, require, METHODS

INK, NOTE, LINE, GRAY = '#142f44', '#476071', '#bbccd3', '#c5cacf'
TEAL, RED, BLUE = '#007e7a', '#b7391e', '#2154a3'
W, H = 183, 204
LEVELS = [[0, 1, 10, 25, 50, 75, 100], [0, 10, 20, 50, 100, 200, 500, 1000]]
COLORS = [['#ecf6f5', '#b2e5df', '#5cc6c3', '#208e9f', '#126077', '#0b304d'],
          ['#fff8e3', '#ffe7ac', '#ffcc7c', '#f89b48', '#e7672d', '#b53423', '#691728']]


def draw(maps, curves, stats):
    warnings.filterwarnings('error', 'Glyph .* missing')
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next(k for k in ('Microsoft YaHei', 'Noto Sans SC', 'Noto Sans CJK SC') if k in names)
    plt.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'svg.fonttype': 'none',
                         'svg.hashsalt': 'R355', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis('off')

    def text(x, y, s, size=7, color=INK, bold=False, align='left'):
        ax.text(x, y, s, fontsize=size, weight='bold' if bold else 'normal', color=color,
                va='center', ha=align, zorder=7)

    def line(x, y, u, v, color=LINE, lw=.5, ls='-'):
        ax.plot([x, u], [y, v], color=color, lw=lw, ls=ls, zorder=4, solid_capstyle='butt')

    def box(x, y, w, h, color):
        ax.add_patch(Rectangle([x, y], w, h, fc=color, ec='none', zorder=2))

    text(3, 5.4, '超米点最少，原本准确的地方还准吗？', 11.5, INK, True)
    text(180, 5.5, 'NASA Ames POLAR T11    /    A 站 30°', 7.4, NOTE, True, 'right')
    text(3, 12, '地面仿月台架实拍  ·  同一训练左眼  ·  四种结果都在主域全答  ·  比较沿相机前向的轴深 Z，不代表地形高程', 7.25, NOTE)
    line(3, 16.6, 180, 16.6)
    lefts = [24, 108]
    width = 71
    height = width*64/775
    text(3, 21.8, '计分位置', 7.4, NOTE, True)
    text(3, 28, '上带 480–543', 6.6, NOTE)
    text(3, 33, '下带 672–735', 6.6, NOTE)
    titles = ['a   轴深误差超 1 m 的比例', 'b   原细层的封顶平均误差']
    for j, x in enumerate(lefts):
        text(x, 21.8, titles[j], 8.45, INK, True)
        text(x+width, 21.8, ['主域 75,660 点', '原细层 50,703 点'][j], 7.1, NOTE, False, 'right')
        levels, colors = LEVELS[j], COLORS[j]
        step = (width-9)/len(colors)
        for i, color in enumerate(colors):
            box(x+i*step, 26.3, step+.02, 2.4, color)
        for i, val in enumerate(levels):
            text(x+i*step, 31.6, str(val), 6.6, NOTE, False, 'center')
        text(x+width, 27.4, ['%', 'mm'][j], 7.2, NOTE, True, 'right')
    labels = ['原双目', '视差锚定', '仅一级起步', '一、二级起步']
    for r, method in enumerate(METHODS):
        t = 38+22*r
        s = stats['methods'][method]
        line(3, t-3, 180, t-3)
        text(3, t+4, method, 9, RED if r == 2 else INK, True)
        text(3, t+10, labels[r], 6.7, NOTE)
        text(3, t+15, ['基线', 'E069', 'E071', 'E071'][r], 6.4, NOTE)
        for j, x in enumerate(lefts):
            total = f"{s['pooled']['main']:,} 点" if j == 0 else f"{s['fine_mm']:.3f} mm"
            text(x, t, total, 8.2, TEAL if not j else RED, True)
            extra = (f"上 {s['480']['main']:,}　下 {s['672']['main']:,}" if not j
                     else f"横向 4 px 差值误差  {s['x4f_mm']:.3f} mm")
            text(x+width, t, extra, 6.75, NOTE, False, 'right')
            colors = COLORS[j]+[GRAY]
            norm = BoundaryNorm(LEVELS[j], len(COLORS[j]), clip=True)
            for k, data in enumerate(maps[method][j]):
                top = t+3.4+k*(height+1.0)
                text(x-1, top+height/2, '上下'[k], 6.1, NOTE, False, 'right')
                # Only quantised bin classes enter the SVG. Combine adjacent runs.
                keys = np.where(np.isfinite(data), norm(data), len(colors)-1)
                for row, a in enumerate(keys):
                    cuts = np.r_[0, 1+np.flatnonzero(np.diff(a)), len(a)]
                    for start, end in zip(cuts, cuts[1:]):
                        box(x+width*start/31, top+height*row/8,
                            width*(end-start)/31+.01, height/8+.01, colors[a[start]])
                ax.add_patch(Rectangle([x, top], width, height, ec='#93a6b0', fc='none', lw=.32, zorder=3))
    box(3, 123.6, 3.2, 2.8, GRAY)
    text(7.7, 125, '灰格为对应分母不足 20 点。每格 25 列 × 8 行，图像列向右、行向下，两带间隔省略。', 7, NOTE)
    text(180, 125, '全图列 800–1574 px', 7, NOTE, True, 'right')
    line(3, 129, 180, 129)
    text(3, 134, 'c   上带正中 16 行的相对轴深剖面', 8.7, INK, True)
    text(180, 134, '全图行 504–519  ·  每 25 列取中位数，各自去直线趋势', 7, NOTE, False, 'right')
    text(3, 140, '距平 (mm)', 7, NOTE)
    x0, x1 = 17, 179
    def py(v):
        return 152-v*.032
    for v in [200, 0, -250, -500, -750, -1000]:
        text(x0-1.7, py(v), str(v), 6.8, NOTE, False, 'right')
        line(x0, py(v), x1, py(v), '#829ba9' if not v else '#d8e2e7', .65 if not v else .42)
    xx = x0+(np.arange(31)+.5)/31*(x1-x0)
    for i, tick in enumerate(range(800, 1575, 125)):
        u = x0+i*(x1-x0)/6.2
        line(u, py(-1000), u, py(-1000)+1.1, NOTE)
        text(u, 187.5, str(tick), 6.8, NOTE, False, 'center')
    text(3, 187.5, '列 / px', 6.8, NOTE)
    for k, name, u, color, style, marker in [
            ('ref', '扫描参考', 93, INK, '-', ''), ('SGBM', 'SGBM', 122, BLUE, '--', 'o'),
            ('hard', 'hard', 151, RED, '-', 'D')]:
        ax.plot(xx, py(np.round(curves[k])), color=color, lw=1.25 if k == 'ref' else 1,
                marker=marker, ms=2.4, mfc='white', mew=.7, ls=style, zorder=5)
        line(u, 140, u+7, 140, color, 1.15, style)
        if marker:
            ax.plot(u+3.5, 140, marker, ms=2.7, mfc='white', mec=color, mew=.7, zorder=6)
        text(u+8.5, 140, name, 7.1, color, True)
    text(21, 165.3, 'hard 的 802 处超米全在上带原细层。', 7.6, INK, True)
    text(21, 173, '原双目的 7,785 处超米全在下带，两组位置没有重合。', 7.2, NOTE)
    text(21, 180.1, 'hard 部分曲线变平，第 1,412 列附近的轴深却骤减。', 7.2, NOTE)
    idx = int(np.argmin(curves['hard']))
    line(xx[idx]+.7, py(curves['hard'][idx])-.4, xx[idx]+4.5, 179, RED, .7)
    text(xx[idx]+5, 178.4, f"−{-curves['hard'][idx]:.0f} mm", 7.4, RED, True)
    line(3, 191, 180, 191)
    text(3, 194.9, '原细层由原双目圈定，轴深误差 ≤ 1 m 且视差误差 ≤ 1 px。封顶均值将每个绝对误差最多按 1 m 计。', 7.1)
    text(3, 200.4, '横差比较原细层同一行相隔 4 px 的两点轴深差，共 47,778 对。剖面正值向远，展示相对形状，不评价绝对位置。', 6.95, NOTE)
    fig.canvas.draw()
    boxes = [(t.get_text(), t.get_window_extent()) for t in ax.texts]
    conflicts = [(a, b) for (a, p), (b, q) in itertools.combinations(boxes, 2) if p.overlaps(q)]
    require(not conflicts, str(conflicts))
    require(all(fig.bbox.contains(*p) for _, b in boxes for p in b.get_points()), 'clipped text')
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path, help='parent of e69/ and e71/')
    parser.add_argument('--polar', required=True, type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    maps, curves, stats = collect(args.base, args.polar)
    fig = draw(maps, curves, stats)
    folder = LOCAL/'fig355'
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg', 'json'):
        data = io.BytesIO()
        if ext == 'json':
            data.write((json.dumps(stats, indent=2, allow_nan=False)+'\n').encode())
        else:
            fig.savefig(data, format=ext, dpi=220, metadata={'Date': None} if ext == 'svg' else {})
            if ext == 'svg':
                data = io.BytesIO(b'\n'.join(s.rstrip() for s in data.getvalue().splitlines())+b'\n')
        name = 'scene.'+ext
        if args.check:
            require((HERE/name).read_bytes() == data.getvalue(), name+' differs')
        else:
            (folder/name).write_bytes(data.getvalue())
        print(name, len(data.getvalue()))
    plt.close(fig)
