"""R308. E059 paired-light evidence. Read only the two public aggregate tables."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from math import isclose
import os
from pathlib import Path
from statistics import mean
import warnings

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'records/E059'
LOCAL = HERE.parents[2] / 'local/fig308'
for name in ('OMP', 'NUMEXPR', 'OPENBLAS', 'MKL', 'BLIS'):
    os.environ[name + '_NUM_THREADS'] = '1'
os.environ['MPLCONFIGDIR'] = str(LOCAL / 'mpl')
os.environ['MPLBACKEND'] = 'Agg'
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle

W, H = 183, 184
INK, NOTE, RULE = '#142f40', '#486373', '#c7d6dc'
BLUE, RED, TEAL = '#195a87', '#b7441c', '#00746b'
COLORS = (TEAL, '#e2b256', RED, '#bfcbd3')
OTHER = ('other_fine', 'other_mid', 'other_bad', 'other_missing')
START = tuple(s+'_'+k for s in 'ABC' for k in ('30', '270'))
UNION = tuple(s+'_U' for s in 'ABC')
METHODS = ('raw', 'pc', 'M', 'F', 'H')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(name, digest):
    raw = (DATA/name).read_text(encoding='utf8')
    check(sha256(raw.encode()).hexdigest() == digest, name)
    return raw


def records():
    csv_text = read('trials.csv', 'c744b71c6f608c04d1d82b9b5d47963081a3fcf14140903df6e47300e33ee5f3')
    summary = json.loads(read('summary.json',
                              '4c979002ef94ded1d53c4759d77e0df7d7bb697c399054a71d79cfdd76dde6cf'))
    check(summary['primary'] == 'lower' and summary['split'] == 'development', 'scope')
    s = summary['areas']['lower']
    rows, full = {}, {}
    for row in csv.DictReader(csv_text.splitlines()):
        if row['area'] == 'full' and row['pair'] in START and row['method'] in ('raw', 'M'):
            full[row['pair'], row['method']] = int(row['gross'])
        if row['area'] != 'lower' or row['method'] not in METHODS:
            continue
        key = row['pair'], row['method']
        check(key not in rows, key)
        rows[key] = {k: float(v) if k.endswith('_mm') else int(v)
                     for k, v in row.items() if k in ('n', 'n_g', 'n_f', 'gross', 'gross_fine',
                     'keep_bad', 'new_bad', 'fine_bad', 'mae_f_mm', 'mae_mm', 'both', 'only30',
                     'only270', 'q', 'none', *OTHER)}
    for method in ('raw', 'M'):
        gross = sum(full[p, method] for p in START)
        check(gross == summary['areas']['full']['pair'][method]['gross'], 'full')
    check(summary['areas']['full']['rate'] < .7, 'scope sensitivity')
    starts = {p: rows[p, 'raw'] for p in START}
    for p, r in starts.items():
        check(sum(r[k] for k in OTHER) == r['gross'] == r['n_g'], p)
        check((2*r['other_fine'] > r['n_g']) == s['complement'][p], 'majority '+p)
        check(r['n'] == r['both'] + r['only'+p.split('_')[1]], 'single '+p)
    for p in UNION:
        a, b = [starts[p[0]+'_'+lamp] for lamp in ('30', '270')]
        check(a['other_bad'] == b['other_bad'] == rows[p, 'M']['other_bad'], 'paired gross '+p)
        for m in ('M', 'F', 'H'):
            u = rows[p, m]
            check(u['n'] == u['both'] + u['only30'] + u['only270'] == u['q'] - u['none'], p)
            check(a['n'] + b['n'] == u['n'] + u['both'], 'dedup '+p)
    pair, union = {}, {}
    checked = 0
    for scope, subset, methods, out in [('pair', START, METHODS, pair),
                                        ('union', UNION, ('M', 'F', 'H'), union)]:
        for m in methods:
            block = [rows[p, m] for p in subset]
            for r in block:
                check(r['gross'] == r['keep_bad']+r['new_bad'] and
                      r['fine_bad'] <= r['new_bad'], 'transitions')
            agg = {k: (mean if k.endswith('_mm') else sum)(r[k] for r in block) for k in block[0]}
            for k, v in agg.items():
                check(isclose(v, s[scope][m][k], rel_tol=1e-12), (scope, m, k))
                checked += 1
            out[m] = agg
            print(scope, m, 'gross', agg['gross'], 'fine MAE' if scope == 'pair' else 'MAE',
                  agg['mae_f_mm' if scope == 'pair' else 'mae_mm'])
    raw, main, pc = (pair[k] for k in ('raw', 'M', 'pc'))
    check(all(r['n_f'] == raw['n_f'] and r['n'] == raw['n'] for r in pair.values()), 'support')
    check(raw['n'] == union['M']['n'] + union['M']['both'], 'denominators')
    delta = {p: rows[p, 'M']['mae_f_mm'] - rows[p, 'pc']['mae_f_mm'] for p in START}
    check(all(isclose(d, s['delta_mm'][p]) for p, d in delta.items()), 'per-start changes')
    rate = 1-main['gross']/raw['gross']
    gates = dict(reduce=rate >= .70, precision=mean(delta.values()) <= .1,
                 protect=max(delta.values()) <= 1,
                 union=all(union['M'][k] <= union[m][k] for k in ('mae_mm', 'gross') for m in ('F', 'H')))
    check(isclose(mean(delta.values()), main['mae_f_mm']-pc['mae_f_mm']), 'equal weights')
    check(isclose(rate, s['rate']) and gates == s['checks'] and sum(gates.values()) == 1
          and not s['passed'] and not summary['passed'], 'decision')
    check(max(delta, key=delta.get) == 'B_30' and min(START, key=lambda p:
          starts[p]['other_fine']/starts[p]['n_g']) == 'B_30', 'example')
    print(checked, 'aggregates checked;', gates)
    return starts, pair, union, delta, rate


def page():
    warnings.filterwarnings('error', 'Glyph .* missing')
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ('Microsoft YaHei', 'Noto Sans SC', 'Noto Sans CJK SC') if f in fonts)
    plt.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'svg.fonttype': 'none',
                         'svg.hashsalt': 'dual59', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis('off')
    return fig, ax


def txt(a, x, y, s, size=7.4, col=INK, bold=False, ha='left'):
    a.text(x, y, s, va='center', ha=ha, color=col, fontsize=size,
           weight='bold' if bold else 'normal', zorder=6)


def line(a, p, q, c=RULE, lw=.65, ls='-'):
    a.plot(*zip(p, q), color=c, lw=lw, ls=ls, solid_capstyle='butt')


def bar(a, x, y, w, color, h=3):
    if w:
        a.add_patch(Rectangle((x, y-h/2), w, h, facecolor=color, edgecolor='none'))


def complement(a, starts, raw):
    txt(a, 3, 5.5, '双灯融合 M 减少了超米记录，原细层误差却高于单灯精修', 11.35, bold=True)
    txt(a, 180, 5.5, 'E059   /   同站双灯', 8.1, NOTE, True, 'right')
    txt(a, 3, 12, 'NASA Ames POLAR 11 实拍开发集   ·   三站各两灯，限两位读图者都判为地形的区域。按配准扫描评分，重复地址不独立。', 7.3, NOTE)
    line(a, (3, 16), (180, 16))
    txt(a, 3, 21, 'a   原双目轴深误差超过 1 m 时，另一灯的原双目结果如何？', 8.75, bold=True)
    txt(a, 180, 21, '每行分母含另一灯缺失的位置', 7.3, NOTE, ha='right')
    txt(a, 3, 28, '起点', 7.2, NOTE)
    txt(a, 34, 28, '原超米数', 7.2, NOTE, ha='right')
    txt(a, 38, 28, '0', 7.1, NOTE, ha='center')
    txt(a, 70, 28, '50%', 7.1, NOTE, ha='center')
    txt(a, 102, 28, '100%', 7.1, NOTE, ha='center')
    txt(a, 119, 28, '细层占比', 7.2, TEAL, True, 'right')
    heads = [134, 150, 165, 180]
    for x, name, c in zip(heads, ('细层', '中间', '超米', '缺失'), COLORS):
        bar(a, x-9.5, 28, 2.6, c, 2.6)
        txt(a, x, 28, name, 7.3, ha='right')
    for i, (p, r) in enumerate([*starts.items(), ('合计', raw)]):
        y = 34 + i*5.8
        special = p == 'B_30'
        total = p == '合计'
        if special:
            bar(a, 2, y, 179, '#fff2e9', 5.5)
        label = p if total else p.replace('_', '  ')+'°'
        txt(a, 3, y, label, 7.6, RED if special else INK, special or total)
        n = r['n_g']
        txt(a, 34, y, f'{n:,}', 7.45, INK, total, 'right')
        x = 38
        for key, c, pos in zip(OTHER, COLORS, heads):
            w = 64*r[key]/n
            bar(a, x, y, w, c, 3.4)
            x += w
            txt(a, pos, y, f'{r[key]:,}', 7.45, INK, total or special and key == 'other_fine', 'right')
        txt(a, 119, y, f"{r['other_fine']/n:.2%}", 7.4, TEAL, True, 'right')
    line(a, (70, 31), (70, 71), INK, .55, (0, (2, 2)))
    line(a, (3, 65.8), (180, 65.8))
    txt(a, 3, 75, '细层与中间层的轴深误差都 ≤ 1 m，视差误差分别为 ≤ 1 px 和 > 1 px。B 站两行各有 508 条仍超米，按名义地址只计 508 处。', 7.2, NOTE)


def tradeoff(a, pair, delta, rate):
    raw, m, pc = (pair[k] for k in ('raw', 'M', 'pc'))
    line(a, (3, 79), (180, 79))
    txt(a, 3, 84, 'b   超米记录减少了多少？原来较准的位置付出了什么代价？', 8.75, bold=True)
    txt(a, 180, 84, '固定六个起点，左右均越小越好', 7.3, NOTE, ha='right')
    txt(a, 3, 91, '方法', 7.35, NOTE)
    txt(a, 29, 91, f"超米总数  /  {raw['n']:,} 条", 7.5, RED, True)
    txt(a, 94, 91, '其中新增', 7.15, NOTE, ha='right')
    txt(a, 101, 91, f"原细层 MAE（mm）  六组等权，共 {raw['n_f']:,} 条", 7.4, TEAL, True)
    def pos(mm):
        return 103+5.35*(mm-14)
    for tick in (14, 16, 18, 20, 22, 24):
        line(a, (pos(tick), 95), (pos(tick), 124), RULE, .48)
        txt(a, pos(tick), 127, str(tick), 7, NOTE, ha='center')
    limit = pc['mae_f_mm']+.1
    line(a, (pos(limit), 95), (pos(limit), 124), BLUE, .82, (0, (3, 2)))
    for i, (key, label) in enumerate(zip(METHODS, ('原双目', '单灯精修 PC', '双灯融合 M', '双灯一致性 F', '双灯联合 H'))):
        y = 97.5 + i*6
        r = pair[key]
        bold = key == 'M'
        txt(a, 3, y, label, 7.4, INK, bold)
        bar(a, 29, y, 36*r['gross']/50000, RED)
        txt(a, 79, y, f"{r['gross']:,}", 7.5, INK, bold, 'right')
        txt(a, 94, y, f"{r['new_bad']:,}", 7.5, NOTE, bold, 'right')
        err = r['mae_f_mm']
        a.plot(pos(err), y, 'D' if bold else 'o', color=TEAL, ms=5.2, mec='white', mew=.65)
        txt(a, 180, y, f'{err:.2f}', 7.6, TEAL, bold, 'right')
    txt(a, 29, 127, '0', 7, NOTE, ha='center')
    txt(a, 65, 127, '50,000', 7, NOTE, ha='center')
    line(a, (29, 124.3), (65, 124.3))
    txt(a, 3, 133, f"M 净减 {rate:.2%}，但新增超米中有 {m['fine_bad']:,} 条来自原细层。", 7.45, INK, True)
    txt(a, 101, 133, f'虚线为六组均值上限 PC + 0.10 mm，M 比 PC 多 {mean(delta.values()):.2f} mm。', 7.25, BLUE, True)
    txt(a, 3, 139, f"M 将原超米中的 {m['gross_fine']:,} 条转为细层，仍超米 {m['keep_bad']:,} 条。", 7.35, NOTE)
    txt(a, 101, 139, f"B 30° 退化最大，M 比 PC 多 {delta['B_30']:.2f} mm，单组上限为 1 mm。", 7.25, NOTE)


def address(a, union):
    u = union['M']
    line(a, (3, 143), (180, 143))
    txt(a, 3, 148, 'c   每站每个地址只交一个答案', 8.75, bold=True)
    txt(a, 3, 154.5, f"两灯都有解的 {u['both']:,} 个地址在 b 中各计两次。", 7.5)
    txt(a, 3, 161, f"去重后   {u['n']+u['both']:,} − {u['both']:,} = {u['n']:,} 个地址", 7.6, BLUE, True)
    txt(a, 3, 167.5, f"并集包含仅一灯有解的 {u['only30']+u['only270']:,} 个地址。", 7.45, NOTE)
    line(a, (91, 146), (91, 170))
    txt(a, 96, 148, '双灯方法', 7.3, NOTE)
    txt(a, 134, 148, '三站超米总数', 7.3, RED, True, 'right')
    txt(a, 180, 148, '三站等权 MAE（mm）', 7.3, TEAL, True, 'right')
    for y, (k, r) in zip((154.5, 161, 167.5), union.items()):
        txt(a, 99, y, k, 7.7, bold=True)
        bar(a, 106, y, 16*r['gross']/6000, RED)
        txt(a, 134, y, f"{r['gross']:,}", 7.5, ha='right')
        bar(a, 141, y, 24*r['mae_mm']/90, TEAL)
        txt(a, 180, y, f"{r['mae_mm']:.2f}", 7.5, ha='right')
    line(a, (3, 172), (180, 172))
    txt(a, 3, 178, '四项判据中，M 只通过超米数净减至少七成这一项。整个并集上，H 的轴深平均绝对误差（MAE）和超米数均低于 M。', 7.5, bold=True)


def figure():
    starts, pair, union, delta, rate = records()
    fig, ax = page()
    complement(ax, starts, pair['raw'])
    tradeoff(ax, pair, delta, rate)
    address(ax, union)
    return fig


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
    fig = figure()
    verify(fig)
    for ext in ('png', 'svg', 'pdf'):
        local = ext == 'pdf'
        if local and opts.check:
            continue
        dest = (LOCAL if local else HERE) / ('dual59.'+ext)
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
