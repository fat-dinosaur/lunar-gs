"""Draw the R213 discrete scan and identify the separate R211 witness."""
import argparse
import csv
from decimal import Decimal as D
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import warnings

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "reviews"
for key in ("OPENBLAS", "MKL", "OMP", "BLIS", "NUMEXPR"):
    os.environ[key + "_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = str(HERE.parents[2] / "local/midpoint213/mpl")
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
from matplotlib import pyplot as plt, rcParams
from matplotlib.lines import Line2D

warnings.filterwarnings("error", "Glyph .* missing")
W, H = 183, 159  # mm
INK, NOTE, HAIR = "#142d3d", "#445b68", "#c2ced2"
BLUE, RUST, TEAL = "#005d8a", "#ad4311", "#006d61"
LIMIT = D("0.08")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read(name, expected):
    s = (SRC / name).read_text(encoding="ascii")
    check(sha256(s.encode()).hexdigest() == expected, name)
    return s


def archive():
    meta = json.loads(read("R213/cycles.json", "19254a6af1223f29a20f151d9003db80784ed3955ea19ed464772d6d6719a983"))
    grid = read("R213/sun.csv", meta["sha256"])
    rows = [list(map(D, row)) for row in list(csv.reader(grid.splitlines()))[1:]]
    check([r[0] * 1000 for r in rows] == list(range(350, 561)), "grid")
    for j, last in ((1, 506), (3, 535)):
        first = 448 if j == 1 else 350
        passed = [int(r[0] * 1000) for r in rows if r[j] > LIMIT]
        check(passed == list(range(first, last + 1)), "crossings")
        check(all(0 <= r[j+1]-r[j] < D("4e-9") and
                  (r[j] > LIMIT or r[j+1] < LIMIT) for r in rows), "enclosures")
        print(("mixture" if j == 1 else "LS"), len(passed), first, last)
    check(all(u[3] > v[4] for u, v in zip(rows, rows[1:])), "decreasing LS")
    peak = rows[489-350]
    check(peak[1] > max(r[2] for r in rows if r != peak), "grid maximum")
    locks = meta["locks"]
    special = []
    for k in ("match1", "middle", "match2"):
        pair = locks[k]
        x, y = D(pair["height"][0]), D(pair["gap"][0])
        check(y > LIMIT, k)
        special.append((float(x), float(y)))
    check(D(locks["match1"]["gap"][0]) > peak[2] and
          peak[1] > D(locks["middle"]["gap"][1]), "off-grid comparison")
    starts = [float(r["start"][0]) for r in meta["root_data"]]
    check(all(r["steps"] == 135 and D(r["left"][0]) > 0 > D(r["right"][1])
              for r in meta["root_data"]), "closure brackets")
    bounds = read("R211/bounds.csv", "ba522bdec72e64cbbc77199662ec9e62d5e5be54cd2fcafb25e86d9478b02e59")
    b = {(g, k): (D(l)/10**15, D(h)/10**15)
         for g, k, l, h in list(csv.reader(bounds.splitlines()))[1:]}
    check(b["low", "h"][0] == rows[0][0] and
          b["low", "gain_lo"][1] < b["example", "log_gain"][0] <=
          b["example", "log_gain"][1] < b["low", "gain_hi"][0] and
          b["example", "third_distance"][1] < D(".018741"), "low light witness")
    check(D(locks["middle"]["height"][0]) <= b["geometry", "lock"][0] <=
          b["geometry", "lock"][1] <= D(locks["middle"]["height"][1]), "same mean")
    bands = read("R211/bands.csv", "4dd3272558e963ac0fa3747a4767c41864f0ad7bbe18474674b6597f1ba4bd09")
    cases = [r for r in csv.DictReader(bands.splitlines()) if r["case"] == "mixed_lock"]
    check([int(r["center"]) for r in cases] == [-29, 34, -44, 44] and
          all(min(int(r[f"factor{j}_lo_x1e15"]) for j in (1, 2)) > 10**15
              for r in cases), "area factors")
    return np.array(rows, float).T, special, starts


def text(x, y, label, size=7.6, color=INK, bold=False, ha="left"):
    plt.gcf().text(x/W, 1-y/H, label, fontsize=size, ha=ha, va="center", color=color,
                   weight="bold" if bold else "normal")


def axes(x, y, w, h):
    return plt.gcf().add_axes([x/W, 1-(y+h)/H, w/W, h/H])


def rule(x, y, u, v):
    fig = plt.gcf()
    fig.add_artist(Line2D([x/W, u/W], [1-y/H, 1-v/H], color=HAIR, lw=.55,
                          transform=fig.transFigure))


def tag(ax, x, y, label, color, ha="left", target=None, bold=False):
    arrow = dict(arrowstyle="-", color=color, lw=.65, shrinkB=2.6) if target else None
    ax.annotate(label, xy=target or (x, y), xytext=(x, y), ha=ha, va="center",
                color=color, weight="bold" if bold else "normal", arrowprops=arrow)


def scan(data):
    x, mix, _, ls, _ = data
    text(3, 5.6, "低太阳增大纯 LS 的分离间隙，却容许混合反射下的凸起与平地同像", 11.5, bold=True)
    text(3, 12, "理论模型   /   第三相机取两旧视线的斜率中点，第三光沿假设弧西支移动。每个点读数的对数误差至多 0.01。", 7.8, NOTE)
    text(3, 20, "a   凸起与平地的保守间隙  A − B", 9, bold=True)
    text(179, 20, "R213   /   211 个格点，步长 0.001，未插值", 7.5, NOTE, ha="right")
    ax = axes(13, 24, 165, 61)
    ax.set(xlim=(.346, .564), ylim=(-.009, .184), xticks=np.arange(35, 57, 3)/100,
           yticks=np.arange(5)*.04)
    ax.xaxis.set_major_formatter("{x:.3f}")
    ax.yaxis.set_major_formatter("{x:.2f}")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4e7", linewidth=.47)
    ax.axhline(float(LIMIT), color=INK, lw=.85, ls=(0, (5, 3)))
    ax.plot(x, ls, "o", color=BLUE, ms=1.65, mew=0)
    ax.plot(x, mix, "s", color=RUST, ms=1.55, mew=0)
    chosen = mix > float(LIMIT)
    ax.plot(x[chosen], mix[chosen], "|", color=RUST, ms=3.3, mew=1.55)
    for y, c, sym in ((ls[0], BLUE, "o"), (mix[0], RUST, "s")):
        ax.plot(x[0], y, sym, ms=5.2, color=c, mec="white", mew=.6)
    tag(ax, .355, .171, f"{ls[0]:.6f}", BLUE, target=(x[0], ls[0]), bold=True)
    tag(ax, .358, .003, f"{mix[0]:.6f}", RUST, target=(x[0], mix[0]), bold=True)
    tag(ax, .400, .154, "两面均为纯 LS   ·   186 点过线", BLUE, target=(.413, ls[63]), bold=True)
    tag(ax, .354, .068, "两面各自混合 LS 与 Lambert", RUST, target=(.418, mix[68]), bold=True)
    tag(ax, .354, .053, "空间可变，同一点跨景固定", NOTE)
    tag(ax, .354, .092, "间隙 > 0.08 即保证可分", INK, bold=True)
    for v in x[chosen][[0, -1]]:
        ax.plot([v, v], [.054, .076], color=RUST, lw=.6, ls=":")
    ax.plot(x[chosen], np.full(chosen.sum(), .054), "|", ms=4, mew=.85, color=RUST)
    tag(ax, .477, .038, "混合过线  59 / 211", RUST, "center", bold=True)
    tag(ax, .477, .024, "首点 0.448    末点 0.506", NOTE, "center")
    tag(ax, .512, .129, "峰区见 c", NOTE, target=(.489, mix[139]))
    text(95.5, 94, "第三光单位向量的上分量（无量纲）", 7.8, ha="center")


def profile(starts):
    text(3, 102, "b   两条闭轨从哪里出发", 8.8, bold=True)
    text(85, 102, "沿基线方向剖面", 7.4, NOTE, ha="right")
    ax = axes(9, 107, 73, 21)
    q = np.linspace(-64, 64, 301)
    h = 2*np.exp(-q*q/2048)
    ax.fill_between(q, h, color="#e1efec")
    ax.plot(q, h, color=TEAL, lw=1.25)
    ax.axhline(0, color=INK, lw=.9)
    ax.set(xlim=(-64, 64), ylim=(-.18, 2.3), xticks=[-60, -30, 0, 30, 60], yticks=[0, 1, 2])
    ax.spines["bottom"].set_visible(False)
    ax.plot(starts, [0, 0], "o", color=INK, ms=4.2, clip_on=False)
    for x, name in zip(starts, ("西环", "东环")):
        tag(ax, x, .49, name, INK, "center", bold=True)
    tag(ax, 0, 1.43, "凸起", TEAL, "center", bold=True)
    tag(ax, 0, .42, "平地", INK, "center")
    tag(ax, -61, 2, "高 (m)", NOTE)
    tag(ax, 61, 2, "竖向 ×14.8", NOTE, "right")
    text(45, 136, "参考面坐标  q (m)    ·    向东侧为正", 7.3, NOTE, ha="center")
    text(3, 142, "每环 135 步。用西、东两环的平均对数亮度差之差判别。", 7.35)


def zoom(data, special):
    text(92, 102, "c   分母均值可用，但间隙并非最大", 8.8, bold=True)
    x, mix = data[:2]
    use = (x >= .489) & (x <= .490)
    ax = axes(105, 107, 73, 21)
    ax.set(xlim=(.48890, .49010), ylim=(.09635, .09696),
           xticks=[.489, .4895, .490], yticks=[.0964, .0966, .0968])
    ax.grid(axis="y", color="#dce4e7", lw=.5)
    ax.xaxis.set_major_formatter("{x:.4f}")
    ax.yaxis.set_major_formatter("{x:.4f}")
    ax.plot(x[use], mix[use], "s", color=RUST, mew=0, ms=4)
    for a, b in special[:2]:
        ax.plot(a, b, "D", mfc="white", mec=TEAL, ms=4, mew=1)
    tag(ax, .48908, .09668, "格点最高", RUST, target=(x[139], mix[139]), bold=True)
    tag(ax, .48924, .09690, "锁定 1   0.489055", TEAL, target=special[0])
    tag(ax, .48989, .09668, "均值   0.489956", TEAL, "right", special[1])
    text(92, 136, "坐标含义同 a。方块为格点，菱形为另算的非格点方案。", 7.25, NOTE)
    text(92, 142, "锁定 1 的间隙约 0.096827，高于均值方案的 0.096477。", 7.35)


def figure():
    data, special, starts = archive()
    rcParams.update({"font.family": ["Liberation Sans", "Arial", "Segoe UI", "Microsoft YaHei"],
                     "font.size": 7.55, "text.color": INK, "axes.edgecolor": NOTE,
                     "axes.linewidth": .55, "axes.spines.right": False, "axes.spines.top": False,
                     "svg.fonttype": "none", "svg.hashsalt": "midpoint213"})
    for axis in ("x", "y"):
        for key, value in {"color": NOTE, "labelsize": 7.15, "major.width": .55,
                           "major.size": 2, "major.pad": 2}.items():
            rcParams[axis+"tick."+key] = value
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=160)
    scan(data)
    rule(3, 97.5, 180, 97.5)
    rule(88.5, 100, 88.5, 143)
    profile(starts)
    zoom(data, special)
    rule(3, 146, 180, 146)
    text(3, 150.4, "R211  独立构造", 7.8, RUST, True)
    text(30, 150.4, "在 0.350，纯 LS 凸起与混合平地可共用三幅观测图。仅凭 a 中未过线，不能推出同像。", 7.65)
    text(3, 155.7, "另在分母均值处，18 个定制正面积积分可分凸起、平地和凹坑。该三分保证未用上图的点读数，也未验证实测像元。", 7.45, NOTE)
    return fig


def labels(fig):
    fig.canvas.draw()
    items = [(t.get_text(), t.get_window_extent()) for t in fig.findobj(plt.Text)
             if t.get_visible() and t.get_text()]
    collisions = [(a, c) for (a, b), (c, d) in combinations(items, 2) if b.overlaps(d)]
    outside = [a for a, b in items if not all(fig.bbox.contains(*p) for p in b.get_points())]
    print(len(items), "text objects, overlaps", collisions, "outside", outside)
    check(not collisions and not outside, "layout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare to saved files")
    args = parser.parse_args()
    fig = figure()
    labels(fig)
    for ext in ("svg", "png"):
        path = HERE / ("midpoint." + ext)
        buf = BytesIO()
        fig.savefig(buf, format=ext, dpi=300, metadata={"Date": None} if ext == "svg" else {})
        raw = buf.getvalue()
        if ext == "svg":
            check(b"<image " not in raw and b"<text " in raw, "editable SVG")
            raw = b"\n".join(b.rstrip() for b in raw.splitlines())+b"\n"
        if args.check:
            saved = path.read_text(encoding="utf8").encode() if ext == "svg" else path.read_bytes()
            check(raw == saved, path.name)
        else:
            path.write_bytes(raw)
        print(path.name, len(raw), sha256(raw).hexdigest())
    plt.close(fig)


if __name__ == "__main__":
    main()
