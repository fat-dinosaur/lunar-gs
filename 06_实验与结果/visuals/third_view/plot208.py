"""Third-view construction. Offline publication plates from R204 and R208."""
import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2]/"local/third208"
for var in ("OMP", "NUMEXPR", "BLIS", "OPENBLAS", "MKL"):
    os.environ[var+"_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = str(LOCAL/"mpl")
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import numpy as np
import psutil
from matplotlib import pyplot as plt, colors, rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from itertools import combinations
import model208 as m
from model208 import check

proc = psutil.Process()
if hasattr(proc, "cpu_affinity"):
    proc.cpu_affinity(proc.cpu_affinity()[:1])

W, H = 183, 186
INK, NOTE, HAIR = "#152c3b", "#415867", "#bdcbd1"
ONE, TWO, THREE = "#ab4713", "#005c82", "#694782"
PALE1, PALE2 = "#f9d1ad", "#b8ddea"


class Page:
    def __init__(self, zh):
        self.zh = zh
        rcParams.update({"font.family": ["Liberation Sans", "Arial", "Segoe UI"] +
                         (["Microsoft YaHei"] if zh else []), "font.size": 7.2,
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": NOTE,
                         "axes.linewidth": .55, "axes.spines.right": False,
                         "axes.spines.top": False, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "svg.hashsalt": "third208", "image.composite_image": False})
        for key in ("x", "y"):
            for field, val in {"color": NOTE, "labelsize": 6.75, "major.width": .55,
                               "major.pad": 1.7, "major.size": 2}.items():
                rcParams[key+"tick."+field] = val
        self.fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=150)

    def tr(self, a, b):
        return a if self.zh else b

    def txt(self, x, y, s, size=7.2, col=INK, bold=False, ha="left"):
        self.fig.text(x/W, 1-y/H, s, ha=ha, va="center", fontsize=size, color=col,
                      weight="bold" if bold else "normal")

    def label(self, x, y, k, zh, en):
        self.txt(x, y, k, 10, bold=True)
        self.txt(x+5, y, self.tr(zh, en), 8.25, bold=True)

    def ax(self, x, y, w, h):
        return self.fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H])

    def line(self, x, y, u, v):
        self.fig.add_artist(Line2D([x/W, u/W], [1-y/H, 1-v/H], transform=self.fig.transFigure,
                                   color=HAIR, lw=.6))


def targets(pg, values):
    pg.label(3, 4, "a", "复用旧视向仍可混淆凸起与平地", "Reusing a view can leave mound and flat ambiguous")
    cmap = colors.LinearSegmentedColormap.from_list("target", ["#152d47", "#47778c", "#c4d9cc", "#fff1c3"])
    norm = colors.Normalize(.35, 1.4)
    check(.35 < values.min() < values.max() < 1.4, "intensity scale")
    for j, x in enumerate((10.5, 41.5)):
        ax = pg.ax(x, 11, 28, 28)
        ax.imshow(values[j], extent=(-64.125, 64.125, -64.125, 64.125),
                  origin="lower", interpolation="none", cmap=cmap, norm=norm)
        ax.set(xlim=(-64, 64), ylim=(-64, 64), xticks=[-48, 0, 48], yticks=[-48, 0, 48] if not j else [])
        pg.txt(x+14, 8.3, pg.tr("原图 ", "Old view ")+str(j+1), 7.1, [ONE, TWO][j], True, "center")
    pg.txt(3, 10.2, "N", 6.9, NOTE)
    cb = pg.ax(73.5, 11, 2.6, 28)
    for a in np.linspace(.35, 1.4, 141):
        cb.axhspan(a, a+.015, fc=cmap(norm(a)), ec="none")
    cb.set(ylim=(.35, 1.4), xticks=[], yticks=[.35, .7, 1.05, 1.4])
    cb.yaxis.tick_right()
    cb.spines[:].set_visible(True)
    pg.txt(44, 46.7, pg.tr("东、北 (m)   ·   目标亮度，共用线性色标", "E, N (m)   ·   target intensity, shared linear scale"),
           7, NOTE, ha="center")
    pg.txt(44, 51.6, pg.tr("两图先固定，补拍策略后选", "Both targets are fixed before choosing the third shot"),
           7.15, INK, True, "center")


def directions(pg, info):
    pg.label(91, 4, "b", "第三视向介于两个旧视向之间", "An intermediate third view")
    a = np.array(info["a"])
    pg.txt(180, 4, "a₃ = 0.7a₁ + 0.3a₂", 7.1, THREE, True, "right")
    ax = pg.ax(92, 9, 33, 32)
    ax.set(aspect="equal", xlim=(-.60, .60), ylim=(-.05, 1.15))
    ax.set_axis_off()
    ax.plot([-.57, .57], [0, 0], color=INK, lw=.8)
    ax.plot([0, 0], [0, 1.04], color=HAIR, lw=.6, ls="--")
    for j, col in enumerate((ONE, TWO, THREE)):
        ax.annotate("", xy=(a[j, 0], 1), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.5, color=col, mutation_scale=8,
                                    shrinkA=0, shrinkB=0))
        ax.text(a[j, 0], 1.09, str(j+1), ha="center", va="center", color=col, weight="bold")
    ax.text(-.06, .88, "U", ha="right", fontsize=7, color=NOTE)
    ax.text(.54, .08, "E", fontsize=7, ha="right", color=NOTE)
    pg.txt(108.5, 43.1, pg.tr("向相机   ·   东–上等比", "To cameras   ·   E–U, 1:1"), 6.9, NOTE, ha="center")
    ax = pg.ax(135, 13, 43, 24)
    e = np.linspace(-64, 64, 241)
    z = m.height(np.column_stack([e, e*0]))
    for s, colour in ((1, INK), (0, NOTE), (-1, NOTE)):
        ax.plot(e, s*z, lw=[.8, 1.25][int(s == 1)], color=colour, ls="--" if s < 0 else "-")
    for c, tag in ((-29, "c"), (34, "d")):
        ax.plot(c, 0, marker="o", color=THREE, ms=3.8)
        ax.text(c, .42, tag, color=THREE, weight="bold", ha="center")
    ax.set(xlim=(-64, 64), ylim=(-2.4, 2.4), xticks=[-64, 0, 64], yticks=[-2, 0, 2])
    pg.txt(128.3, 10.7, "z (m)", 6.8, NOTE)
    pg.txt(156.5, 43.1, pg.tr("东距 (m)   ·   北距 0", "East (m)   ·   N = 0"), 6.9, NOTE, ha="center")
    pg.txt(135, 47.3, pg.tr("已知模板    H 凸起   O 平地   P 凹坑", "Known templates    H mound   O flat   P pit"),
           7.1, ha="center")
    pg.txt(135, 51.6, pg.tr("三幅图使用同一地形与材质", "Terrain and material stay fixed across views"),
           7.1, NOTE, ha="center")


def section(pg, left, c, curve, a):
    """E–U projection of the y=0 slice. All calculations retain north."""
    ax = pg.ax(left+4, 68.5, 43, 41)
    ax.set(xlim=(-.50, 1.13), ylim=(-.07, 1.53), aspect="equal",
           xticks=[-.25, 0, .5, 1], yticks=[0, .5, 1, 1.5])
    ax.spines["bottom"].set_position(("data", 0))
    ax.spines["left"].set_bounds(0, 1.5)
    pg.txt(left+.2, 65.7, "z (m)", 6.75, NOTE)
    _, L, R, A, B, _ = curve[100]
    skew = (a[0, 1]-a[1, 1])/(a[0, 0]-a[1, 0])
    def trace(lo, hi):
        east = np.linspace(lo, hi, 91)
        u = np.stack([east, (east-c)*skew], axis=1)
        X = m.inverse(u, a[2], 1)
        return u, np.stack([X[:, 0]-c, m.height(X)], axis=1)
    for j, (lo, hi, color, shade) in enumerate(((c, R, ONE, PALE1), (L, c, TWO, PALE2))):
        u, top = trace(lo, hi)
        foot = m.transfer(u, a, j, 0)[:, 0]-c
        check(np.allclose(foot[[0, -1]], np.array(([L, A], [B, R])[j])-c,
                          rtol=0, atol=2e-13), "fan endpoints")
        bot = np.stack([foot, np.zeros_like(foot)], axis=1)
        ax.add_patch(Polygon(np.vstack((top, bot[::-1])), fc=shade, ec=color, lw=.7, alpha=.68))
        ax.annotate("", xy=bot[45], xytext=top[45],
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=1.2, color=color))
        ax.text(top[45, 0], top[45, 1]+.065, ["1", "2"][j], ha="center", weight="bold", color=color)
    u, top = trace(L, R)
    for x in (L, c, R):
        _, pt = trace(x, x)
        ax.plot([x-c, pt[0, 0]], [0, pt[0, 1]], ls=(0, (3, 2)), color=THREE, lw=.85)
    ax.plot(*top.T, color=INK, lw=1.35)
    ax.text(top[0, 0]-.04, top[0, 1], "H", ha="right", va="center", weight="bold")
    ax.text(1.07, .04, "O", weight="bold")
    ax.plot([L-c, R-c], [0, 0], color=INK, lw=1.2, zorder=4)
    ax.plot((A+B)/2-c, 0, "o", ms=5, mec=THREE, mew=1.25, mfc="white", zorder=6)
    pg.txt(left+25.5, 114.1, pg.tr("东坐标减 c (m)   ·   虚线为视向 3", "East minus c (m)   ·   dashed view 3"),
           6.9, NOTE, ha="center")


def plan(pg, left, c, curve, skew):
    ax = pg.ax(left+52, 69, 30, 29)
    y, L, R = curve[:, :3].T
    for side, face, edge, tag in ((L-c, PALE2, TWO, "2"), (R-c, PALE1, ONE, "1")):
        line = np.stack([side, y+side*skew], axis=1)
        split = np.stack([0*y, y], axis=1)
        ax.add_patch(Polygon(np.vstack((line, split[::-1])), ec=edge, fc=face, lw=.8))
        ax.text(side[100]/2, .14, tag, weight="bold", ha="center", color=edge, fontsize=8)
    ax.plot([L[100]-c, R[100]-c], skew*np.array([L[100]-c, R[100]-c]), ls="--", color=INK, lw=.85)
    ax.plot(0, 0, "o", color=INK, ms=3.4, mec="white", mew=.5)
    ax.set(aspect="equal", xlim=(-.37, .79), ylim=(-.57, .57), xticks=[0, .5], yticks=[-.5, 0, .5])
    pg.txt(left+66, 66, pg.tr("新图原带   ·   北向上 (m)", "View 3 strip   ·   N up (m)"), 7.05, INK, True, "center")
    pg.txt(left+67, 103.7, pg.tr("东坐标减 c (m)", "East minus c (m)"), 6.8, NOTE, ha="center")
    pg.txt(left+66, 109.2, pg.tr("左片经 2 向东", "Left via 2 moves east"), 7.15, TWO, True, "center")
    pg.txt(left+66, 114.1, pg.tr("右片经 1 向西", "Right via 1 moves west"), 7.15, ONE, True, "center")


def zoom(pg, left, c, curve, bounds):
    ref = .413 if c < 0 else .3613
    y = curve[:, 0]
    end1, end2 = (curve[:, 3:5]-c-ref).T*1e6
    check(np.max(abs(np.r_[end1, end2])) < 60, "zoom")
    ax = pg.ax(left+6, 120, 49, 17.5)
    ax.set(xlim=(-60, 60), ylim=(-.5, .5), xticks=[-50, -25, 0, 25, 50],
           yticks=[-.5, 0, .5])
    ax.fill_betweenx(y, -60, end1, color=PALE1)
    ax.fill_betweenx(y, end2, 60, color=PALE2)
    if c < 0:
        ax.fill_betweenx(y, end2, end1, color=THREE)
    ax.plot(end1, y, color=ONE, lw=1)
    ax.plot(end2, y, color=TWO, lw=1)
    ax.axhline(0, ls=(0, (3, 2)), color=INK, lw=.6)
    ax.text(-53, .21, "1", color=ONE, weight="bold", ha="center")
    ax.text(54, .21, "2", color=TWO, weight="bold", ha="center")
    pg.txt(left+30, 144, f"E − ({c+ref:.4f} m)   (μm)".replace("-", "−"), 7, NOTE, ha="center")
    name = pg.tr("交叠", "Overlap") if c < 0 else pg.tr("留缝", "Gap")
    pg.txt(left+71, 121.6, pg.tr("○  回投边界放大", "○  Return edges"), 7.3, THREE, True, "center")
    pg.txt(left+71, 127, name+"   ·   y = 0", 7.1, THREE, True, "center")
    pg.txt(left+71, 132.4, f"{abs(curve[100, -1]):.3f} μm", 8.8, THREE, True, "center")
    minimum = 17.88 if c < 0 else 3.80
    check(min(abs(float(n)) for n in bounds)*1e6 > minimum, "strip lower bound")
    pg.txt(left+71, 137.8, pg.tr("全带最小值", "Minimum")+f" > {minimum:.2f} μm", 6.9, INK, True, "center")
    pg.txt(left+71, 143.3, pg.tr("纵轴 y (m)", "Vertical y (m)"), 6.9, NOTE, ha="center")


def verdict(pg):
    pg.line(3, 148, 180, 148)
    pg.label(3, 153, "e", "18 个定制正面积积分可区分三种模板", "18 custom area integrals distinguish three templates")
    pg.txt(180, 153, pg.tr("三对候选 × 两条带 × 三幅图   ·   每项对数误差 ≤ 0.01",
                           "3 pairs × 2 strips × 3 views   ·   log error ≤ 0.01 per reading"),
           7.35, NOTE, ha="right")
    pg.txt(3, 159.5, pg.tr("参考 / 另一方    H/O   ·   H/P   ·   P/O", "Reference / alternative    H/O   ·   H/P   ·   P/O"), 7.35, bold=True)
    pg.txt(3, 165.4, "Z = ln M₃ − ln(M₁ + M₂)", 7.65)
    pg.txt(3, 171.1, pg.tr("C = Z 覆盖 − Z 留缝   ·   消去第三图增益",
                         "C = Z (cover) − Z (gap)   ·   gain cancels"), 7.1)
    pg.txt(3, 176.7, pg.tr("两胜者入选，无法决出时拒判", "Two wins identify a template. Abstain if unresolved."), 7, NOTE)
    ax = pg.ax(79, 157, 100, 20)
    ax.set(xlim=(-.067, -.021), ylim=(0, 1))
    ax.set_axis_off()
    ax.plot([-.065, -.023], [.55, .55], color=HAIR, lw=.7)
    for val, end, col, text, solid in ((-.048, -.065, NOTE, pg.tr("另一候选", "Alternative"), False),
                                        (-.04, -.023, INK, pg.tr("参考候选", "Reference"), True)):
        ax.annotate("", xy=(end, .55), xytext=(val, .55),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=9, color=col, lw=2, shrinkA=0))
        ax.plot(val, .55, marker="o", ms=4.6, mec=col, mfc=col if solid else "white", mew=1.1)
        ax.text((val+end)/2, .78, text, weight="bold", color=col, ha="center")
        ax.text((val+end)/2, .23, "C ≥ −0.040" if solid else "C < −0.048",
                ha="center", va="center", weight="bold")
    ax.plot([-.044]*2, [.4, .95], color=THREE, ls="--", lw=.95)
    ax.text(-.044, .23, "−0.044", color=THREE, ha="center", va="center", weight="bold")
    pg.txt(91.5, 182.6, pg.tr("理想平行投影   ·   人工地形   ·   定制积分需要微米级边界，不能当作现成的相机像素",
                            "Synthetic parallel views   ·   custom integrals with micrometre boundaries cannot be assumed available from pixels"),
           7.35, INK, True, "center")


def figure(zh, data):
    pg = Page(zh)
    info, target, curves = data
    targets(pg, target)
    directions(pg, info)
    pg.line(3, 56, 180, 56)
    pg.line(91.5, 58, 91.5, 145.7)
    for x, c, tag, cn, en in ((3, -29, "c", "覆盖", "Coverage"), (94, 34, "d", "错开", "Separation")):
        pg.label(x, 60.8, tag, f"H → O    c = {c} m    {cn}".replace("-", "−"),
                 f"H → O    c = {c} m    {en}".replace("-", "−"))
        pg.txt(x+85, 60.8, pg.tr("东–上投影   ·   y = 0", "E–U projection   ·   y = 0"),
               7, NOTE, ha="right")
        section(pg, x, c, curves[c], np.array(info["a"]))
        plan(pg, x, c, curves[c], info["skew"])
        bounds, = [b["case"]["gap"] for b in info["bands"] if b["case"]["center"] == c]
        zoom(pg, x, c, curves[c], bounds)
    verdict(pg)
    return pg.fig


def labels(fig):
    fig.canvas.draw()
    items = [(t.get_text(), t.get_window_extent()) for t in fig.findobj(plt.Text)
             if t.get_visible() and t.get_text()]
    collisions = [(a, c) for (a, b), (c, d) in combinations(items, 2) if b.overlaps(d)]
    outside = [a for a, b in items if not all(fig.bbox.contains(*p) for p in b.get_points())]
    print(len(items), "text objects", collisions, outside)
    check(not collisions and not outside, "layout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    LOCAL.mkdir(exist_ok=True, parents=True)
    data = m.data()
    check(m.table(data[0]) == m.lf(HERE/"source.json"), "numeric source")
    for lang in ("zh", "en"):
        fig = figure(lang == "zh", data)
        for ext in ("svg", "png" if lang == "zh" else "pdf"):
            dest = (LOCAL if ext == "pdf" else HERE)/f"third_view-{lang}.{ext}"
            buff = BytesIO()
            meta = {"Date": None} if ext == "svg" else {"CreationDate": None} if ext == "pdf" else {}
            fig.savefig(buff, format=ext, dpi=300, metadata=meta)
            raw = buff.getvalue()
            if ext == "svg":
                check(raw.count(b"<image ") == 2 and b"<text " in raw, "editable layers")
                raw = b"\n".join(b.rstrip() for b in raw.splitlines())+b"\n"
            if not args.check:
                dest.write_bytes(raw)
            elif dest.exists() or ext != "pdf":
                check(raw == (m.lf(dest) if ext == "svg" else dest.read_bytes()), dest.name)
            else:
                print("Optional PDF missing")
                continue
            print(dest.name, len(raw), sha256(raw).hexdigest())
        labels(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
