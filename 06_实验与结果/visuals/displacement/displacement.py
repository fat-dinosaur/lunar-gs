"""Offline redraw of the E029 displacement figure. Use source29.py for ray replay."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source29 import HERE, FIELDS, read, save, need, np

os.environ["MPLCONFIGDIR"] = str(HERE/"build/mpl")
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, AsinhNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Polygon
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.text import Text
from matplotlib import patheffects as pe

W, H = 183, 198   # page in mm
INK, GREY, RULE = "#182939", "#435665", "#bccbd0"
PURPLE, BLUE, RUST = "#793569", "#135989", "#aa4213"
LEVELS = LinearSegmentedColormap.from_list("relief", ["#e3efed", "#88c5bc", "#397e85", "#1d4359"])
GAIN = LinearSegmentedColormap.from_list("gain", ["#893214", "#da7134", "#f3be89", "#faf9f4",
                                                 "#a5d2e4", "#4793bc", "#144473"], N=513)
NORM = AsinhNorm(linear_width=250., vmin=-2800., vmax=2800.)
VE = 2.4
DASH = (0, (3.8, 2.2))
mpl.rcParams.update({"font.family": "Arial", "font.size": 7.2, "text.color": INK,
                     "svg.fonttype": "none", "svg.hashsalt": "E029-P-shift", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.linewidth": .55, "ytick.color": GREY, "xtick.color": GREY,
                     "xtick.major.size": 2., "ytick.major.size": 2., "xtick.major.pad": 2.,
                     "ytick.major.pad": 2., "xtick.major.width": .55, "ytick.major.width": .55,
                     "lines.solid_capstyle": "round", "path.simplify": False})


def fmt(x, dec=3):
    return f"{x:+.{dec}f}".replace("-", "−")


def ax_at(fig, x, y, w, h):
    return fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H])


def text(fig, x, y, label, size=7.4, color=INK, pos="left", bold=False, angle=0):
    family = ["Arial", "Microsoft YaHei"] if any("\u4e00" <= c <= "\u9fff" for c in label) else "Arial"
    return fig.text(x/W, 1-y/H, label, ha=pos, va="center", fontsize=size, color=color,
                    family=family, weight="bold" if bold else "normal", rotation=angle)


def line(fig, x, x2, y, color=RULE, lw=.6, style="-", marker=None, ms=4):
    fig.add_artist(Line2D([x/W, x2/W], [1-y/H]*2, transform=fig.transFigure, color=color,
                          lw=lw, ls=style, marker=marker, ms=ms, markeredgewidth=.5))


def title(fig, x, y, letter, label):
    text(fig, x, y, letter, 9.8, bold=True)
    text(fig, x+5, y, label, 8.5, bold=True)


def ground(fig, ex, zh):
    """Orthographic height contours nested without folds, with a 2 m projected grid."""
    d0, d1 = ex["truth_m"]["depth"], ex["proposed_depth_m"]
    w = ex["truth_m"]["shape"]["w"]
    az, el = np.deg2rad((22, 36))
    c, s = np.cos(az), np.sin(az)
    # Exaggerated steepest slope is smaller than the line-of-sight slope.
    need(VE*max(d0, d1)/(w*np.sqrt(np.e)) < np.tan(el), "occluded surface")

    def project(x, y, z=0.):
        return np.array([c*x + s*y, np.sin(el)*(-s*x+c*y) + np.cos(el)*VE*z])

    def pit(x, y, center, d):
        return -d*np.exp(-((x-center)**2+y*y)/(2*w*w))

    title(fig, 1.3, 4, "a", "模拟真形与向东错位的提案" if zh else "Simulated pit and eastward shift")
    for k, (center, d) in enumerate(((0., d0), (w, d1))):
        x0 = 1.2+47.7*k
        label = (("真形", "错位")[k] if zh else ("True pit", "Shifted pit")[k])
        text(fig, x0+23.5, 10.5, f"{label}   {d:.3f} m", 7.8, (INK, PURPLE)[k], "center", True)
        ax = ax_at(fig, x0, 13, 47, 29)
        ax.set(xlim=(-17, 21), ylim=(-12.6, 10.847))
        ax.set_aspect("equal")
        ax.set_axis_off()

        def path(a, b):
            x, y = np.linspace(a, b, 69).T
            return project(x, y, pit(x, y, center, d)).T
        corners = [(-12, -12), (16, -12), (16, 12), (-12, 12)]
        border = np.concatenate([path(a, b) for a, b in zip(corners, corners[1:]+corners[:1])])
        patch = Polygon(border, facecolor=LEVELS(0.), edgecolor="none")
        ax.add_patch(patch)
        # A z level is a projected circle. Fill from the shallowest to the deepest.
        for h in np.arange(.02, d, .02):
            r = w*np.sqrt(2*np.log(d/h))
            ellipse = Ellipse(project(center, 0., -h), 2*r, 2*r*np.sin(el),
                              fc=LEVELS(h/2.), ec="none")
            ax.add_patch(ellipse)
            ellipse.set_clip_path(patch)
        grid = [path((i, -12), (i, 12)) for i in range(-10, 16, 2)]
        grid += [path((-12, j), (16, j)) for j in range(-10, 12, 2) if j]
        ax.add_collection(LineCollection(grid, colors="#69918f", linewidths=.43))
        ax.plot(*border.T, color="#4a7476", lw=.63)
        sl = path((-12, 0), (16, 0))
        ax.plot(*sl.T, color=(INK, PURPLE)[k], lw=1.1, ls=("-", DASH)[k],
                path_effects=[pe.Stroke(linewidth=1.9, foreground="white"), pe.Normal()])
        ax.plot(*project(center, 0, -d), marker=("o", "D")[k], mec="white", mew=.7,
                ms=4.2, color=(INK, PURPLE)[k])
        if k == 0:
            for u, v, lab in [(5, 0, "E"), (0, 5, "N")]:
                origin = np.array([-15.5, -11.15])
                end = origin + project(u, v)
                ax.annotate("", xy=end, xytext=origin,
                            arrowprops=dict(arrowstyle="-|>", color=INK, shrinkA=0, shrinkB=0,
                                            lw=.75, mutation_scale=6))
                ax.text(*(end+project(.3*u, .3*v)), lab, va="center", ha="center", fontsize=6.7)
    note = "正交投影   网格 2 m   竖向 ×2.4" if zh else "Orthographic view    2 m grid    Vertical scale ×2.4"
    text(fig, 48.5, 47.8, note, 7.5, GREY, "center")

    title(fig, 99, 4, "b", "过两个坑底的东西剖面" if zh else "East–west section through both minima")
    labels = ("真形", "错位", "零深度") if zh else ("True pit", "Shifted pit", "Flat")
    for xp, name, col, style in zip((104, 129, 159), labels, (INK, PURPLE, GREY), ("-", DASH, ":")):
        line(fig, xp, xp+7, 10.5, col, 1.15, style)
        text(fig, xp+9, 10.5, name, 7.5, col)
    ax = ax_at(fig, 105.5, 14.1, 75., 75/28*2.4*4)
    ax.set(xlim=(-12, 16), ylim=(-2.15, .25), xticks=np.arange(-10, 16, 5), yticks=[-2, -1, 0])
    ax.axhline(0., color=GREY, ls=":", lw=1.05)
    for m in (0, w):
        ax.plot([m, m], [-1.94, -.6], lw=.55, color="#93a2aa", ls=(0, (2, 2)))
    x = np.linspace(-12., 16., 449)
    for m, d, col, style, symbol in [(0, d0, INK, "-", "o"), (w, d1, PURPLE, DASH, "D")]:
        ax.plot(x, pit(x, 0., m, d), color=col, lw=1.35, ls=style)
        ax.plot(m, -d, marker=symbol, color=col, ms=4.4, mec="white", mew=.55)
    ax.annotate("", xy=(0, -.64), xytext=(w, -.64),
                arrowprops=dict(arrowstyle="<->", lw=.85, color=INK, shrinkA=0, shrinkB=0))
    ax.text(w/2, -.34, f"w = {w:.2f} m", ha="center", va="center", fontsize=7.7)
    text(fig, 96.8, 27, "高程 (m)" if zh else "Height (m)", 7.2, GREY, "center", angle=90)
    note = "距真坑中心的东向距离 (m)    竖向 ×4" if zh else "East of true centre (m)    Vertical scale ×4"
    text(fig, 143, 47.8, note, 7.4, GREY, "center")


def disk_edges(radius):
    # Exposed edges of the actual set of included unit squares.
    for y in range(-radius, radius+1):
        for x in range(-radius, radius+1):
            if x*x + y*y > radius*radius:
                continue
            for u, v in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                if (x+u)**2+(y+v)**2 > radius*radius:
                    yield [(48+x+(u-i*v)/2, 48+y+(v+i*u)/2) for i in (-1, 1)]


def maps(fig, ex, pixels, zh):
    title(fig, 1.3, 56, "c", "错位相对零深度的逐像元平方误差改善 (×10⁶)" if zh
          else "Squared error reduction from flat to shifted (×10⁶)")
    c = ex["condition"]
    meta = ("事后选例    第 {} 组    Lambert    名义机位与光照    读出噪声 σ = {}" if zh else
            "Post hoc    Group {}    Lambert    Nominal views and light    Noise σ = {}")
    text(fig, 181, 56, meta.format(c["group"], c["noise"]), 7.25, GREY, "right")
    for i in range(2):
        x0 = (9.9, 61.)[i]
        centre = x0+22.55
        label = "整圆" if zh else "Full disk"
        text(fig, centre, 62.4, f"B{i+1}     {label}   {fmt(ex['by_view_e6'][i]['mse'])}", 7.8,
             INK, "center", True)
        ax = ax_at(fig, x0, 66, 45.1, 45.1)
        ticks = [36, 42, 48, 54, 60]
        ax.set(xlim=(35.25, 60.75), ylim=(60.75, 35.25), xticks=ticks, yticks=ticks, aspect="equal")
        if i:
            ax.tick_params(labelleft=False)
        data = [s for s in pixels if int(s["view"]) == i+1]
        xy = np.array([(int(s["col"]), int(s["row"])) for s in data])
        val = np.array([float(s["gain_e6"]) for s in data])
        need(NORM.vmin < val.min() and val.max() < NORM.vmax, "clipped gain")
        vertices = xy[:, None, :] + np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
        colors = GAIN(NORM(val))
        ax.add_collection(PolyCollection(vertices, facecolors=colors, edgecolors="face",
                                         linewidths=.1, antialiaseds=False, zorder=1))
        # A small dash makes negative changes recoverable in a monochrome reproduction.
        bad = val < 0
        dash = xy[bad, None, :] + np.array([[-.21, 0], [.21, 0]])
        ax.add_collection(LineCollection(dash, colors=np.where(val[bad] < -800, "white", "#582308"),
                                         linewidths=.65, zorder=2))
        for radius, color, lw in [(12, GREY, .5), (6, "white", 1.5), (6, INK, .8)]:
            ax.add_collection(LineCollection(list(disk_edges(radius)), colors=color,
                                             linewidths=lw, capstyle="projecting", zorder=3))
        view = ex["projections"][i]
        for key, marker, col in [("truth_col_row", "o", INK), ("shifted_col_row", "D", PURPLE)]:
            ax.plot(*view[key], marker=marker, mfc="none", mec=col, mew=1.1, ms=5., zorder=5,
                    path_effects=[pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()])
    text(fig, 1.7, 88.5, "行 (px)" if zh else "Row (px)", 7.2, GREY, "center", angle=90)
    text(fig, 57.8, 118.3, "列 (px)" if zh else "Column (px)", 7.2, GREY, "center")
    text(fig, 57.8, 130.3, "反双曲正弦色标" if zh else "Asinh colour scale", 7.2, GREY, "center")
    text(fig, 9.9, 130.3, "变差（短横）" if zh else "Worse (dash)", 7.35, RUST, bold=True)
    text(fig, 106.1, 130.3, "改善" if zh else "Better", 7.35, BLUE, "right", True)
    bar = ax_at(fig, 9.9, 121.3, 96.2, 2.5)
    # Equal display widths in the transformed space. Tick labels stay in original units.
    n = 192
    q = np.linspace(0., 1., n+1)
    bar.add_collection(PolyCollection([[(a, 0), (b, 0), (b, 1), (a, 1)] for a, b in zip(q, q[1:])],
                                      fc=GAIN(q[:-1]+.5/n), ec="face", lw=.35, antialiaseds=False))
    vals = np.array([-2800, -1000, -300, 0, 300, 1000, 2800])
    bar.set(yticks=[], xticks=NORM(vals), xticklabels=[fmt(v, 0) if v else "0" for v in vals])
    bar.spines["left"].set_visible(False)
    bar.spines["bottom"].set_visible(False)
    for x, sy, col, en, cn in [(14, "o", INK, "True minimum", "真坑底投影"),
                               (73, "D", PURPLE, "Shifted minimum", "错位坑底投影")]:
        fig.add_artist(Line2D([x/W], [1-118.3/H], transform=fig.transFigure, marker=sy,
                              ms=5., mfc="none", mec=col, mew=1.1))
        text(fig, x+3, 118.3, cn if zh else en, 7.2, col)


def single(fig, ex, zh):
    title(fig, 111.3, 62.4, "d", "两轨合并的分区贡献 (×10⁶)" if zh else "Pooled regional contributions (×10⁶)")
    headers = ("分区 (px)", "点数", "区内均值", "贡献") if zh else ("Zone (px)", "Count", "Mean", "Weighted")
    cols = (112., 143., 162., 181.)
    for j, h in enumerate(headers):
        text(fig, cols[j], 69.4, h, 7.2, GREY, "right" if j else "left", True)
    line(fig, 111.8, 181., 72)
    zones = ("内圆  r ≤ 6", "外环  6 < r ≤ 12", "整圆  r ≤ 12") if zh else (
            "Core  r ≤ 6", "Ring  6 < r ≤ 12", "Disk  r ≤ 12")
    for i, (zone, n, f, col) in enumerate(zip(zones, (226, 656, 882), FIELDS, (RUST, BLUE, INK))):
        y = (75.8, 82.3, 89.5)[i]
        text(fig, 112, y, zone, 7.4, col)
        text(fig, cols[1], y, str(n), 7.6, col, "right")
        raw = ex["gains_e6"][f]
        weighted = ex["contributions_e6"].get(f, raw)
        if i < 2:
            text(fig, cols[2], y, fmt(raw), 7.7, col, "right")
        else:
            line(fig, 111.8, 181., 85.6)
        text(fig, cols[3], y, fmt(weighted), 8, col, "right", True)
    note = "贡献 = 区内均值 × 点数 / 882" if zh else "Weighted = mean × count / 882"
    text(fig, 112, 95.6, note, 7.3, GREY)
    text(fig, 112, 104, "整圆亮度均方误差 (×10⁶)" if zh else "Full-disk brightness MSE (×10⁶)", 7.9,
         INK, bold=True)
    line(fig, 111.8, 181., 106.9)
    labels = ("零深度", "错位", "原位估计") if zh else ("Flat", "Shifted", "In-place estimate")
    for i, (m, label, color, ls) in enumerate(zip(("zero", "shift", "transport"), labels,
                                                 (GREY, PURPLE, INK), (":", DASH, "-."))):
        y = 110.5 + 5.8*i
        line(fig, 112., 119., y, color, 1.1, ls)
        text(fig, 121., y, label, 7.6, color)
        text(fig, 181, y, f"{ex['scores_e6'][m]['mse']:.3f}", 7.8, color, "right", True)
    text(fig, 112, 128, "计分圆心固定于 (48, 48)" if zh else "Fixed disk centre at (48, 48)", 7.3, GREY)


def groups(fig, report, zh):
    full = report["all_conditions"]
    title(fig, 1.3, 136, "e", "全批各组的均方误差改善 (×10⁶)" if zh else "Mean MSE reduction by group (×10⁶)")
    note = ("每组 16 个条件，含虚拟机位与旋转光照" if zh else
            "16 conditions per group, including virtual views and rotated light")
    text(fig, 181, 136, note, 7.3, GREY, "right")
    x0, length, y0, step = 14, 98, 147, 4.55
    xlim = (-140, 100)
    def scale(z):
        return x0+(z-xlim[0])*length/(xlim[1]-xlim[0])
    text(fig, 6.1, 142, "组" if zh else "Group", 7.15, GREY, "center", True)
    text(fig, scale(-85), 142, "变差" if zh else "Worse", 7.35, RUST, "center", True)
    text(fig, scale(53), 142, "改善" if zh else "Better", 7.35, BLUE, "center", True)
    ax = ax_at(fig, x0, y0-step*.5, length, step*9)
    ax.set(xlim=xlim, ylim=(8.5, -.5), xticks=np.arange(-125, 101, 25), yticks=[])
    ax.spines["left"].set_visible(False)
    for x in ax.get_xticks():
        ax.axvline(x, lw=.8 if not x else .45, color=GREY if not x else "#d9e0e2", zorder=0)
    line(fig, 116, 181, 144.5)
    ax.axhline(7.52, color=RULE, lw=.6)
    for a, b in [(1.6, x0), (x0+length, 181)]:
        line(fig, a, b, y0+7.52*step)
    cols = (135., 157., 180.8)
    labels = ("内圆", "外环", "整圆") if zh else ("Core", "Ring", "Disk")
    styles = (("o", RUST, 4), ("D", BLUE, 3.9), ("s", INK, 4.1))
    for j, (name, (sy, col, ms)) in enumerate(zip(labels, styles)):
        p = cols[j]-14.1
        line(fig, p, p, 142., col, .5, marker=sy, ms=ms)
        text(fig, p+2.8, 142., name, 7.25, col, bold=True)
    for i, group in enumerate([*full["groups"], full["mean"]]):
        weight = i == 8
        y = y0 + step*i
        label = ("均值" if zh else "Mean") if weight else str(i)
        text(fig, 6.1, y, label, 7.2, INK, "center", weight)
        ax.plot([group["inside"], group["outside"]], [i, i], lw=1.1, color="#98a8af", zorder=1)
        for x, f, (sy, col, ms) in zip(cols, FIELDS, styles):
            ax.plot(group[f], i, marker=sy, ms=ms+.55*weight, color=col, mec="white", mew=.45, zorder=2)
            text(fig, x, y, fmt(group[f]), 7.4, col, "right", weight)
    for nominal in (False, True):
        agg = report["nominal"] if nominal else full
        n = agg["positive_groups"]["mse"]
        count = f"{agg['positive_conditions']['mse']}/{agg['n_conditions']}"
        label = (("全批整圆误差下降", "仅双期名义机位与光照")[nominal] if zh else
                 ("Lower disk MSE overall", "Nominal views and light only")[nominal])
        stats = (f"{n}/8 组均值，{count} 个条件" if zh else
                 f"{n}/8 group means, {count} conditions")
        text(fig, 181 if nominal else 1.6, 194.4, label+"    "+stats, 7.35, INK,
             "right" if nominal else "left")


def check_layout(fig):
    fig.canvas.draw()
    boxes = []
    for obj in fig.findobj(Text):
        if not obj.get_visible() or not obj.get_text().strip():
            continue
        box = obj.get_window_extent(fig.canvas.get_renderer())
        label = obj.get_text()
        need(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), "outside "+label)
        for old, rect in boxes:
            need(not box.overlaps(rect), f"text overlap {old} / {label}")
        boxes.append((label, box))
    print("Text boxes checked", len(boxes))


def render(info, pixels, lang):
    zh = lang == "zh"
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=300, facecolor="white")
    ground(fig, info["example"], zh)
    maps(fig, info["example"], pixels, zh)
    single(fig, info["example"], zh)
    groups(fig, info, zh)
    check_layout(fig)
    outputs = {}
    for ext in (("svg", "png") if zh else ("svg", "pdf")):
        buf = BytesIO()
        meta = {"Date": None} if ext == "svg" else {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(buf, format=ext, metadata=meta)
        raw = buf.getvalue()
        if ext == "svg":
            raw = b"\n".join(s.rstrip() for s in raw.splitlines()) + b"\n"
            need(b"<image" not in raw, "rasterized plate")
        outputs[f"displacement-{lang}.{ext}"] = raw
    plt.close(fig)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="redraw without replacing outputs")
    opts = parser.parse_args()
    info, pixels = read()
    files = {name: data for lang in ("en", "zh") for name, data in render(info, pixels, lang).items()}
    for name, raw in files.items():
        if opts.check and name.endswith(".pdf") and not (HERE/name).is_file():
            continue
        save(name, raw, opts.check)
