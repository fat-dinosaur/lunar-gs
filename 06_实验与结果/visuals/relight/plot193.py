"""R193. Matched views, two lighting pairs, and bounded-error discrimination."""
import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2] / "local/relight193"
for name in ("OMP", "BLIS", "NUMEXPR", "MKL", "OPENBLAS"):
    os.environ[name+"_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = str(LOCAL / "mpl")
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import psutil

PROC = psutil.Process()
if hasattr(PROC, "cpu_affinity"):
    PROC.cpu_affinity(PROC.cpu_affinity()[:1])

from matplotlib import colors, pyplot as plt, rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle
import matplotlib.patheffects as pe
import numpy as np

import model193 as model
from model193 import require

W, H = 183, 174
INK, MUTED, RULE = "#172d3b", "#425768", "#b9c8ce"
MIRROR, CHANGE, ORIGINAL = "#225e91", "#a24716", "#674785"
LO, HI = "#255584", "#aa4918"
COLOURS = ["#174a78", "#4594b6", "#abcfd9", "#f6f5ee", "#f5d09a", "#df863d", "#9e3a19"]
CMAP = colors.LinearSegmentedColormap.from_list("q", COLOURS, N=1024)
LIMIT = .08
NORM = colors.Normalize(-LIMIT, LIMIT)
VE = 12
ALPHA, EL = np.radians([22., 29.])  # display azimuth 180 - 22, elevation 29 degrees
C, S, CE, SE = np.cos(ALPHA), np.sin(ALPHA), np.cos(EL), np.sin(EL)
HALF = 64.
XL, YL = 85., 44.


def project(x, z):
    e, n = x[..., 0], x[..., 1]
    return np.stack([C*e+S*n, SE*(-S*e+C*n)+VE*CE*z], axis=-1)


def mesh_line(e, n):
    x = np.stack(np.broadcast_arrays(e, n), axis=-1)
    return project(x, model.surface(x))


def pixels(g):
    """Invert the DISPLAY projection only. The A1 photometry uses physical slopes."""
    require(SE-VE*CE*.038 > 0, "folded display")
    # One monotone depth curve per display column. Interpolate the inverse then
    # refine it analytically. Orthogonal rotation preserves the template radius.
    nx, ny = 1020, 528
    a = (np.arange(nx)+.5)*2*XL/nx-XL
    b = (np.arange(ny)+.5)*2*YL/ny-YL
    d = np.linspace(-160, 110, 1081)
    depth = np.array([np.interp(b, SE*d+VE*CE*2*np.exp(-(d*d+u*u)/2048), d)
                      for u in a]).T
    for _ in range(2):
        vertical = VE*CE*2*np.exp(-(depth**2+a*a)/2048)
        depth -= (SE*depth+vertical-b[:, None])/(SE-vertical*depth/1024)
    x = np.stack([C*a-S*depth, S*a+C*depth], axis=-1)
    image_xy = project(x, model.surface(x))
    require(abs(image_xy[..., 0]-a).max() < 1e-10
            and abs(image_xy[..., 1]-b[:, None]).max() < 1e-10, "display inverse")
    mask = np.max(abs(x), axis=-1) <= HALF
    p = model.slopes(x)
    result = {}
    for key in ("m", "t"):
        q = model.response(p, g, key)
        require(abs(q[mask]).max() < (.037421 if key == "m" else LIMIT), "surface range")
        rgba = CMAP(NORM(q), bytes=True)
        rgba[~mask] = [255, 255, 255, 0]
        result[key] = rgba
    return result


def configure(zh):
    fonts = ["Liberation Sans", "Arial", "Segoe UI"] + (["Microsoft YaHei"] if zh else [])
    rcParams.update({"font.family": fonts,
                     "font.size": 7.3, "text.color": INK, "axes.labelcolor": INK,
                     "axes.linewidth": .55, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "xtick.major.width": .55, "ytick.major.width": .55,
                     "xtick.major.pad": 1.9, "ytick.major.pad": 1.9,
                     "xtick.major.size": 2, "ytick.major.size": 2,
                     "svg.fonttype": "none", "svg.hashsalt": "r193-geometry",
                     "pdf.fonttype": 42, "path.simplify": True, "path.simplify_threshold": .025,
                     "image.composite_image": False, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False})


class Page:
    """Millimetres from top left; all physical data axes use their own units."""
    def __init__(self, zh):
        configure(zh)
        self.zh = zh
        self.fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=150)

    def tr(self, cn, en):
        return cn if self.zh else en

    def txt(self, x, y, s, size=7.3, colour=INK, bold=False, ha="left", **kwargs):
        return self.fig.text(x/W, 1-y/H, s, fontsize=size, va="center", ha=ha, color=colour,
                             weight="bold" if bold else "normal", **kwargs)

    def line(self, x, y, u, v, colour=RULE, width=.55, **kwargs):
        self.fig.add_artist(Line2D([x/W, u/W], [1-y/H, 1-v/H], transform=self.fig.transFigure,
                                   color=colour, lw=width, solid_capstyle="butt", **kwargs))

    def title(self, x, y, panel, zh, en):
        self.txt(x, y, panel, 10, bold=True)
        self.txt(x+5.1, y, self.tr(zh, en), 8.25, bold=True)

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H])


def sky(pg, g, vals):
    """Unit upper hemisphere projected orthogonally onto EN, no exaggeration."""
    pg.title(3, 4, "a", "A1 固定平行视向", "Fixed A1 parallel view")
    ax = pg.axes(3, 9, 47, 44)
    ax.set(xlim=(-1.32, 1.32), ylim=(-1.21, 1.26), aspect="equal")
    ax.set_axis_off()
    ax.add_patch(Circle((0, 0), 1, fc="#f3f6f7", ec="#bbcad0", lw=.6))
    ax.plot([-1, 1], [0, 0], color=RULE, lw=.55)
    ax.plot([0, 0], [0, 1], color=RULE, lw=.55)
    for x, y, label in ((0, 1.12, "N"), (0, -1.12, "S"), (-1.11, 0, "W"), (1.11, 0, "E")):
        ax.text(x, y, label, color=MUTED, fontsize=6.9, ha="center", va="center")
    for k, colour, xy, ha in (("s", ORIGINAL, (.48, 1.03), "left"), ("m", MIRROR, (-.48, 1.03), "right"),
                              ("t", CHANGE, (-1.29, .35), "left"), ("v", INK, (.17, -.19), "left")):
        vec = g[k]
        ax.annotate("", xy=vec[:2], xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.35, mutation_scale=8,
                                    shrinkA=0, shrinkB=0))
        angle = vals["directions"][k]["elevation_deg"]
        ax.text(*xy, f"{k}  {angle:.1f}°", color=colour, fontsize=7.2, weight="bold", ha=ha,
                va="center", bbox=dict(fc="white", ec="none", pad=.6) if k == "t" else None)
    ax.plot(0, 0, "o", color=INK, ms=2.5)
    ax.text(0, -.44, pg.tr("v 指向相机", "v to camera"), fontsize=7.15, ha="center", color=INK)
    ax.text(0, -.66, pg.tr("s、m、t 指向光源", "s, m, t to lights"), fontsize=7.15, ha="center", color=INK)
    pg.txt(26.5, 55, pg.tr("单位向量俯视图 · 标注仰角", "Plan view  ·  angles are elevations"),
           7.0, MUTED, ha="center")


def terrain(pg, g, vals, layers):
    pg.title(54, 4, "b", "同一高斯凸起", "Same Gaussian mound")
    pg.txt(180, 4, pg.tr("纯 LS   ·   z = 2 exp(−r²/2048) m，r 以 m 计",
                        "Pure LS   ·   z = 2 exp(−r²/2048) m, r in metres"),
           7.05, MUTED, ha="right")
    for k, left, title, colour in (("m", 53, pg.tr("s → m   镜像光", "s → m   Mirror"), MIRROR),
                                   ("t", 118, pg.tr("s → t   改灯", "s → t   Relit"), CHANGE)):
        pg.txt(left+31, 10.6, title, 8.0, colour, True, "center")
        ax = pg.axes(left, 12.5, 62, 35)
        ax.set(xlim=(-XL, XL), ylim=(-YL-6, YL+1), aspect="equal")
        ax.set_axis_off()
        grid = np.linspace(-HALF, HALF, 101)
        # Front and right cut faces drop to z=0. The colours encode q only.
        for x in (np.column_stack((grid, grid*0-HALF)), np.column_stack((grid*0+HALF, grid))):
            edge = np.vstack((project(x, model.surface(x)), project(x[[-1, 0]], 0.)))
            ax.add_patch(Polygon(edge, fc="#e1e8eb", ec="#8c9da6", lw=.45, zorder=-1))
        ax.imshow(layers[k], extent=(-XL, XL, -YL, YL), origin="lower",
                  interpolation="none", zorder=0)
        for j in range(-64, 65, 8):
            outer = abs(j) == 64
            for path in (mesh_line(j, grid), mesh_line(grid, j)):
                ax.plot(*path.T, color="#233f4b", lw=.55 if outer else .30,
                        alpha=.74 if outer else .32)
        u = np.column_stack((np.linspace(-63., 63., 401), np.zeros(401)))
        x = model.intersect(u, g["v"])
        ax.plot(*project(x, model.surface(x)).T, ls=(0, (3, 1.8)), lw=.85, color=INK,
                path_effects=[pe.Stroke(linewidth=1.52, foreground="white"), pe.Normal()])
        mark = np.array(vals["pure_LS_point_examples_W_E"]["mound"]["ENU_m"])
        for tag, pos in zip("WE", project(mark[:, :2], mark[:, 2]), strict=True):
            ax.plot(*pos, "o", ms=4.5, color=INK, mec="white", mew=.85)
            ax.annotate(tag, pos, xytext=(0, 7), textcoords="offset points", ha="center", va="center",
                        fontsize=7.3, weight="bold", bbox=dict(fc="white", ec="none", pad=.6))
        # East and north arms are exactly 32 m each, along the base plane.
        a = project(np.array([64., -64.]), 0.)
        for du, shift, label in ((np.array([-32., 0.]), [0, -5], "32 m"),
                                 (np.array([0., 32.]), [6, -3], "N")):
            p0 = a+shift
            delta = project(du, 0.)
            if label == "N":
                ax.annotate("", xy=p0+delta, xytext=p0,
                            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=.75, mutation_scale=6,
                                            shrinkA=0, shrinkB=0))
                pos = p0+delta+[6, 0]
            else:
                ax.plot(*np.stack([p0, p0+delta]).T, color=INK, lw=1.35, solid_capstyle="butt")
                pos = p0+delta+[-14, .8]
            ax.text(*pos, label, ha="center", va="center", fontsize=6.8, color=MUTED)
    cb = pg.axes(61, 50, 46, 2.6)
    ramp = np.linspace(-LIMIT, LIMIT, 181)
    for a, b in zip(ramp[:-1], ramp[1:]):
        cb.axvspan(a, 2*b-a, fc=CMAP(NORM((a+b)/2)), ec="none")
    cb.set(xlim=(-LIMIT, LIMIT), yticks=[], xticks=[-.08, -.04, 0., .04, .08],
           xticklabels=["−0.08", "−0.04", "0", "0.04", "0.08"])
    cb.spines[:].set_visible(True)
    cb.tick_params(length=1, pad=1.2, labelsize=6.7)
    pg.txt(54, 51.3, "q", 7.7, INK, True)
    pg.txt(149, 51.3, pg.tr("仅显示竖向 ×12   ·   虚线为射线剖面", "Display 12× vertical  ·  dashed transect"),
           7.0, MUTED, ha="center")
    pg.txt(149, 56, pg.tr("q = ln(f₂ / f₁) − 平地的 ln(f₂ / f₁)", "q = ln(f₂ / f₁) − flat-ground ln(f₂ / f₁)"),
           7.0, MUTED, ha="center")


def patches(pg, vals):
    pg.title(3, 65, "c", "两个局部足迹", "Two local footprints")
    corners = np.array(vals["pixel_corners_m"])
    for j, label in enumerate(("W", "E")):
        left = 3.4+24.1*j
        ax = pg.axes(left, 73, 21, 21)
        ax.set(xlim=(-.56, .56), ylim=(-.56, .56), aspect="equal")
        ax.set_axis_off()
        ax.add_patch(Circle((0, 0), .5, fc="#eef4f6", ec=MUTED, lw=.75, ls=(0, (3, 1.8))))
        ax.add_patch(Polygon(corners, fc="#c6d8df", ec="#435f71", lw=.7))
        ax.plot(0, 0, "o", color=INK, mec="white", mew=.7, ms=4.5)
        pg.txt(left+10.5, 70.3, label+("  −32 m", "  +32 m")[j], 7.2, INK, True, "center")
    pg.txt(26, 97.2, pg.tr("半径 0.50 m   ·   内框为一像素", "0.50 m radius   ·   one pixel inside"),
           7.1, MUTED, ha="center")
    pg.txt(26, 103.1, pg.tr("每处两灯共用同一积分核", "Match kernels across lights"), 7.35, INK, True, "center")
    pg.txt(26, 108.1, pg.tr("含权重与总质量", "Weights and mass must match"), 7.05, MUTED, ha="center")


def cut(pg, profile, vals):
    pg.title(54, 65, "d", "凸起射线剖面   ·   纯 LS", "Ray transect   ·   Mound, LS")
    ax = pg.axes(63.5, 72.3, 51, 24)
    ax.set(xlim=(-80, 80), ylim=(-.091, .091), xticks=[-64, -32, 0, 32, 64],
           yticks=[-.08, -.04, 0., .04, .08], yticklabels=["−0.08", "−0.04", "0", "0.04", "0.08"])
    ax.axhline(0, color="#98a9b4", lw=.65)
    for val, label in ((-32, "W"), (32, "E")):
        ax.axvline(val, color=RULE, lw=.7)
        ax.text(val, .099, label, weight="bold", color=INK, va="bottom", ha="center", fontsize=6.8)
    pg.txt(55.9, 71, "q", 7.6, INK, True)
    for j, (colour, mark, key) in enumerate(((MIRROR, "o", "m"), (CHANGE, "s", "t"))):
        ax.plot(profile[:, 0], profile[:, 4+j], lw=1.3, color=colour, ls=["--", "-"][j])
        info = vals["pure_LS_point_examples_W_E"]["mound"][key]
        ax.plot([-32, 32], info["q"], ls="none", color=colour, marker=mark, mec="white", mew=.5, ms=4)
        px = 55.2+31*j
        pg.line(px, 108.1, px+4.6, 108.1, colour, 1.3, ls=["--", "-"][j])
        pg.txt(px+5.8, 108.1, f"{key}  C₀ = {info['C0']:.5f}", 7.2, colour, True)
    pg.txt(89, 103.2, pg.tr("参考平面东坐标 (m)", "East on reference plane (m)"),
           7.05, MUTED, ha="center")


def dense(pg, envelope):
    pg.title(121.5, 65, "e", "镜像光密采   ·   纯 LS", "Dense sampling   ·   Mirror LS")
    lo, hi, upper = np.array(envelope, dtype=float).T
    require(np.max(abs(hi[:-1]-lo[1:])) < 3e-15, "slope boxes")
    ax = pg.axes(132, 72.3, 47.5, 24)
    ax.set(xlim=(-4.4, 4.4), ylim=(0, .0112), xticks=[-4, -2, 0, 2, 4],
           yticks=[0, .005, .010], yticklabels=["0", "0.005", "0.010"])
    ax.stairs(upper/4, np.r_[lo, hi[-1]]*100, fill=True, facecolor="#d9e9f3", edgecolor=MIRROR, lw=.8)
    ax.axhline(.01, color=INK, ls=(0, (4, 2)), lw=.85)
    ax.text(0, .00565, "|q| / 4 < 0.009356", fontsize=7.45, weight="bold", color=MIRROR, ha="center")
    ax.text(0, .00235, pg.tr("所需逐项误差上界", "Error bound per reading"),
            color=INK, ha="center", fontsize=7.05)
    pg.txt(155.75, 69.7, pg.tr("虚线为容许误差 0.01", "Dashed limit at 0.01"), 7, MUTED, ha="center")
    pg.txt(155.75, 103.2, pg.tr("北向坡度 (%)", "North slope (%)"), 7.05, MUTED, ha="center")
    pg.txt(150.75, 108.1, pg.tr("存在同一材质使凸起与平地读数兼容", "A shared albedo can hide the mound"),
           7.2, MIRROR, True, "center")


def discrimination(pg, vals):
    pg.title(3, 118, "f", "改灯后两处复照可区分三种模板", "Relighting at two sites separates all three templates")
    pg.txt(180, 118, pg.tr("每个对数读数误差 ≤ 0.01   ·   四项合计 ≤ 0.04",
                           "Log error ≤ 0.01 per reading   ·   ≤ 0.04 in contrast"),
           7.2, MUTED, ha="right")
    pg.txt(3, 124, pg.tr("C = (Y₂ − Y₁)西 − (Y₂ − Y₁)东   ·   Y 为对数亮度，C₀ 为无误差对比",
                         "C = (Y₂ − Y₁) at W − (Y₂ − Y₁) at E   ·   Y = ln I, C₀ excludes errors"),
           7.4, INK)
    pg.txt(180, 124, pg.tr("每灯全景固定 LS 与 Lambert 的混合权重",
                           "LS and Lambert weights fixed across each image"), 7.2, INK, ha="right")
    ax = pg.axes(24.5, 129, 155, 32)
    ax.set(xlim=(-.264, .264), ylim=(-1.65, 2.0), yticks=[],
           xticks=[-.25, -.2, -.15, -.1, -.054, 0, .054, .1, .15, .2, .25],
           xticklabels=["−0.25", "−0.20", "−0.15", "−0.10", "−0.054", "0", "0.054", "0.10", "0.15", "0.20", "0.25"])
    ax.spines["left"].set_visible(False)
    for x in vals["classification_limits"]:
        ax.plot([x, x], [-1.65, 1.32], lw=.95, color=INK, ls=(0, (2.5, 2)))
    for tick in ax.get_xticklabels():
        if tick.get_text().endswith("054"):
            tick.set_color(INK)
            tick.set_weight("bold")
    for y in (.55, -.70):
        ax.axhline(y, color="#d6e0e4", lw=.55, zorder=0)
    for sign, col, shade, text in ((-1, LO, "#cee2ef", pg.tr("凹坑", "Pit")),
                                    (0, MUTED, "#e0e6e9", pg.tr("平地", "Flat")),
                                    (1, HI, "#fae0c3", pg.tr("凸起", "Mound"))):
        centre = sign*.159
        l, h = sorted(sign*float(z) for z in vals["new_mixture_mound_C0"])
        a, b = vals[("new_mixture_pit_C_outward", "flat_C", "new_mixture_mound_C_outward")[sign+1]]
        # Top row is a conservative outer interval. The flat is a single point.
        if sign:
            ax.plot([l, h], [.55, .55], color=col, lw=3.8, solid_capstyle="butt")
        else:
            ax.plot(0, .55, marker="o", color=col, ms=4.2)
        ax.add_patch(Rectangle((a, -.96), b-a, .52, facecolor=shade, ec=col, lw=.8))
        # Small schematic profiles above the data rows show the three known templates.
        radius = np.linspace(-96., 96., 101)
        z = model.surface(np.column_stack((radius, 0*radius)), sign)
        sx = centre-.038+radius*.016/96
        baseline = 1.57-sign*.115
        ax.plot(sx, np.full_like(sx, baseline), color=RULE, lw=.65)
        ax.plot(sx, baseline+.135*z, color=col, lw=1.2)
        ax.text(centre+.016, 1.57, text+("   −2 m", "   0 m", "   +2 m")[sign+1],
                color=col, fontsize=8.05, ha="center", va="center", weight="bold")
        if sign:
            op = "< −" if sign < 0 else "> "
            ax.text(centre, 1.02, "C₀ "+op+"0.108853", fontsize=7.15,
                    color=col, ha="center", va="center")
            label = "C "+op+"0.068853"
        else:
            ax.text(0, 1.02, "C₀ = 0", ha="center", va="center", color=col, fontsize=7.15)
            label = "|C| ≤ 0.04"
        ax.text(centre, -.70, label, color=INK, fontsize=7.4, ha="center", va="center", weight="bold")
    for y, label in ((.55, pg.tr("无误差", "No error")), (-.70, pg.tr("含误差", "With error"))):
        ax.text(-.274, y, label, fontsize=7.15, va="center", ha="right", color=INK)
    pg.txt(3, 169.8, pg.tr("人工模型   ·   虚线为分类阈值 ±0.054", "Synthetic model   ·   dashed cutoffs ±0.054"),
           7.3, INK, True)
    pg.txt(180, 169.8, pg.tr("凹坑和凸起为保守外包，平地为可达区间",
                            "Outer bounds for pit and mound   ·   attainable interval for flat"),
           7.05, MUTED, ha="right")


def figure(zh, args, layers):
    g, vals, profile, envelope = args
    pg = Page(zh)
    sky(pg, g, vals)
    terrain(pg, g, vals, layers)
    pg.line(3, 60.3, 180, 60.3)
    patches(pg, vals)
    cut(pg, profile, vals)
    dense(pg, envelope)
    pg.line(3, 113.2, 180, 113.2)
    discrimination(pg, vals)
    return pg.fig


def check_labels(fig):
    from itertools import combinations

    fig.canvas.draw()
    texts = [o for o in fig.findobj(plt.Text) if o.get_visible() and o.get_text()]
    boxes = [o.get_window_extent() for o in texts]
    require(all(fig.bbox.contains(x, y) for b in boxes for x, y in b.get_points()),
            "text outside page")
    require(not any(a.overlaps(b) for a, b in combinations(boxes, 2)), "text overlap")
    require(min(o.get_fontsize() for o in texts) >= 6.7, "print size")


def export(fig, kind):
    raw = BytesIO()
    meta = {"Date": None} if kind == "svg" else {"CreationDate": None} if kind == "pdf" else {}
    fig.savefig(raw, format=kind, dpi=300, metadata=meta)
    blob = raw.getvalue()
    if kind == "svg":
        require(blob.count(b"<image ") == 2 and blob.count(b"<text ") >= 60, "SVG layers")
        blob = b"\n".join(b.rstrip() for b in blob.splitlines())+b"\n"
    return blob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare all archived graphics and data")
    options = parser.parse_args()
    LOCAL.mkdir(exist_ok=True, parents=True)

    def emit(filename, raw, folder=HERE):
        dest = folder / filename
        if options.check:
            if folder == LOCAL and not dest.exists():
                print("optional PDF absent")
                return
            old = dest.read_bytes() if dest.suffix in (".png", ".pdf") else model.lf(dest)
            require(raw == old, "differs: "+filename)
        else:
            dest.write_bytes(raw)
        print(filename, len(raw), sha256(raw).hexdigest())

    args = model.data()
    for filename, raw in model.tables(*args[1:]).items():
        emit(filename, raw)
    layers = pixels(args[0])
    for lang in ("zh", "en"):
        fig = figure(lang == "zh", args, layers)
        check_labels(fig)
        emit(f"relight-{lang}.svg", export(fig, "svg"))
        if lang == "zh":
            emit("relight-zh.png", export(fig, "png"))
        else:
            emit("relight-en.pdf", export(fig, "pdf"), LOCAL)
        plt.close(fig)
    rss = PROC.memory_info()
    print("peak MiB", round(getattr(rss, "peak_wset", rss.rss)/2**20))


if __name__ == "__main__":
    main()
