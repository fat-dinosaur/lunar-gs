"""R183. Pair of auditable phase fits from E036. Geometry and public summaries only."""
import argparse
import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
sys.dont_write_bytecode = True
for name in ("OMP", "BLIS", "NUMEXPR", "MKL", "OPENBLAS"):
    os.environ[name+"_NUM_THREADS"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(BUILD / "mpl")
sys.path.insert(0, str(HERE))

import psutil

proc = psutil.Process()
if hasattr(proc, "cpu_affinity"):
    proc.cpu_affinity(proc.cpu_affinity()[:1])

import numpy as np
import read36 as src
from matplotlib.tri import Triangulation

XY = src.XY
TRI = Triangulation(*XY.T).triangles
CENTRE = np.where(XY[:, 0] == 0)[0]
W, H = 183, 182
INK, MUTED, RULE = "#192633", "#425668", "#c3cfd3"
TEAL, RUST = "#005970", "#a44415"
PALETTE = ["#204975", "#619fc1", "#e9f0e8", "#edac60", "#9c3e21"]


def values(candidate):
    return np.asarray(candidate["z8"])/8.


def project(points, relative, width, elevation=30, ve=4):
    """Orthographic view from azimuth 148 degrees. Horizontal scale is half-width."""
    x, y = points.T
    az, el = np.deg2rad([32, elevation])
    u = x*np.cos(az)+y*np.sin(az)
    v = (-x*np.sin(az)+y*np.cos(az))*np.sin(el) + (2*relative/width)*ve*np.cos(el)
    return np.column_stack((u, v))


def front(points):
    d = points[TRI[:, 1:]]-points[TRI[:, :1]]
    src.require((np.linalg.det(d) > 0).all(), "back-facing triangle")


def label_num(v, digits=3, signed=False):
    return (f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}").replace("-", "−")


def figure(data, zh):
    from matplotlib import pyplot as plt, colors, rcParams
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe

    rcParams.update({"font.family": ["Arial", "Microsoft YaHei"] if zh else ["Arial"],
                     "font.size": 7.2, "text.color": INK, "axes.labelcolor": INK,
                     "axes.linewidth": .55, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 6.9,
                     "ytick.labelsize": 6.9, "xtick.major.width": .55, "ytick.major.width": .55,
                     "xtick.major.pad": 1.8, "ytick.major.pad": 1.8,
                     "xtick.major.size": 2, "ytick.major.size": 2,
                     "svg.fonttype": "none", "svg.hashsalt": "R183-local-shape",
                     "pdf.fonttype": 42, "path.simplify": False})
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=150)
    palette = colors.LinearSegmentedColormap.from_list("height", PALETTE)
    norm = colors.Normalize(-7, 7)
    cases = {r["width"]: r for r in data if r["k"] == 4 and r["model"] == "G"}

    def tr(cn, en):
        return cn if zh else en

    def text(x, y, msg, size=7.2, color=INK, bold=False, ha="left"):
        fig.text(x/W, 1-y/H, msg, fontsize=size, color=color, ha=ha, va="center",
                 weight="bold" if bold else "normal")

    def line(x, y, x1, y1, color=RULE, width=.55):
        fig.add_artist(Line2D([x/W, x1/W], [1-y/H, 1-y1/H], transform=fig.transFigure,
                              color=color, lw=width, solid_capstyle="butt"))

    def axes(x, y, width, height):
        return fig.add_axes([x/W, 1-(y+height)/H, width/W, height/H])

    def surface(x, y, w, c, phase):
        ax = axes(x, y, 57, 37)
        rel = values(c)-c["mean"]
        src.require(np.all(abs(rel) <= 7), "colour clipping")
        uv = project(XY, rel, w)
        front(uv)
        # Neutral reference frame. All edges are below the four corners.
        ring = np.array([0, 6, 48, 42, 0])
        base_height = -.08*w
        src.require(rel.min() > base_height and uv[:, 1].max() < .87, "surface bounds")
        base = project(XY[ring], base_height, w)
        ax.fill(*base.T, fc="#eef2f4", ec="#9aaab2", lw=.5)
        for i, j in enumerate(ring[:-1]):
            ax.plot(*np.array([base[i], uv[j]]).T, color="#99abb5", lw=.55)
        ax.add_collection(PolyCollection(uv[TRI], facecolors=palette(norm(rel[TRI].mean(axis=1))),
                                         edgecolors="#708590", linewidth=.28, zorder=3))
        ax.plot(*uv.T, "o", mfc="white", mec="#42596b", ms=1.55, mew=.28, zorder=4)
        ax.plot(*uv[CENTRE].T, color=[TEAL, RUST][phase], marker=["o", "s"][phase],
                mew=.45, mec="white", ms=3.2, lw=1.1, zorder=5,
                path_effects=[pe.Stroke(linewidth=1.75, foreground="white"), pe.Normal()])
        for start, stop, name in ((0, 1, "E"), (1, 2, "N")):
            a, b = base[start], base[stop]
            centre = (a+b)/2
            move = np.array([-.03 if start == 0 else .04, -.095])
            ax.annotate("", xy=centre+move+.18*(b-a), xytext=centre+move-.22*(b-a),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=.75,
                                        shrinkA=0, shrinkB=0, mutation_scale=6))
            ax.text(*(centre+move+.26*(b-a)), name, fontsize=6.8, color=MUTED, weight="bold",
                    ha="center", va="center")
        ax.set(aspect="equal", xlim=(-1.47, 1.47), ylim=(-1.45, .9))
        ax.set_axis_off()

    def section(y, r):
        w = r["width"]
        ax = axes(132, y+3, 46, 27.5)
        for i, name in enumerate(("first", "second")):
            z = values(r[name])[CENTRE]
            src.require(min(z) > 545 and max(z) < 556, "transect clipping")
            ax.plot(XY[CENTRE, 1]*w/2, z, color=[TEAL, RUST][i], lw=1.05, marker=["o", "s"][i],
                    mec="white", mew=.4, ms=3.5, ls=["-", (0, (3, 1.7))][i])
        ax.set(xlim=(-.54*w, .54*w), ylim=(545, 556), xticks=[-w/2, 0, w/2],
               yticks=[546, 549, 552, 555])
        ax.axvline(0, color=RULE, lw=.55, zorder=0)
        ax.grid(axis="y", color="#dce4e6", lw=.45)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel(tr("北向 (m)", "North (m)"), labelpad=1.2)
        ax.set_ylabel("z (m)", labelpad=1.3)

    text(3, 4.3, tr("G 族候选面   ·   k = +4", "G candidates   ·   k = +4"), 8.4, bold=True)
    text(57, 4.3, tr("相对各自 85 点均值 (m)", "Relative to each mean (m)"), 7.1, MUTED)
    colorbar = axes(92, 2.0, 46, 2.6)
    # Overlap neighbouring fills so SVG viewers cannot show hairline seams.
    ramp = np.linspace(-7, 7, 181)
    for a, b in zip(ramp[:-1], ramp[1:]):
        colorbar.axvspan(a, 2*b-a, fc=palette(norm((a+b)/2)), ec="none")
    colorbar.set_xlim(-7, 7)
    colorbar.set(yticks=[], xticks=[-7, -3.5, 0, 3.5, 7], xticklabels=["−7", "−3.5", "0", "3.5", "7"])
    colorbar.tick_params(length=1, pad=1.5, labelsize=6.65)
    text(179.5, 4.3, tr("曲面正交投影   竖向 ×4", "Surfaces   ·   Ortho, 4× vertical"), 7, MUTED, ha="right")
    for idx, w in enumerate((64, 128)):
        r = cases[w]
        y = 14.4+idx*54.3
        text(3, y, "ab"[idx], 9.6, bold=True)
        mode = tr("诊断", "Diagnostic") if w == 64 else tr("主尺度", "Primary")
        text(8, y, f"{w} m   {mode}    τ = {label_num(r['tau'], 0)} m", 8, bold=True)
        passed = tr("通过内部见证", "Internal pass") if r["witness"] else tr("未通过", "No pass")
        text(179.5, y, passed, 7.8, TEAL if r["witness"] else RUST, True, "right")
        text(63, y, tr("最大绝对差", "Max |Δz|")+"  "+label_num(r["max_abs"], 1)+" m", 7.35, bold=True)
        text(99, y, tr("去均值 RMS", "Centred RMS")+"  "+label_num(r["centered_rms"])+" m", 7.35, bold=True)
        for phase, (left, key) in enumerate([(2, "first"), (61, "second")]):
            c = r[key]
            tag = ["7×7", "6×6"][phase]
            text(left+28.5, y+6, tag+tr(" 拟合", " fit")+"   ·   "+tr("复核", "check")+
                 f"  {c['check']:.4f}", 7.6, (TEAL, RUST)[phase], True, "center")
            surface(left, y+8.2, w, c, phase)
            text(left+28.5, y+47.9, tr("均值", "Mean")+f"  {c['mean']:.3f} m    "+
                 tr("中心", "Centre")+f"  {c['center']:.1f} m", 7.1, ha="center")
        text(153, y+6, tr("过中心剖面   E = 0", "Centre profile   E = 0"), 7.5, bold=True, ha="center")
        section(y+7.7, r)
        line(3, y+51.5, 180, y+51.5)

    text(3, 124, "c", 9.6, bold=True)
    text(8, 124, tr("两套网格各自选出的完整参数", "Full parameters selected on each grid"), 8.1, bold=True)
    text(179.5, 124, tr("中心 z = h + d，坡度列为倾斜项", "Centre z = h + d. Slopes refer to the linear terms."),
         7.1, MUTED, ha="right")
    columns = [10, 27, 44, 59, 71, 83, 102, 122, 146, 169]
    headings = tr(["窗宽", "拟合", "h (m)", "a (m)", "b (m)", "d (m)", "东向坡度 (%)", "北向坡度 (%)", "拟合相关", "复核相关"],
                  ["Width", "Fit grid", "h (m)", "a (m)", "b (m)", "d (m)", "E slope (%)", "N slope (%)", "Fit r", "Check r"])
    for x, s in zip(columns, headings):
        text(x, 130.3, s, 7.05, MUTED, True, "center")
    line(3, 133, 180, 133)
    for i, w in enumerate((64, 128)):
        r = cases[w]
        for j, key in enumerate(("first", "second")):
            c = r[key]
            y = 136.5+6*j+13*i
            fields = [f"{w} m", ("7×7", "6×6")[j], label_num(c["h"], 1),
                      *[label_num(c[name], 0) for name in ("a", "b", "d")],
                      *[label_num(c[name]) for name in ("slopeE", "slopeN")],
                      f"{c['fit']:.5f}", f"{c['check']:.5f}"]
            for t, (x, s) in enumerate(zip(columns, fields, strict=True)):
                text(x, y, s, 7.3, (TEAL, RUST)[j] if t == 1 else INK, t in (1, 9), "center")
        line(3, y+3.4, 180, y+3.4)
    text(3, 163.5, tr("剖面均取 7×7 中列，6×6 拟合不含中心。z 为相对 1,737,400 m 参考球的径向偏移，按 0.125 m 量化。两行横轴尺度不同。",
                       "Profiles use the 7×7 centre column. The 6×6 fit excludes the centre. Radial offsets z from a 1,737,400 m sphere use 0.125 m steps."), 7.0)
    text(3, 170, tr("内部见证要求两向拟合与复核相关均 ≥ 0.96，85 点最大绝对差 ≤ 4 m。横向偏移 τ 随窗宽而异。连线与三角面仅辅助显示。",
                    "A pass requires four correlations ≥ 0.96 and max |Δz| ≤ 4 m over 85 anchors. Transverse offset τ and profile scale vary by width."), 7.0)
    text(3, 176.5, tr("LROC NAC 双轨 A 期开发数据   ·   候选曲面未独立验高   ·   G 使用显式高斯基，无泼溅渲染",
                       "LROC NAC pair A   ·   Candidate heights lack independent validation   ·   Explicit Gaussian basis, no splat rendering"),
         7.1, MUTED, True)
    return fig


def export(fig, fmt):
    out = BytesIO()
    meta = {"Date": None} if fmt == "svg" else {"CreationDate": None} if fmt == "pdf" else {}
    fig.savefig(out, format=fmt, dpi=320, metadata=meta)
    raw = out.getvalue()
    if fmt == "svg":
        src.require(b"<image " not in raw and b"<text " in raw, "expected vector figure")
        raw = b"\n".join(line.rstrip() for line in raw.splitlines())+b"\n"
    return raw


def flat(rows):
    stream = StringIO(newline="")
    writer = None
    for r in rows:
        for n, key in enumerate(("first", "second")):
            c = r[key]
            record = {k: v for k, v in r.items() if k not in ("first", "second")}
            record["fit_grid"] = 7-n
            record.update({k: v for k, v in c.items() if k != "z8"})
            record.update({f"z{i:02d}_m": z/8 for i, z in enumerate(c["z8"])})
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(record), lineterminator="\n")
                writer.writeheader()
            writer.writerow(record)
    return stream.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare public outputs in memory")
    args = parser.parse_args()

    def output(name, raw):
        path = HERE / name
        if args.check:
            src.require((path.read_bytes() if name.endswith(".png") else src.lf(path)) == raw,
                        "redraw differs: "+name)
        else:
            path.write_bytes(raw)
        print(name, len(raw), src.sha256(raw).hexdigest())

    rows, summary = src.read()
    output("fits.csv", flat(rows))
    output("summary.json", (json.dumps(summary, indent=2, allow_nan=False)+"\n").encode())
    for r in rows:
        for key in ("first", "second"):
            c = r[key]
            rel = values(c)-c["mean"]
            uv = project(XY, rel, r["width"], elevation=42, ve=2.5)
            front(uv)
            src.require(abs(rel).max() < 10 and rel.min() > -.145*r["width"]
                        and (105*abs(uv) < [221, 154]).all(),
                        "viewer colour or position clipping")
    payload = json.dumps(dict(xy=XY.tolist(), tri=TRI.tolist(), rows=rows),
                         allow_nan=False, separators=(",", ":"))
    template = src.lf(HERE / "viewer.html.in").decode()
    src.require(template.count("__R183__") == 1 and "<" not in payload, "viewer data")
    output("index.html", template.replace("__R183__", payload).encode())
    from matplotlib import pyplot as plt
    for lang in ("zh", "en"):
        fig = figure(rows, lang == "zh")
        output(f"shape-{lang}.svg", export(fig, "svg"))
        if lang == "zh":
            output("shape-zh.png", export(fig, "png"))
        elif not args.check:
            BUILD.mkdir(exist_ok=True)
            (BUILD / "shape-en.pdf").write_bytes(export(fig, "pdf"))
        plt.close(fig)
    print("30 panels, 960 model pairs, 240 physical fits, 20,400 quantized heights")
    print("peak MiB", round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss)/2**20))


if __name__ == "__main__":
    main()
