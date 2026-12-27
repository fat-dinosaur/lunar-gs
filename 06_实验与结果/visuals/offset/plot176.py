"""R176. Two scales, same axes. Draw from E034 summaries without loading imagery."""
import argparse
import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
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
import read34 as src

W, H = 183, 190
DARK, GREY, LINE = "#182533", "#455566", "#c3cfd5"
BLUE, RUST = "#005c82", "#a54512"
HEAT = ("#1f294a", "#24597b", "#258a91", "#78c1aa", "#f7e991")


def fmt(value, digits=3, sign=False):
    return (f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}").replace("-", "−")


def chart(w, rows, report, joint, zh):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.collections import PolyCollection

    mpl.rcParams.update({"font.family": ["Arial", "Microsoft YaHei"] if zh else ["Arial"],
                         "font.size": 7.2, "text.color": DARK, "axes.labelcolor": DARK,
                         "axes.linewidth": .55, "axes.edgecolor": GREY,
                         "xtick.color": GREY, "ytick.color": GREY, "xtick.labelsize": 6.9,
                         "ytick.labelsize": 6.9, "xtick.major.width": .55, "ytick.major.width": .55,
                         "xtick.major.pad": 1.8, "ytick.major.pad": 1.8,
                         "xtick.major.size": 2, "ytick.major.size": 2,
                         "svg.fonttype": "none", "svg.hashsalt": "R176"+str(w),
                         "pdf.fonttype": 42, "path.simplify": False})
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=150)
    data = {r["k"]: r for r in rows if r["mapping"] == "I"}
    stats = report["mappings"]["I"]

    def tr(cn, en):
        return cn if zh else en

    def label(x, y, text, size=7.2, color=DARK, bold=False, ha="left"):
        fig.text(x/W, 1-y/H, text, fontsize=size, color=color, ha=ha, va="center",
                 weight="bold" if bold else "normal")

    def header(x, y, letter, text):
        label(x, y, letter, 9.7, bold=True)
        label(x+5.5, y, text, 8.2, bold=True)

    def rule(x, y, x1, y1, color=LINE, width=.55, style="-"):
        fig.add_artist(Line2D([x/W, x1/W], [1-y/H, 1-y1/H], transform=fig.transFigure,
                              color=color, lw=width, ls=style, solid_capstyle="butt"))

    def symbol(x, y, marker, color, fill, ms=4, edge=.8):
        fig.add_artist(Line2D([x/W], [1-y/H], transform=fig.transFigure, marker=marker,
                              ls="none", mec=color, mfc=fill, mew=edge, ms=ms))

    def axes(x, y, width, height):
        return fig.add_axes([x/W, 1-(y+height)/H, width/W, height/H])

    def mesh(ax, x, y, values):
        # Vector viewers can expose white seams between adjoining polygons.
        # Extend only the edges covered by subsequent cells in row-major order.
        faces = []
        for low, high in zip(y[:-1], y[1:]):
            for left, right in zip(x[:-1], x[1:]):
                r = right + .28*(right-left)
                h = high + .06*(high-low)
                faces.append([(left, low), (r, low), (r, h), (left, h)])
        ax.add_collection(PolyCollection(faces, edgecolors="none", antialiased=False,
                                         facecolors=palette(norm(values.ravel()))))
        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))

    # a. A native 15 x 97 discrete field. Independent markers in the upper
    # and lower halves of a row keep coincident offsets distinguishable.
    role = tr("主分析", "Primary") if w == 128 else tr("诊断", "Diagnostic")
    header(3, 4.8, "a", f"{w} m   ·   {role}   ·   "+tr("各窗的联合峰 J", "Joint peak J by window"))
    header(118, 4.8, "b", tr("两向复核的较小值 S", "Lower check score S"))
    palette = LinearSegmentedColormap.from_list("field", HEAT)
    norm = mpl.colors.Normalize(.25, 1.)
    top, step = 20, 5.05
    height = 15*step
    bottom = top+height
    ax = axes(10, top, 81, height)
    mesh(ax, np.arange(-48.5, 49), np.arange(-7.5, 8), joint)
    ax.axvline(0, ls=(0, (2, 2)), color="#ffffff", lw=.6)
    for k, r in data.items():
        ax.plot(r["held_m"], k+.20, ls="none", marker="o", ms=3.35, mec="white",
                mew=.65, mfc=DARK)
        ax.plot(r["local_m"], k-.20, ls="none", marker="D", ms=3.2, mec=DARK,
                mew=.60, mfc="#ffffff")
    ax.set(xticks=np.arange(-48, 49, 12), yticks=list(data), ylim=(-7.5, 7.5), xlim=(-48.5, 48.5))
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7.4)
    ax.set_xlabel(tr("第二轨横向偏移 τ (m)，正向近北", "A2 transverse offset τ (m), positive toward north"),
                  labelpad=2.7)
    label(5.3, 16.2, "k", 7.6, bold=True)
    label(4.5, 10.9, "J", 7.4, bold=True)
    ramp = axes(10, 9.8, 33, 2.3)
    values = np.linspace(.25, 1, 192)
    mesh(ramp, values, [0, 1], values[None, :-1])
    ramp.set(xticks=[.25, .5, .75, 1], xticklabels=["0.25", "0.50", "0.75", "1.00"], yticks=[])
    ramp.tick_params(length=1.2, pad=1.5, labelsize=6.7)
    symbol(51, 11.0, "o", DARK, DARK, 3.3)
    label(54, 11, tr("跨窗选择", "Other windows"), 7.1)
    symbol(51, 16, "D", DARK, "white", 3.25)
    label(54, 16, tr("本窗择优", "This window"), 7.1)
    label(103.6, 10.6, tr("偏移 (m)", "Offset (m)"), 7.1, GREY, ha="center")
    symbol(98.5, 15.9, "o", DARK, DARK, 3.3)
    symbol(109, 15.9, "D", DARK, "white", 3.25)
    # b. Never plot a missing correlation as if it had actually equalled -1.
    symbol(120, 11, "o", GREY, "white")
    label(123, 11, tr("零偏移", "Zero"), 7.1)
    symbol(139, 11, "o", BLUE, BLUE)
    label(142, 11, tr("跨窗偏移", "Other windows"), 7.1)
    label(179.8, 16, "ΔS", 7.5, bold=True, ha="right")
    bx = axes(119, top, 46, height)
    bx.set(xlim=(-.25, 1.02), ylim=(-7.5, 7.5), yticks=[], xticks=[-.2, 0, .4, .8])
    bx.spines[["left", "top", "right"]].set_visible(False)
    bx.axvline(0, color=LINE, lw=.55)
    bx.axvline(.96, color=RUST, lw=.8, ls=(0, (2, 1.4)))
    label(162.8, 16.1, "0.96", 7, RUST, True, "center")
    bx.set_xlabel(tr("复核分数 S", "Check score S"), labelpad=2.7)
    for k, r in data.items():
        y = top + (7.5-k)*step
        bold = k == 2
        label(98.5, y, fmt(r["held_m"], 0), 7.1, DARK, bold, "center")
        label(109, y, fmt(r["local_m"], 0), 7.1, GREY, bold, "center")
        if k != -7:
            rule(94, y+step/2, 180, y+step/2, "#e1e7ea", .4)
        x0, x1 = r["zero_score"], r["held_score"]
        color = BLUE if r["delta"] >= 0 else RUST
        near = abs(x0-x1) < .03
        if r["zero_tested"]:
            bx.plot([x0, x1], [k, k], lw=1, color="#859aa9")
            bx.plot(x0, k, marker="o", mfc="white", mec=GREY, mew=.8, ms=6 if near else 4.0)
        else:
            bx.text(-.22, k, "NA", color=RUST, fontsize=6.9, va="center")
        bx.plot(x1, k, marker="o", mfc=color, mec="white", mew=.45, ms=3.8 if near else 4.5)
        label(179.8, y, fmt(r["delta"], 3, True)+("" if r["zero_tested"] else "*"),
              7.1, color, bold or color == RUST, "right")
    label(3, 110, tr("窗心北坐标为 256 × k m。跨窗选择排除本窗和相邻窗。",
                       "Northing = 256 × k m. Exclude the target and its neighbours."), 7.1, GREY)
    label(179.8, 110, tr("平均 ΔS", "Mean ΔS")+f"  {fmt(stats['mean_change'], 3, True)}   ·   "+
          tr("增加", "Gains")+f"  {stats['increase']}/15   ·   "+
          tr("成对", "Paired")+f"  {fmt(stats['common_mean'], 3, True)}  "+
          f"({stats['common_increase']}/{stats['common_n']})", 7.35, BLUE, True, "right")
    rule(3, 114, 180, 114)
    # c. Non-exchangeable mismatches. The common set is specific to each mapping.
    header(3, 119, "c", tr("原对应和七种错配的平均 ΔS", "Mean ΔS for each mapping"))
    symbol(5.2, 125.4, "o", BLUE, BLUE, 3.6)
    label(8, 125.4, tr("全部 15 窗", "All 15"), 7.1)
    symbol(31, 125.4, "D", GREY, "white", 3.4)
    label(34, 125.4, tr("成对有效 n 窗", "Paired n"), 7.1)
    label(82, 125.4, tr("触边窗数", "Edge hits"), 7, GREY, ha="center")
    left, right = 20.5, 60.5
    def xf(v):
        return left+(v+.30)/.85*(right-left)
    for v in (-.25, 0, .25, .5):
        x = xf(v)
        label(x, 131, fmt(v, 2) if v else "0", 6.7, GREY, ha="center")
        rule(x, 133.3, x, 171.2, "#d6dfe3" if v else GREY, .45)
    label(67, 131, "n", 7.1, GREY, ha="center")
    label(77, 131, tr("跨窗", "Other"), 6.9, GREY, ha="center")
    label(89, 131, tr("本窗", "Self"), 6.9, GREY, ha="center")
    for i, (code, v) in enumerate(report["mappings"].items()):
        y = 135.6+4.75*i
        label(3, y, tr("原对应", "Original") if not i else code, 7, DARK, not i)
        x1, x2 = xf(v["mean_change"]), xf(v["common_mean"])
        rule(x1, y-.84, x2, y+.84, "#a2b2bc", .7)
        symbol(x1, y-.84, "o", BLUE, BLUE, 3.6, .45)
        symbol(x2, y+.84, "D", GREY, "white", 3.25, .7)
        for x, key in ((67, "common_n"), (77, "edge_held"), (89, "edge_local")):
            label(x, y, str(v[key]), 7, RUST if key.startswith("edge") and v[key] else DARK,
                  not i, "center")
    rule(96, 117, 96, 171.5)
    # d. The same k in both figures. The held choice is fixed before checking each phase.
    r = data[2]
    src.require(r["local_joint"] == report["max_I_joint"]
                and all(.91 <= r[f"held_{s}_{role}"] <= .98
                        for s in ("a", "b") for role in ("train", "test")), "case or axes changed")
    header(100, 119, "d", tr("k = +2   选峰与换网格复核", "k = +2   Peak and cross-check"))
    label(100, 125, tr("跨窗偏移", "Other windows")+f"  {fmt(r['held_m'], 0)} m", 7, GREY)
    symbol(139, 125, "o", GREY, "white", 3.9)
    label(142, 125, tr("选峰", "Peak"), 7)
    symbol(157.5, 125, "o", BLUE, BLUE, 3.9)
    label(160.5, 125, tr("复核", "Check"), 7)
    def xp(v):
        return 141 + (v-.91)/.07*37
    for v in (.92, .94, .96, .98):
        label(xp(v), 131, fmt(v, 2), 6.85, RUST if v == .96 else GREY, v == .96, "center")
        rule(xp(v), 133.3, xp(v), 145.8, RUST if v == .96 else LINE,
             .8 if v == .96 else .45, (0, (2, 1)) if v == .96 else "-")
    for i, key in enumerate(("a", "b")):
        a, b = r[f"held_{key}_train"], r[f"held_{key}_test"]
        y = 136.7+6.25*i
        label(100, y, ("7→6", "6→7")[i], 7.2, bold=True)
        label(109.7, y, f"{a:.4f} → {b:.4f}", 7.0)
        rule(xp(a), y, xp(b), y, GREY, .85)
        symbol(xp(a), y, "o", GREY, "white", 3.8)
        symbol(xp(b), y, "o", BLUE, BLUE, 3.8)
    rule(100, 148, 180, 148)
    for x, title in [(130, "τ (m)"), (147, "J"), (164, "S"), (176, tr("见证", "Pass"))]:
        label(x, 152, title, 6.9, GREY, ha="center")
    for i, role in enumerate(("held", "local")):
        y = 158+6*i
        label(100, y, tr("跨窗", "Other windows") if not i else tr("本窗择优", "This window"), 7)
        for x, key, digits in [(130, "m", 0), (147, "joint", 4), (164, "score", 4)]:
            label(x, y, fmt(r[role+"_"+key], digits), 7.1, DARK, not i, "center")
        yes = r[role+"_witness"]
        label(176, y, tr("是", "Yes") if yes else tr("否", "No"), 7.1,
              RUST if yes else GREY, True, "center")
    message = (tr("跨窗见证 0/15，全扫描最高 J = 0.9500。", "0/15 cross-window passes. Highest J = 0.9500.")
               if w == 128 else tr("跨窗见证 0/15，仅本窗择优 −6 m 时过线。", "0/15 cross-window passes. Only local −6 m passes."))
    label(100, 170, message, 7.1, BLUE, True)
    rule(3, 174, 180, 174)
    label(3, 177.4, tr("J 是两网格相关较小值在径向标签上的最大值。双向见证要求两向选峰与复核四项相关均 ≥ 0.96，两个标签相差 ≤ 4 m。",
                       "J maximises the lower grid correlation over radial labels. A pass requires all four correlations ≥ 0.96 and a label gap ≤ 4 m."), 7.05)
    caveat = (tr("缺失按 −1 计入全窗均值。", "Missing checks score −1 in the full mean. ") if w == 128 else
              tr("* 零偏移复核缺失按 −1 计。原对应中仅 k = −5 缺失，成对分析排除该窗。", "* Missing checks score −1. Original pairing omits k = −5 from paired results. "))
    label(3, 182.2, caveat + tr("触边指偏移等于 ±48 m。七种错配仅为描述性对照。",
                               "Edges are ±48 m. Mismatches are descriptive controls."), 7, GREY)
    label(3, 187, tr("LROC NAC 真实双轨 A 期开发数据。仅在选择偏移时留出窗口，未独立验高。",
                     "LROC NAC pair A, development data. Holdout applies only to offset choice. Elevation was not independently validated."), 7, GREY)
    return fig


def export(fig, fmt):
    buf = BytesIO()
    meta = {"Date": None} if fmt == "svg" else {"CreationDate": None} if fmt == "pdf" else {}
    fig.savefig(buf, format=fmt, dpi=320, metadata=meta)
    raw = buf.getvalue()
    if fmt == "svg":
        src.require(b"<image " not in raw and b"<text " in raw, "not vector")
        raw = b"\n".join(line.rstrip() for line in raw.splitlines())+b"\n"
    return raw


def verify_field(png, grid):
    """Independently sample all 15 x 97 cells in the finished PNG, avoiding the symbols."""
    from PIL import Image
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    with Image.open(BytesIO(png)) as im:
        pixels = np.asarray(im.convert("RGB"))
    palette = LinearSegmentedColormap.from_list("match", HEAT)
    expected = palette(Normalize(.25, 1.)(grid))[:, :, :3]*255.
    y = np.rint((20+(14.5-np.arange(15))*5.05)*320/25.4).astype(int)
    x = np.rint((10+(np.arange(97)+.5)*81/97)*320/25.4).astype(int)
    # Probe the centre strip, clear of the vertical zero-offset guide.
    valid = np.zeros_like(grid, dtype=bool)
    for dx in (-3, -2, 0, 2, 3):
        u = x+dx
        u[48] = x[48]-3
        for dy in (-1, 0, 1):
            sample = pixels[(y+dy)[:, None], u[None, :]]
            valid |= np.max(abs(sample-expected), axis=2) <= 1
    src.require(valid.all(), "cell value or orientation mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare tracked outputs in memory")
    args = parser.parse_args()
    all_data = src.read()

    def output(name, data):
        path = HERE / name
        if args.check:
            now = path.read_bytes() if name.endswith(".png") else src.lf(path)
            src.require(now == data, "redraw mismatch: "+name)
        else:
            path.write_bytes(data)
        print(name, len(data), src.sha256(data).hexdigest())

    rows = [row for group, _, _ in all_data.values() for row in group]
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output("folds.csv", text.getvalue().encode())
    info = {"source_sha256": src.INPUT_SHA, "score34_sha256": src.SCORE_SHA,
            "scales": {w: d for w, (_, d, _) in all_data.items()}}
    output("summary.json", (json.dumps(info, indent=2, allow_nan=False)+"\n").encode())
    import matplotlib.pyplot as plt
    for w, values in all_data.items():
        for lang in ("zh", "en"):
            fig = chart(w, *values, lang == "zh")
            name = f"offset-{w}-{lang}"
            output(name+".svg", export(fig, "svg"))
            if lang == "zh":
                png = export(fig, "png")
                verify_field(png, values[2])
                output(name+".png", png)
            elif not args.check:
                BUILD.mkdir(exist_ok=True)
                (BUILD / (name+".pdf")).write_bytes(export(fig, "pdf"))
            plt.close(fig)
    print("Verified 60 summaries, 23,280 offset-by-mapping profiles and 240 folds")
    print("Peak MiB", round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss)/2**20))


if __name__ == "__main__":
    main()
