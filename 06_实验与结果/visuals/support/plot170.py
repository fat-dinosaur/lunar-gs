"""R170. Geometry of native pixel reuse. Offline, with optional camera verification."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
for key in ("OPENBLAS", "MKL", "OMP", "BLIS", "NUMEXPR"):
    os.environ[key + "_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = str(BUILD / "mpl")
os.environ["MPLBACKEND"] = "Agg"

import psutil

proc = psutil.Process()
if hasattr(proc, "cpu_affinity"):
    proc.cpu_affinity(proc.cpu_affinity()[:1])
sys.path.insert(0, str(HERE))
import numpy as np
import evidence as ev

W, H = 183, 183
INK, GREY, GUIDE = "#19252e", "#475965", "#bccbd1"
BLUE, GOLD, SHARED = "#115b99", "#a84900", "#212337"
SKY, SAND = "#689fcb", "#ffda87"
SNAPSHOT = "781f210bd78b2c4111f907b3530c8a39b1f806bef458276db952a9314b9c6ae8"


def figure(ex, groups, zh):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Rectangle

    mpl.rcParams.update({"font.family": ["Arial", "Microsoft YaHei"] if zh else ["Arial"],
                         "font.size": 7.2, "text.color": INK, "axes.labelcolor": INK,
                         "axes.linewidth": .55, "axes.edgecolor": GREY,
                         "xtick.color": GREY, "ytick.color": GREY, "xtick.labelsize": 6.8,
                         "ytick.labelsize": 6.8, "xtick.major.width": .55, "ytick.major.width": .55,
                         "xtick.major.pad": 1.7, "ytick.major.pad": 1.7,
                         "xtick.major.size": 2, "ytick.major.size": 2,
                         "svg.fonttype": "none", "svg.hashsalt": "R170-support",
                         "pdf.fonttype": 42, "path.simplify": False})
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=150)

    def tr(cn, en):
        return cn if zh else en

    def label(x, y, s, size=7.3, color=INK, bold=False, ha="left", angle=0):
        fig.text(x/W, 1-y/H, s, size=size, color=color, weight="bold" if bold else "normal",
                 ha=ha, va="center", rotation=angle)

    def title(x, y, letter, s):
        label(x, y, letter, 9.8, bold=True)
        label(x+5, y, s, 8.1, bold=True)

    def line(x, y, x1, y1, color=GUIDE, lw=.55):
        fig.add_artist(Line2D([x/W, x1/W], [1-y/H, 1-y1/H], transform=fig.transFigure,
                              color=color, lw=lw, solid_capstyle="butt"))

    def box(x, y, w, h, color, edge="none"):
        fig.add_artist(Rectangle((x/W, 1-(y+h)/H), w/W, h/H, transform=fig.transFigure,
                                 fc=color, ec=edge, lw=.5))

    def axes(x, y, w, h):
        ax = fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H])
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.set_aspect("equal")
        return ax

    def cell(ax, u, v, color, width=1, height=1, ec="none", lw=.35, **kw):
        ax.add_patch(Rectangle((u-.5, v-.5), width, height, fc=color, ec=ec, lw=lw, **kw))

    def mark(ax, x, y, select, ms=5.5):
        ax.plot(x, y, marker="o" if select else "D", ms=ms, mfc=BLUE if select else GOLD,
                mec="white", mew=.7, zorder=5, ls="none")

    # a. Exact ground anchors, before projection.
    p, q = ex["P_index"], ex["Q_index"]
    east, north = ev.sweep.anchors(ex["k"], ex["width_m"])
    uv = np.asarray(ex["peak_uv"])
    path = np.asarray(ex["path_h_u_v"])
    shared = set(map(tuple, ex["shared_xy"]))
    check = set.union(*ev.pixels(uv[49:]))
    title(3, 4.2, "a", tr("固定窗   k = 0，宽 32 m", "Fixed window   k = 0, 32 m"))
    title(63, 4.2, "b", tr("A1  仅查选中标签", "A1   Selected label only"))
    title(123.5, 4.2, "c", tr("A1  查选峰全程", "A1   Full search"))
    label(8, 10, tr("7×7 选峰", "7×7 select"), 7.3, BLUE, True)
    label(33, 10, tr("6×6 复核", "6×6 check"), 7.3, GOLD, True)
    for x, marker, colour in ((5.3, "o", BLUE), (30.3, "D", GOLD)):
        fig.add_artist(Line2D([x/W], [1-10/H], transform=fig.transFigure,
                              color=colour, marker=marker, ms=3.2, mew=0))
    label(68, 10, "h* = 808 m", color=GREY)
    label(128.5, 10, tr("全部 12,588 个候选标签", "All 12,588 trial labels"), color=GREY)
    top, side = 15, 42
    a = axes(12, top, side, side)
    for sl, color, marker in [(slice(49), BLUE, "o"), (slice(49, None), GOLD, "D")]:
        a.plot(east[sl], north[sl], ls="none", marker=marker, color=color, ms=2.8, mew=0)
    a.add_patch(Rectangle((-16, -16), 32, 32, fc="none", ec=GUIDE, lw=.55))
    for i, name, dx, dy in [(p, "P", 2.45, 0), (49+q, "Q", 2.6, 0)]:
        mark(a, east[i], north[i], i == p, 5)
        a.text(east[i]+dx, north[i]+dy, name, ha="center", va="center", fontsize=7.2,
               color=BLUE if i == p else GOLD, weight="bold", zorder=8,
               bbox=dict(boxstyle="square,pad=.02", fc="white", ec="none"))
    a.set(xlim=(-18, 18), ylim=(-18, 18), xticks=[-16, 0, 16], yticks=[-16, 0, 16])
    a.set_xlabel(tr("东向 (m)", "East (m)"), labelpad=1.5)
    label(3, 36, tr("北向 (m)", "North (m)"), ha="center", angle=90)
    label(33, 70, tr("49 点选峰，36 点复核", "49 select, 36 check"), 7.6, ha="center", bold=True)

    # b–c. Each coloured square is an actual integer native pixel, not a ground point.
    x0, x1, y0, y1 = ex["crop"]
    for full, x in enumerate((74, 135)):
        ax = axes(x, top, side, side)
        if full:
            # Merge vertically adjacent identical runs to avoid SVG hairlines.
            strips = []
            for y, start, end in ex["swept_rows_y_x0_x1"]:
                if strips and strips[-1][1:] == [y-1, start, end]:
                    strips[-1][1] = y
                else:
                    strips.append([y, y, start, end])
            for first, last, start, end in strips:
                cell(ax, start, first, SKY, end-start+1, last-first+1)
        else:
            for u, v in uv[:49]:
                cell(ax, np.floor(u), np.floor(v), SKY, 2, 2)
        for u, v in uv[49:]:
            cell(ax, np.floor(u), np.floor(v), SAND, 2, 2, ec=GOLD, lw=.45)
        if full:
            for u, v in sorted(shared):
                cell(ax, u, v, SHARED)
        for i, code, shift in [(p, "P", -4.9), (49+q, "Q", 4.9)]:
            if full and i == p:
                continue
            xmid, ymid = np.floor(uv[i])+.5
            ax.add_patch(Circle((xmid, ymid), 2.55, fc="none", ec=INK, lw=.8))
            ax.text(xmid+shift, ymid-(1.5 if full else .5), code, ha="center", va="center",
                    weight="bold", fontsize=7.1)
        ax.set(xlim=(x0-.5, x1+.5), ylim=(y1+.5, y0-.5),
               xticks=[2840, 2860, 2880], yticks=[15920, 15940, 15960])
        ax.set_xlabel(tr("原生列", "Native column"), labelpad=1.5)
        label(x-11, 36, tr("原生行", "Native line"), ha="center", angle=90)
        count = len(shared) if full else 0
        label(x+side/2, 70, tr(f"共用 {count} / {len(check)} 个像元",
                                f"{count} / {len(check)} pixels shared"), 7.7, INK, True, "center")

    for x, color, txt in [(6, SKY, tr("选峰网格访问的像元", "Pixels used for selection")),
                          (65, SAND, tr("选中标签的复核像元", "Check pixels at the selected label")),
                          (136, SHARED, tr("两者共用", "Shared pixels"))]:
        box(x, 74.4, 3.6, 2.5, color, GOLD if color == SAND else "none")
        label(x+5, 75.6, txt, 7.2)
    line(3, 80, 180, 80)

    # d. Isolate P's motion and hold Q at the selected label. Aspect ratio is 1:1.
    title(3, 85, "d", tr("P 的投影随标签移动，Q 的投影固定在选中标签", "Projection of P as h increases, with Q fixed at h*"))
    title(126, 84.4, "e", tr("两组四邻共用两个像元", "Two shared neighbours"))
    label(131, 88.6, "P (744.5 m)   ·   Q (808 m)", 7, GREY)
    d = axes(14, 91.5, 105.6, 21.6)
    d.set(xlim=(2842.5, 2886.5), ylim=(15947.5, 15938.5),
          xticks=[2845, 2855, 2865, 2875, 2885], yticks=[15940, 15943, 15946])
    d.set_xlabel(tr("A1 原生列", "A1 native column"), labelpad=1.6)
    label(3, 102, tr("原生行", "Native line"), ha="center", angle=90)
    start, stop, ref = path[0, 1:], path[-1, 1:], uv[49+q]
    for (u, v), color in [(start, SKY), (stop, SKY), (ref, SAND)]:
        cell(d, np.floor(u), np.floor(v), color, 2, 2)
    for u, v in ex["example_xy"]:
        cell(d, u, v, SHARED)
    d.plot(path[:, 1], path[:, 2], color=BLUE, lw=1)
    for z in (36, 76, 116):
        d.annotate("", xy=path[z, 1:], xytext=path[z-9, 1:],
                   arrowprops=dict(arrowstyle="-|>", lw=1, color=BLUE, shrinkA=0, shrinkB=0))
    mark(d, *ref, False)
    for xy in (start, stop):
        mark(d, *xy, True)
    d.text(2845.7, 15940.1, "Q  (808 m)", color=GOLD, va="center", weight="bold")
    d.text(2843.6, 15946.1, "P  (744.5 m)", color=BLUE, va="center", weight="bold")
    d.text(2885.6, 15946.1, "P  (808 m)", color=BLUE, va="center", weight="bold", ha="right")
    d.text(2864.5, 15940.1, tr("轨迹节选，标签 h 递增", "Path segment, increasing h"),
           ha="center", va="center", color=GREY)
    label(3, 125, tr("双线性插值各取四邻。P 在 744.5 m 访问了 Q 在 808 m 复核时用到的两个像元。",
                     "Q at 808 m shares two of its four bilinear neighbours with P at 744.5 m."), 7.2)

    # e. Native cell centres at integral coordinates. Mark the fractional queries.
    z = axes(146, 91.5, 18, 27)
    z.set(xlim=(2844.5, 2846.5), ylim=(15944.5, 15941.5), xticks=[2845, 2846],
          yticks=[15942, 15943, 15944])
    z.set_xlabel(tr("A1 原生列", "A1 native column"), labelpad=1.6)
    for y in (15942, 15943, 15944):
        for x in (2845, 2846):
            cell(z, x, y, [SAND, SHARED, SKY][y-15942], ec="white", lw=.65)
    mark(z, *ref, False, 6.5)
    mark(z, *start, True, 6.5)
    for y, name, colour in [(15942, tr("仅 Q", "Q only"), GOLD), (15943, tr("共用", "Both"), INK),
                            (15944, tr("仅 P", "P only"), BLUE)]:
        z.text(2846.8, y, name, color=colour, va="center", weight="bold", clip_on=False)
    line(3, 130, 180, 130)

    # f. Text gives exact counts, bars give fractions on one common 0–100% scale.
    title(3, 135, "f", tr("原对应，15 窗合计", "Physical pairing, 15 windows"))
    label(70, 135, tr("共用像元数   选中标签 → 选峰全程", "Shared pixels, selected label → full search"),
          7.4, bold=True)
    label(179, 135, tr("条长为全程占比", "Bars show reuse / n"), 7.0, GREY, ha="right")
    label(4, 142, tr("窗宽", "Width"), 7.2, bold=True)
    for j, w in enumerate(ev.WIDTHS):
        label(4, 148+5.6*j, f"{w} m", 7.1)
    for i, (s, track) in enumerate([(s, p) for s in ev.DIRECTIONS for p in ev.TRACKS]):
        x = 21+i*40.3
        part = [a for a in groups if a["track"] == track and a["select"] == s]
        den, = {r["native"] for r in part}
        caption = f"A{1+i%2}   {s}→{13-s}   n = {den:,}"
        label(x, 142, caption, 7.05, bold=True)
        for j, r in enumerate(part):
            y = 148+5.6*j
            label(x, y, f'{r["same"]} → {r["scan"]:,}', 7.2)
            box(x+16, y-1.05, 20, 2.1, "#e3ebf0")
            if r["scan"]:
                box(x+16, y-1.05, 20*r["scan"]/den, 2.1, SHARED)
    line(3, 145, 180, 145)
    line(3, 169, 180, 169)
    label(3, 173, tr("每窗、每轨、每个选峰方向分别去重。n 是复核像元次。选峰全程包含仅用于检查纹理的访问。",
                     "Deduplicate by window, track and direction before summing. n counts check pixels. Full search includes texture tests."), 7.1)
    label(3, 178.3, tr("名义相机几何，未读取影像亮度。h 为候选径向偏移，不能据此推算实测高程或选峰偏差。",
                       "Nominal camera geometry only. Trial offsets h do not measure elevation. Access overlap alone cannot quantify bias."), 7.1, GREY)
    return fig


def render(fig, fmt):
    output = BytesIO()
    meta = {"Date": None} if fmt == "svg" else {"CreationDate": None} if fmt == "pdf" else {}
    fig.savefig(output, format=fmt, dpi=320, metadata=meta)
    data = output.getvalue()
    if fmt == "svg":
        ev.require(b"<image " not in data and b"<text " in data, "expected editable vector artwork")
        data = b"\n".join(line.rstrip() for line in data.splitlines()) + b"\n"
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="optional relative path to authorized kernel directory parent")
    parser.add_argument("--check", action="store_true", help="redraw in memory and compare tracked outputs")
    args = parser.parse_args()
    groups = ev.tables()
    path = HERE / "geometry.json"
    if args.local is not None:
        ev.require(not args.local.is_absolute(), "relative path required")
        source = ev.reconstruct(args.local)
        data = (json.dumps(source, separators=(",", ":"), allow_nan=False)+"\n").encode()
        ev.require(ev.sha256(data).hexdigest() == SNAPSHOT, "camera replay differs")
        if not args.check:
            path.write_bytes(data)
        print("Camera replay: primary A1 and A2, centre window, 12,588 labels each")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    ev.require(ev.sha256(data).hexdigest() == SNAPSHOT, "geometry snapshot drift")
    ex = json.loads(data)
    ev.verify(ex)
    print("R163 / E033: 240 records, 16 totals. A1 overlap: 0 -> 20 of 144 pixels")
    import matplotlib.pyplot as plt
    for lang in ("zh", "en"):
        fig = figure(ex, groups, lang == "zh")
        for fmt in (["svg", "png"] if lang == "zh" else ["svg", "pdf"]):
            if fmt == "pdf" and args.check:
                continue
            folder = BUILD if fmt == "pdf" else HERE
            path = folder / f"support-{lang}.{fmt}"
            data = render(fig, fmt)
            if args.check:
                current = path.read_bytes()
                if fmt == "svg":
                    current = current.replace(b"\r\n", b"\n")
                ev.require(current == data, "different output: " + path.name)
            else:
                folder.mkdir(exist_ok=True)
                path.write_bytes(data)
            print(path.name, len(data), ev.sha256(data).hexdigest())
        plt.close(fig)
    print("Peak MiB", round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss)/2**20))


if __name__ == "__main__":
    main()
