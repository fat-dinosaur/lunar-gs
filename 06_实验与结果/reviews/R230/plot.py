"""Paired synthetic ranking changes and the full-interval error-ratio bound.
Source tables only. Each row is one material and initial phase. No exclusions.
"""
import argparse
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(HERE.parents[2]/"local/r230-mpl")
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

W, H = 183, 122
INK, GREY, EDGE = "#132f42", "#405967", "#b3c5cc"
TEAL, RUST, BLUE = "#006d67", "#ad451c", "#16598a"
META = {
    "fits.csv": "9073b447c2c47545533d3c29dddea0e75805ab0a16ccb2679833b0771d487925",
    "decisions.csv": "ae96038490d8a7fd37b0a9e25b6784cf4ad195f95c9a4e35d0d10560838dfba7",
    "bounds.csv": "090fbb2d6cead750254387a409d7a52e2d1d07586de1ebf892958b03265973d1",
}


def rows(filename):
    data = (HERE/filename).read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != META[filename]:
        raise ValueError(filename)
    return [s for s in csv.DictReader(io.StringIO(data.decode("ascii"))) if s["run"]=="locked"]


def use_data():
    def key(s):
        return s["material"], int(s["j"])
    scores = {(key(s), s["candidate"]): s for s in rows("fits.csv") if s["phase"] == "j"}
    ds = {key(s): s for s in rows("decisions.csv")}
    bs = {key(s): s for s in rows("bounds.csv")}
    if len(scores) != 180 or len(ds) != 36 or set(ds) != set(bs):
        raise ValueError("incomplete pairing")
    result = []
    for i, m in enumerate(("plain", "plus", "minus")):
        for j in range(12):
            ix = m, j
            f, g = scores[ix, "up4"], scores[ix, "true"]
            a, b = [1000*(float(f[k])-float(g[k])) for k in ("prior", "rms")]
            c = int(bs[ix]["ratio_lo_ppm"])/1e6
            d = float(ds[ix]["max_ratio"])
            if not (-3.4<a<0<b<4.1 and .5<c<=d<.92 and ds[ix]["choice"]=="reject"):
                raise ValueError(ix)
            result.append((i*13+j, a, b, c, d))
    return result


def plot():
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC")
                 if f in names), None)
    if font is None:
        raise RuntimeError("Install a supported CJK typeface.")
    warnings.filterwarnings("error", "Glyph .* missing")
    mpl.rcParams.update({"font.family": [font, "DejaVu Sans"], "font.size": 7,
                         "axes.linewidth": .55, "text.color": INK, "axes.edgecolor": EDGE,
                         "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "r230-half-ratio-v1", "axes.unicode_minus": False})
    data = use_data()
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=180, facecolor="white")

    def txt(x, y, text, size=7, colour=INK, bold=False, align="left"):
        return fig.text(x/W, 1-y/H, text, fontsize=size, color=colour,
                        weight="bold" if bold else "normal", ha=align, va="center")

    def rule(y):
        fig.add_artist(Line2D([3/W, 180/W], [1-y/H]*2, lw=.45, color=EDGE,
                              transform=fig.transFigure))

    def sample(x, y, symbol, col, open_mark, label):
        fig.add_artist(Line2D([x/W], [1-y/H], ls="", marker=symbol, ms=3.6, mew=.85,
                              color=col, mfc="white" if open_mark else col,
                              transform=fig.transFigure))
        txt(x+2.5, y, label, 6.8, GREY)

    txt(3, 6.5, "跨轴平移锁零后，真面全部排第一，却没有一例通过验收", 10.5, INK, True)
    txt(180, 6.5, "R230   /   合成诊断", 7.2, TEAL, True, "right")
    txt(3, 13, "原有 36 个错例，每行对应同一材质和初相。沿轴注入 +1.6 m，拟合范围仍为 ±0.8 m，反射律固定为真实的 LS。", 7, GREY)
    rule(17)
    txt(3, 22.2, "a", 10, bold=True)
    txt(9, 22.2, "误差排序在每例中都发生翻转", 8.3, bold=True)
    txt(98, 22.2, "b", 10, bold=True)
    txt(104, 22.2, "误差比下界仍高于接受上限", 8.3, bold=True)
    sample(20, 28.4, "s", RUST, False, "跨轴自由，错面胜出")
    sample(58, 28.4, "o", TEAL, False, "跨轴锁零，真面胜出")
    sample(104.5, 28.4, "D", BLUE, True, "全区间下界")
    sample(134, 28.4, "o", BLUE, False, "联合解的实际误差比")

    def panel(x, width, limits, ticks):
        ax = fig.add_axes([x/W, 1-101/H, width/W, 68/H])
        ax.set(xlim=limits, ylim=(38.3, -1.3), yticks=[])
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.grid(axis="x", color="#d8e2e6", lw=.38, zorder=0)
        ax.tick_params(axis="x", length=2.2, pad=2, colors=GREY, labelsize=6.8, width=.55)
        for side in ("top","left","right"):
            ax.spines[side].set_visible(False)
        ax.axhspan(12, 25, color="#f2f6f8", zorder=-2, ec="none")
        for edge in (12, 25):
            ax.axhline(edge, lw=.4, c=EDGE, zorder=-1)
        return ax

    a = panel(18, 72, (-3.45, 4.23), range(-3, 5))
    b = panel(102, 77, (.465, .925), [.5, .6, .7, .8, .9])
    a.axvline(0, lw=.85, color=GREY)
    b.axvspan(.465, .5, fc="#dcece6", alpha=.9, ec="none", zorder=0)
    b.axvline(.5, lw=1, color=TEAL, ls=(0,(3,1.6)))
    for i, (zh, en) in enumerate((("均匀", "plain"), ("正相", "plus"), ("反相", "minus"))):
        y = 33 + 68*(i*13+5.5+1.3)/39.6
        txt(8.8, y-1.8, zh, 7.3, INK, True, "center")
        txt(8.8, y+1.8, en, 6.1, GREY, False, "center")
    for y, f, g, lo, r in data:
        a.plot([f,g], [y,y], color="#9cabb2", lw=.55, zorder=2)
        a.plot(f, y, "s", ms=3.1, mew=0, color=RUST)
        a.plot(g, y, "o", ms=3.35, mew=0, color=TEAL)
        b.plot([lo,r], [y,y], color="#86a9c3", lw=.65, zorder=2)
        b.plot(lo, y, "D", ms=2.85, mew=.72, mfc="white", mec=BLUE)
        b.plot(r, y, "o", ms=3.35, mew=0, color=BLUE)
    y, _, _, low, obs = min(data, key=lambda t: t[3])
    b.text(.63, y+3.9, f"最小下界 {low:.5f}\n反相组，初相 1",
           fontsize=7, color=BLUE, ha="left", va="center", linespacing=1.5)
    txt(54, 110.5, "上移 4 m 面与真面的联合 RMS 之差（× 10⁻³）", 7, INK, False, "center")
    txt(140.5, 110.5, "两相误差比的较大值（接受上限 0.5）", 7, INK, False, "center")
    rule(114)
    txt(3, 118.3, "每组初相自上而下为 0 至 11。误差比为回代 RMS 除以该相独立次名 RMS。空心菱形表示数学下界，连线不表示置信区间。", 6.6, GREY)
    fig.canvas.draw()
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text():
            x0, y0, x1, y1 = text.get_window_extent().extents
            if min(x0,y0,fig.bbox.xmax-x1,fig.bbox.ymax-y1) < 0:
                raise ValueError("cropped text "+text.get_text())
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create", action="store_true")
    p.add_argument("--pdf", type=Path, help="optional print PDF in a new local file")
    args = p.parse_args()
    fig = plot()
    for ext in ("png", "svg"):
        out = io.BytesIO()
        fig.savefig(out, format=ext, dpi=320, metadata={"Date":None} if ext=="svg" else {})
        data = out.getvalue()
        if ext == "svg":
            data = b"\n".join(s.rstrip() for s in data.splitlines())+b"\n"
            root = ET.fromstring(data)
            if len(root.findall(".//{http://www.w3.org/2000/svg}text")) < 20:
                raise ValueError("lost editable text")
        path = HERE/("rank-and-refusal."+ext)
        if args.create:
            with path.open("xb") as f:
                f.write(data)
        elif (path.read_bytes().replace(b"\r\n", b"\n") if ext=="svg" else path.read_bytes()) != data:
            raise ValueError("render differs, check environment "+ext)
        print(ext, sha256(data).hexdigest())
    if args.pdf:
        with args.pdf.open("xb") as f:
            fig.savefig(f, format="pdf", metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    main()
