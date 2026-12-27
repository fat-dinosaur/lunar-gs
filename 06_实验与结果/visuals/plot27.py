"""E027 模拟主图。无参数重建，--check 在内存重绘并比对已交付文件。"""
import argparse
from io import BytesIO
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source27 import collect, check, COORD, CORE, STEP
import numpy as np

os.environ["MPLCONFIGDIR"] = str(HERE / "build/mpl")
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.text import Text

INK, LIGHT, RULE = "#1A2C3B", "#4D616F", "#CBD5DB"
BLUE, RUST, TEAL = "#206890", "#B9471A", "#0D7275"
CJK = ["Arial", "Microsoft YaHei"]
W, H = 183, 169  # mm，以下版面位置以左上为原点，图轴内部按数据单位绘制。
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 7, "svg.fonttype": "none", "svg.hashsalt": "e027-0658", "pdf.fonttype": 42,
    "axes.linewidth": .55, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": LIGHT, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.1, "ytick.major.size": 2.1,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "xtick.major.width": .55, "ytick.major.width": .55,
    "legend.frameon": False, "axes.axisbelow": True, "lines.solid_capstyle": "round",
})


def box(fig, x, top, w, h):
    return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])


def text(fig, x, y, label, size=7, color=INK, align="left", weight="normal"):
    return fig.text(x / W, 1 - y / H, label, ha=align, va="center", fontsize=size,
                    weight=weight, color=color, family=CJK)


def heading(fig, x, y, letter, title):
    text(fig, x, y, letter, 9.1, weight="bold")
    text(fig, x + 4.6, y, title, 8, weight="bold")


def rule(fig, left, right, y, color=RULE, lw=.55):
    fig.add_artist(Line2D([left / W, right / W], [1-y/H]*2, transform=fig.transFigure,
                          color=color, lw=lw, solid_capstyle="butt"))


def shade(x):
    """真形坡面与西北光向点积，固定 35° 仰角，垂直 1 倍。"""
    ds, de = np.gradient(x, STEP)
    el = np.deg2rad(35)
    cosine = (np.sin(el) + (de + ds) * np.cos(el) / np.sqrt(2)) / np.sqrt(1 + ds**2 + de**2)
    return np.clip(cosine, 0, 1)


def maps(fig, meta, x, errors, delta):
    south = meta["grid"]["south_m"]
    half = len(x) * STEP / 2
    extent = (-half, half, half, -half)
    axes = [box(fig, left, 8.5, 42.5, 42.5) for left in (2, 47.5, 93, 138.5)]
    for ax in axes:
        ax.set_axis_off()
    heading(fig, 2, 4.1, "a", "模拟真形")
    text(fig, 44.5, 4.2, "E027  ·  0658", 7.1, LIGHT, "right")
    heading(fig, 47.5, 4.1, "b", "稳健局部平面高程误差 (m)")
    heading(fig, 93, 4.1, "c", "全数据法高程误差 (m)")
    heading(fig, 138.5, 4.1, "d", "各窗对 ΔB 的贡献 (μm)")
    land = LinearSegmentedColormap.from_list("shade", ["#172634", "#A0ABB1", "#FCFCF7"])
    axes[0].imshow(shade(x), cmap=land, vmin=0, vmax=1, origin="upper", extent=extent,
                   interpolation="nearest")
    # P–P′ 和比例尺均用真实米坐标。只有真形图叠加剖面线，保持误差格点可见。
    ax = axes[0]
    ax.plot([-48, 48], [south]*2, lw=1.7, color="white", solid_capstyle="butt")
    ax.plot([-48, 48], [south]*2, lw=.7, color=INK, solid_capstyle="butt")
    ax.plot([-12, 12], [south]*2, marker="|", ms=5, mew=1.2, color=RUST, lw=1.1)
    for e, t in ((-43, "P"), (42, "P′")):
        ax.text(e, south-3, t, fontsize=7.2, weight="bold", ha="center")
    ax.plot([-43, -19], [41]*2, color=INK, lw=1.6, solid_capstyle="butt")
    ax.text(-31, 37.5, "24 m", ha="center", weight="bold")
    ax.add_patch(Polygon([(40, -37), (37.5, -28), (40, -30), (42.5, -28)], color=INK, lw=.4))
    ax.text(40, -40, "N", ha="center", weight="bold")
    cmap = LinearSegmentedColormap.from_list("signed", [
        "#143C68", "#367CAE", "#9CCADD", "#FBFAF4", "#EDB096", "#C25D3B", "#832728"], N=257)
    limit = 1.8
    check(np.max(np.abs(errors)) < limit, "colour saturation")
    for ax, values in zip(axes[1:3], errors):
        im = ax.imshow(values, cmap=cmap, extent=extent, origin="upper",
                       vmin=-limit, vmax=limit, interpolation="nearest")
    # 5 × 5 窗按中心定位。外两圈没有完整窗口，显式留灰，不补零或拉伸。
    check(np.max(abs(delta)) < 3, "window colour saturation")
    local = LinearSegmentedColormap.from_list("contribution", [
        "#401760", "#784C95", "#B599C7", "#FCFAF6", "#79C0B4", "#157F79", "#084B49"], N=257)
    local.set_bad("#DAE0E4")
    contributions = axes[3].imshow(np.pad(delta, 2, constant_values=np.nan), origin="upper",
                                   extent=extent, cmap=local, vmin=-3, vmax=3, interpolation="nearest")
    text(fig, 23.25, 55.2, "模拟坑 · 中间噪声", 7, INK, "center")
    text(fig, 23.25, 59.2, "格距 1.5 m · 西北光照", 6.7, LIGHT, "center")
    for layer, start, width, ticks in ((im, 51, 81, [-1.8, -.9, 0, .9, 1.8]),
                                       (contributions, 141, 37.5, [-3, -1.5, 0, 1.5, 3])):
        bar = fig.colorbar(layer, cax=box(fig, start, 53.6, width, 2.2), orientation="horizontal",
                           ticks=ticks, format="{x:g}")
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=1.55, pad=2, labelsize=6.7)


def sections(fig, meta, z):
    south = f'{meta["grid"]["south_m"]:g}'.replace("-", "−")
    heading(fig, 2, 68.5, "e", f"P–P′ 剖面（南距 {south} m）")
    heading(fig, 115, 68.5, "f", "中央 24 m 放大")
    gap = np.max(abs(z[1, CORE] - z[2, CORE])) * 1000
    text(fig, 181, 68.6, f"两法最大高程差 {gap:.2f} mm", 6.8, LIGHT, "right")
    ax, zoom = box(fig, 13, 75, 94, 32), box(fig, 123, 75, 56, 32)
    for a, ticks in ((ax, np.arange(-48, 49, 12)), (zoom, np.arange(-12, 13, 6))):
        a.set(xticks=ticks, yticks=[-4, -3, -2, -1, 0, 1], ylim=(-4.6, 1.35))
        a.set_xlabel("东距 (m)", family=CJK, labelpad=1.6)
        a.axhline(0, lw=.48, color=RULE, zorder=0)
    ax.set_ylabel("去面高程 (m)", family=CJK, labelpad=2.7)
    ax.set_xlim(-48, 48)
    ax.axvspan(-12, 12, color="#FBEEE7", lw=0, zorder=-2)
    for e in (-12, 12):
        ax.axvline(e, lw=.6, ls=(0, (3, 2)), color="#D37F55", zorder=-1)
    zoom.set_xlim(-12.5, 12.5)
    ax.plot(COORD, z[0], color=INK, lw=1.05)
    ax.plot(COORD, z[1], color=BLUE, lw=1.95, ls=(0, (2, 1.3)))
    ax.plot(COORD, z[2], color=RUST, lw=.8)
    common = dict(ms=2.85, mew=.7)
    zoom.plot(COORD[CORE], z[0, CORE], color=INK, lw=.95, marker="s", label="真形", **common)
    zoom.plot(COORD[CORE], z[1, CORE], color=BLUE, lw=1.55, ls=(0, (2.4, 1.5)),
              marker="o", ms=4.4, mew=.85, mfc="white", label="稳健平面")
    zoom.plot(COORD[CORE], z[2, CORE], color=RUST, lw=.71, marker="o", ms=1.85,
              mew=.2, label="全数据法")
    zoom.legend(ncol=3, loc="center right", bbox_to_anchor=(108/W, 1-68.5/H),
                bbox_transform=fig.transFigure, handlelength=2.1, handletextpad=.5,
                columnspacing=1.3, borderaxespad=0, prop={"family": CJK, "size": 7})


def comparison(fig, meta):
    heading(fig, 2, 124, "g", "同景误差与微地貌幅度")
    text(fig, 75, 124.1, "模拟坑 0658", color=LIGHT, align="right")
    cols = [2.5, 41, 58, 75]
    for x, name, color in zip(cols, ("指标", "稳健平面", "全数据法", "相对变化"),
                              (LIGHT, BLUE, RUST, LIGHT)):
        text(fig, x, 131.7, name, 7, color, "left" if x == cols[0] else "right")
    rule(fig, 2, 75, 135)
    base, full = (meta["metrics"][m] for m in ("plane", "full"))
    names = ["高程 MSE (m²)", "高差 MSE (m²)", "形态总误差 (m²)", "同形幅度 B (mm)"]
    for j, (key, name) in enumerate(zip("hdlb", names)):
        y = 139 + j * 5.8
        text(fig, cols[0], y, name)
        for x, row in zip(cols[1:3], (base, full)):
            v = f"{row[key]*1000:.3f}" if key == "b" else f"{row[key]:.5f}"
            text(fig, x, y, v, 7.5, align="right")
        change = meta["change_percent"][key]
        text(fig, cols[3], y, f"{change:.2f}%".replace("-", "−"), 7.5,
             RUST if key == "b" else INK, "right", "bold")
    rule(fig, 2, 75, 159.7)
    text(fig, 2.5, 164, f"真形幅度 A = {base['a']*1000:.3f} mm", 7.1)
    text(fig, 75, 164, f"ΔB = {meta['change_B_mm']:.3f} mm".replace("-", "−"),
         7.4, RUST, "right", "bold")


def overview(fig, meta, cells):
    sample = meta["sample"]
    counts = list(sample["counts"].values())
    n, good, loss = cells.size, sum(counts[2:]), counts[3]
    heading(fig, 81, 124, "h", f"{n} 景模拟中 {good} 景整景有效，其中 {loss} 景同形幅度衰减")
    ax = box(fig, 99, 136, 65, 23)
    ax.set(xlim=(-.5, 63.5), ylim=(5.6, -.75))
    ax.set_axis_off()
    symbols = [
        ("o", 1.94, "white", "#748595", .48, "停步"),
        ("o", 1.94, "#738695", "none", 0, "更新未达标"),
        ("s", 2.16, TEAL, "none", 0, "有效未衰减"),
        ("D", 1.75, RUST, "none", 0, "有效且衰减"),
    ]
    for j, (mark, size, fc, ec, ew, title) in enumerate(symbols):
        y, x = np.nonzero(cells == j)
        ax.plot(x, y, ls="none", marker=mark, ms=size, mfc=fc, mec=ec, mew=ew,
                label=f"{title} {counts[j]}")
    ax.legend(ncols=4, loc="center", bbox_to_anchor=(130.9/W, 1-131.7/H),
              bbox_transform=fig.transFigure, columnspacing=1.25, handlelength=1,
              handletextpad=.27, markerscale=1.65, borderaxespad=0, prop={"family": CJK, "size": 6.65})
    for y in (1.5, 3.5):
        ax.axhline(y, color=RULE, lw=.4, zorder=0)
    for x in np.arange(7.5, 63, 8):
        ax.axvline(x, color=RULE, lw=.34, zorder=0)
    ax.plot(sample["group"], -.47, "v", ms=3.8, mfc=INK, mew=0, clip_on=False)
    yrows = 136 + (np.arange(6) + .75)*23/6.35
    for name, y in zip(("坑", "断坡岩块", "宽带起伏"), (yrows[::2]+yrows[1::2])/2):
        text(fig, 90.8, y, name, 6.65, align="right")
    for y, noise, row in zip(yrows, ["中间", "压力"]*3, cells):
        text(fig, 97.5, y, noise, 6.4, LIGHT, "right")
        text(fig, 172, y, str(sum(row >= 2)), align="right")
        text(fig, 181, y, str(sum(row == 3)), color=RUST, align="right")
    for k in (*range(0, 63, 8), 63):
        text(fig, 99 + (k + .5)*65/64, 161.1, str(k), 6.5, LIGHT, "center")
    text(fig, 97.5, 161.1, "组号", 6.5, LIGHT, "right")
    text(fig, 172, 161.1, "有效", 6.35, LIGHT, "right")
    text(fig, 181, 161.1, "衰减", 6.35, RUST, "right")
    text(fig, 81, 165.2, "每列为同一组的 6 景。黑三角标出组号 31 的模拟坑 0658。", 6.7, LIGHT)


def inspect_labels(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(renderer)
        if b.width and b.height:
            check(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max), "outside " + t.get_text())
            for other, prev in boxes:
                check(not b.overlaps(prev), f"overlap {other}/{t.get_text()}")
            boxes.append((t.get_text(), b))
    return len(boxes)


def render(meta, cells, truth, errors, delta, profiles):
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=300, facecolor="white")
    maps(fig, meta, truth, errors, delta)
    sections(fig, meta, profiles)
    comparison(fig, meta)
    overview(fig, meta, cells)
    print("Labels inside page, no overlapping text boxes:", inspect_labels(fig))
    result = {}
    for ext, props in (("svg", {"Date": None}), ("pdf", {"CreationDate": None}), ("png", {})):
        buf = BytesIO()
        fig.savefig(buf, format=ext, dpi=300, metadata=props)
        raw = buf.getvalue()
        if ext == "svg":
            raw = b"\n".join(line.rstrip() for line in raw.splitlines()) + b"\n"
        result["E027." + ext] = raw
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只比对，PDF 为本机可选派生件")
    args = parser.parse_args()
    *scene, data = collect()
    print("E027 input hashes 768/768, prediction 0658, scores 4/4, weights 3/3 matched.")
    data.update(render(*scene))
    for name, raw in data.items():
        target = HERE / name
        if args.check:
            if name == "E027.pdf" and not target.exists():
                continue
            saved = target.read_bytes()
            if name.endswith(".svg"):
                saved = saved.replace(b"\r\n", b"\n")
            check(saved == raw, "differs: " + name)
        else:
            target.write_bytes(raw)
        print("matched" if args.check else "wrote", name, len(raw))


if __name__ == "__main__":
    main()
