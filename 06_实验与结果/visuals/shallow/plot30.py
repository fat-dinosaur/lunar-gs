"""Bilingual E030 figures from the released synthetic A ledger only."""
import argparse
import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source30 import HERE, NATIVE, CONE, REF, METHODS, derive, np, need

os.environ["MPLCONFIGDIR"] = str(HERE/"build/mpl")
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text

W = 183
INK, GREY, RULE, GRID = "#142839", "#455967", "#a4b5be", "#dce4e7"
BLUE, GOLD, PINK = "#12608f", "#914379", "#ac410f"
GREEN, BAND = "#146451", "#d9eee6"
COL = {NATIVE: BLUE, CONE: GOLD, REF: GREY}
mpl.rcParams.update({"font.family": "Arial", "font.size": 7.4, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.linewidth": .55, "xtick.color": GREY, "ytick.color": GREY,
                     "xtick.major.size": 2.4, "ytick.major.size": 2.4, "xtick.major.pad": 2.4,
                     "ytick.major.pad": 2.4, "xtick.major.width": .55, "ytick.major.width": .55,
                     "svg.fonttype": "none", "svg.hashsalt": "E030-shallow", "pdf.fonttype": 42,
                     "lines.solid_capstyle": "round", "path.simplify": False})


class Page:
    def __init__(self, height, lang):
        self.h = height
        self.zh = lang == "zh"
        self.fig = plt.figure(figsize=(W/25.4, height/25.4), dpi=300, facecolor="white")

    def tr(self, cn, en):
        return cn if self.zh else en

    def name(self, m):
        return {NATIVE: self.tr("原生法", "Native"), CONE: self.tr("双锥法", "Dual cone"),
                REF: self.tr("原参照", "Profile")}[m]

    def text(self, x, y, s, size=7.4, col=INK, ha="left", bold=False, angle=0):
        family = ["Arial", "Microsoft YaHei"] if self.zh else "Arial"
        return self.fig.text(x/W, 1-y/self.h, s, size=size, color=col, va="center", ha=ha,
                             rotation=angle, weight="bold" if bold else "normal", family=family)

    def title(self, x, y, letter, cn, en):
        self.text(x, y, letter, 10, bold=True)
        self.text(x+5, y, self.tr(cn, en), 8.5, bold=True)

    def line(self, x, x2, y, color=RULE, lw=.6, ls="-", symbol=None, face="white"):
        self.fig.add_artist(Line2D([x/W, x2/W], [1-y/self.h]*2, transform=self.fig.transFigure,
                                   color=color, lw=lw, ls=ls, marker=symbol, mfc=face, ms=4, mew=.9))

    def ax(self, x, top, w, h):
        return self.fig.add_axes([x/W, 1-(top+h)/self.h, w/W, h/self.h])

    def key(self, x, y):
        self.line(x, x, y, INK, symbol="o")
        self.text(x+2.6, y, self.tr("名义光照", "Nominal"), 7.25)
        self.line(x+19, x+19, y, INK, symbol="D", face=INK)
        self.text(x+21.6, y, self.tr("虚拟改光 +85°", "Virtual +85°"), 7.25)


def paired(ax, x, y, col, dashed=False):
    ax.plot(x, y, color=col, lw=1.1, ls=(0, (3, 2)) if dashed else "-", zorder=2)
    ax.plot(x[0], y[0], marker="o", mfc="white", mec=col, mew=1.1, ms=4.7, zorder=3)
    ax.plot(x[1], y[1], marker="D", color=col, mec="white", mew=.5, ms=4.8, zorder=3)


def terrain(p, ex):
    t = p.tr
    p.title(1.5, 4, "a", "同组真形与同貌平地", "True profiles and a look-alike flat")
    p.text(1.6, 11, t("模拟组 196    已知坑位与宽度", "Simulation 196    Known centre and width"), 7.6, GREY)
    ax = p.ax(12.8, 20, 73, 33.2)
    ax.set(xlim=(-15, 15), ylim=(-190, 10), yticks=[-180, -120, -60, 0], xticks=range(-15, 16, 5))
    w = ex["shape"]["w_m"]
    x = np.linspace(-15, 15, 301)
    curves = {k: -100*ex["cases"][k+"_0"]["truth_m"]*np.exp(-.5*(x/w)**2)
              for k in ("P", "D20", "D10", "M")}
    ax.fill_between(x, curves["P"], 0, color="#eef3f6")
    for k, color, style in (("P", "#456d7d", "-"), ("D20", GREEN, "-"),
                            ("D10", GREEN, "--"), ("M", INK, "-")):
        ax.plot(x, curves[k], lw=1.05, color=color, ls=style)
    for x0, name, color, style in ((3, t("平地 M", "Flat M"), INK, "-"),
                                   (24, "10 cm", GREEN, "--"), (44, "20 cm", GREEN, "-"),
                                   (64, t("深坑 P", "Pit P"), "#456d7d", "-")):
        p.line(x0, x0+5, 16.3, color, 1.05, style)
        p.text(x0+6.3, 16.3, name, 7.1, color)
    ax.annotate(f"P   {abs(curves['P'][150]):.2f} cm", (0, curves["P"][150]), (0, -103),
                ha="center", va="center", fontsize=7.4, color=INK,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=.65, shrinkB=3))
    ax.text(0, -55, f"w = {w:.2f} m", ha="center", va="center", color=GREY)
    p.text(1.7, 36, t("径向高差 (cm)", "Radial height (cm)"), 7.2, GREY, "center", angle=90)
    p.text(49, 61.7, t("距坑心的东向距离 (m)    竖向 ×6.82",
                       "East of centre (m)    Vertical scale ×6.82"), 7.35, GREY, "center")
    p.text(1.5, 68.3, t("M 在第一轨同地面坐标处模仿深坑 P 的亮度。",
                        "M matches P’s first-view brightness at equal ground locations."), 7.45)


def alarm(p, ex):
    t = p.tr
    p.title(94, 4, "b", "同貌平地的误报", "False alarm on the look-alike flat")
    p.text(94.2, 11, t("组 196    LS 反射    两种光照下 M 的模拟像素相同",
                       "Group 196    LS reflectance    Same M pixels in both settings"), 7.4, GREY)
    p.key(98, 17)
    p.text(181, 17, t("比值 > 1 才报告", "Report only above 1"), 7.35, PINK, "right", True)
    ax = p.ax(113.8, 21.5, 66.4, 31.7)
    ax.set(xlim=(.5, 1.15), ylim=(1.52, -.56), xticks=[.5, .6, .7, .8, .9, 1, 1.1], yticks=[])
    ax.spines["left"].set_visible(False)
    ax.axvspan(1, 1.15, color="#fae9dc")
    ax.axvline(1, color=PINK, lw=.85, ls=(0, (3, 2)))
    for i, m in enumerate((NATIVE, CONE)):
        s = [ex["cases"]["M_"+str(k)][m]["score_over_cut"] for k in (0, 1)]
        y = 21.5+31.7*(i+.56)/2.08
        p.text(111.1, y, p.name(m), 7.55, COL[m], "right", True)
        paired(ax, s, [i]*2, COL[m])
        for val in s:
            ax.text(val+.03*(val > 1), i-.29, f"{val:.3f}", va="center", ha="center", fontsize=7.5, color=COL[m])
        reports = [ex["cases"]["M_"+str(k)][m]["report_m"]*100 for k in (0, 1)]
        note = t("输出", "Report")
        ax.text(.79, i+.29, f"{note}   {reports[0]:.2f} → {reports[1]:.2f} cm",
                va="center", ha="center", fontsize=7.25, color=COL[m],
                family=["Arial", "Microsoft YaHei"] if p.zh else "Arial")
    p.text(147, 61.7, t("支持分数 / 各自阈值", "Support score / method threshold"), 7.35, GREY, "center")
    p.text(94.2, 68.3, t("双锥法唯一的平地误报，真深为零。", "The only dual-cone flat alarm. True depth is zero."), 7.45)


def matched(p, ex):
    t = p.tr
    p.title(1.5, 78, "c", "同组浅坑的深度报告", "Shallow pits in the same group")
    p.text(1.5, 85, t("组 196    LS 反射    绿色为命中区间",
                      "Group 196    LS reflectance    Green bands mark hits"), 7.4, GREY)
    p.key(21, 91)
    ax = p.ax(21.5, 96, 64.5, 38)
    ax.set(xlim=(0, 37), ylim=(4.65, -.95), xticks=range(0, 36, 5), yticks=[])
    ax.spines["left"].set_visible(False)
    for i, world in enumerate(("D10", "D20")):
        d = round(100*ex["cases"][world+"_0"]["truth_m"])
        y = i*3.
        ax.fill_between([d*.5, d*1.5], y-.85, y+1.55, color=BAND)
        ax.plot([d, d], [y-.85, y+1.55], lw=.7, color=GREEN, ls=":")
        p.text(1.7, 96+(y+.18)*38/5.6, f"{d} cm", 7.7, GREEN, bold=True)
        for j, m in enumerate((NATIVE, CONE)):
            row = y+j*.99
            z = [ex["cases"][world+"_"+str(b)][m]["report_m"]*100 for b in (0, 1)]
            paired(ax, z, [row]*2, COL[m])
            p.text(19.5, 96+(row+.95)*38/5.6, p.name(m), 7.3, COL[m], "right", True)
            for val in z:
                ax.text(val, row-.4, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=COL[m])
    p.text(54, 142.2, t("报告深度 (cm)", "Reported depth (cm)"), 7.35, GREY, "center")


def reverse(p, ex):
    t = p.tr
    p.title(94, 78, "d", "分数升高，深度却失准", "Higher support, less accurate depth")
    p.text(94.2, 85, t("组 176    幂律反射    真深 10 cm",
                      "Group 176    Power law    True depth 10 cm"), 7.4, GREY)
    p.key(96, 91)
    for x, name, m in [(145, t("原生法", "Native"), NATIVE), (166, t("双锥法", "Dual cone"), CONE)]:
        p.line(x-6, x-1, 91, COL[m], 1.1, "--" if m == CONE else "-")
        p.text(x, 91, name, 7.25, COL[m], bold=True)
    ax = p.ax(105.8, 96, 74.5, 38)
    ax.set(xlim=(.75, 3.85), ylim=(0, 16), xticks=[1, 1.5, 2, 2.5, 3, 3.5], yticks=[0, 5, 10, 15])
    ax.axhspan(5, 15, color=BAND)
    ax.axhline(10, color=GREEN, lw=.7, ls=":")
    ax.axvline(1, color=PINK, lw=.85, ls=(0, (3, 2)))
    for m in (NATIVE, CONE):
        points = ex[m]["points"]
        x = [z["score_over_cut"] for z in points]
        y = [z["report_m"]*100 for z in points]
        paired(ax, x, y, COL[m], m == CONE)
        for k in (0, 1):
            dx = (-.055 if m == NATIVE else .165) if not k else 0
            dy = (1.7 if m == NATIVE else 3.25) if not k else -1.65
            ax.text(x[k]+dx, y[k]+dy, f"{y[k]:.2f}", fontsize=7.5, color=COL[m], ha="center", va="center")
    ax.text(3.76, 13.35, t("命中 5–15 cm", "Hit  5–15 cm"), family=["Arial", "Microsoft YaHei"] if p.zh else "Arial",
            fontsize=7.3, color=GREEN, ha="right", va="center")
    p.text(95, 115, t("报告深度 (cm)", "Reported depth (cm)"), 7.25, GREY, "center", angle=90)
    p.text(143, 142.2, t("支持分数 / 各自阈值", "Support score / method threshold"), 7.35, GREY, "center")


def cases(p, data):
    ex = data["example"]
    need(all(data["reversal"][m]["hits"] == {"D10": [3, 2], "D20": [3, 4]} for m in (NATIVE, CONE)),
         "depth cancellation")
    terrain(p, ex)
    alarm(p, ex)
    matched(p, ex)
    reverse(p, data["reversal"])
    p.text(1.5, 149.7, p.tr("虚拟条件只将第二轨太阳方位转 85°。第 176 组两法的 10 cm 命中均由 3/4 降至 2/4，20 cm 均由 3/4 升至 4/4。",
                             "Only the second solar azimuth rotates by 85°. In group 176 both methods go from 3/4 to 2/4 hits at 10 cm and from 3/4 to 4/4 at 20 cm."), 7.5)


def reference(p, data, maxima):
    t = p.tr
    p.title(1.5, 4, "a", "原参照的深度门槛与命中区间", "Depth gate of the profile reference")
    p.text(1.6, 10.9, t("模拟平地    160 个校准组各取 16 个分数的最大值",
                        "Simulated flats    Maximum across 16 conditions per calibration group"), 7.25, GREY)
    cut = 100*data["thresholds"][REF]
    v = np.array(maxima)*100
    ax = p.ax(20.2, 16, 82, 32.9)
    ax.set(xlim=(0, 56), ylim=(-.4, 3.3), xticks=range(0, 56, 10), yticks=[])
    ax.spines["left"].set_visible(False)
    ax.axvspan(cut, 56, color="#fae9dc")
    ax.axvline(cut, color=PINK, lw=1, ls=(0, (3, 2)))
    ax.vlines(v, 2.05, 2.58, color=GREY, lw=.55, alpha=.72)
    ax.plot(cut, 2.315, "o", ms=5.1, mfc="white", mec=PINK, mew=1.15)
    ax.text(cut-.9, 3., f"{cut:.3f} cm", color=PINK, ha="right", va="center", size=7.6, weight="bold")
    p.text(19, 24.8, t("160 组", "160 groups"), 7.2, GREY, "right")
    for y, d in ((1.2, 10), (.23, 20)):
        ax.fill_between([d/2, 1.5*d], y-.32, y+.32, color=BAND, edgecolor=GREEN, lw=.55)
        ax.text(d, y, f"{d//2}–{3*d//2}", ha="center", va="center", fontsize=7.2, color=GREEN)
        p.text(19, 16+(3.3-y)*32.9/3.7, f"{d} cm", 7.5, GREEN, "right", True)
    p.text(94, 38, t("报告", "Report"), 7.4, PINK, "center", True)
    p.text(61.2, 57.1, t("原参照的绝对深度估计 (cm)", "Absolute profile estimate (cm)"), 7.35, GREY, "center")
    need(data["methods"][REF]["reported_miss"] == 4 and not data["methods"][REF]["after"],
         "reference reports")
    p.text(1.6, 63.1, t("原参照须严格超过第二大值。4 次触发均高估。",
                       "The gate requires a value above the second largest. All 4 reports overshoot."), 7.2)


def accounting(p, data):
    t = p.tr
    p.title(108, 4, "b", "两档浅坑合计", "Both shallow depths")
    p.text(108.3, 10.9, t("评估    128 组 × 16 个条件 = 2,048 个",
                          "Evaluation    128 groups × 16 conditions = 2,048"), 7.2, GREY)
    fields = [("before", "筛选前命中", "Hits before gate"), ("removed", "被拒绝的命中", "Hits removed"),
              ("after", "筛选后命中", "Hits after gate"), ("rejected", "拒绝", "Rejected"),
              ("reported_miss", "报告未命中", "Reported miss"), ("false_groups", "误报组", "Flat alarms")]
    for j, (f, cn, en) in enumerate(fields):
        p.text(108.3, 23.8+j*6.35, t(cn, en), 7.35, INK, bold=f == "after")
    for m, x in zip((REF, NATIVE, CONE), (145, 160, 181)):
        p.text(x, 17.6, p.name(m), 7.35, COL[m], "right", True)
        r = data["methods"][m]
        for j, (f, cn, en) in enumerate(fields):
            v = str(r["before"]-r["after"]) if f == "removed" else str(r[f])
            if f == "false_groups":
                v += "/128"
            p.text(x, 23.8+j*6.35, v, 7.6, COL[m], "right", f == "after")
    for y in (20.3, 33, 39.65, 52.35):
        p.line(108, 181, y)
    p.text(108.3, 63.1, t("误报按出现至少一次平地触发的组计。",
                          "Flat alarms count groups with any false report."), 7.25)


def paired_groups(p, data, rows):
    t = p.tr
    p.title(1.5, 72.1, "c", "同组改变第二轨太阳方位", "Changing the second solar azimuth within groups")
    p.key(138.6, 72.1)
    for j, m in enumerate((NATIVE, CONE)):
        color = COL[m]
        y = 85 + 40.3*j
        r = data["methods"][m]
        a, b = (z["hit"] for z in r["by_turn"])
        p.text(1.6, y-6, p.name(m), 8.2, color, bold=True)
        changes = r["paired_groups"]
        p.text(24, y-6, f"{a}/1024 → {b}/1024", 7.8, color, bold=True)
        n, same = changes["higher"], changes["same"]
        label = (f"{n} 组增加，{same} 组不变" if p.zh else f"{n} groups improve, {same} tie")
        p.text(181, y-6, label, 7.5, INK, "right")
        ax = p.ax(12.6, y, 168, 30)
        ax.set(xlim=(0, 129), ylim=(-.45, 8.45), yticks=range(0, 9, 2))
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.48)
        p.text(2, y+15, t("命中数 / 8", "Hits out of 8"), 7.3, GREY, "center", angle=90)
        x = np.array([z["column"] for z in rows])
        lo, hi = (np.array([z[m+"_"+f] for z in rows]) for f in ("nominal", "virtual"))
        need((lo <= hi).all() and (lo == hi).sum() == same, "group transitions")
        for z in rows:
            if z["group"] in (196, 176):
                rank = z["column"]
                ax.axvspan(rank-.49, rank+.49, fc="#f8d7a9", zorder=0)
                ax.text(rank, 8.96, str(z["group"]), color=PINK, fontsize=6.8, va="center",
                        ha="center", weight="bold", clip_on=False)
        # Reserve a narrow horizontal lane for each paired group. Mark ties separately.
        equal = hi == lo
        ax.vlines(x[~equal], lo[~equal], hi[~equal], lw=.57, colors=color)
        ax.plot(x[~equal], lo[~equal], "o", mec=color, mfc="white", mew=.7, ms=2.65)
        ax.plot(x[~equal], hi[~equal], "D", mec=color, mfc=color, mew=.38, ms=2.23)
        ax.plot(x[equal], lo[equal], "s", mec=INK, mfc="white", mew=.72, ms=2.65)
    p.text(96, 160.3, t("同列为同一组，按两法名义命中数之和排序。方框表示持平，底色标出例组。",
                        "Each column pairs one group, ordered by combined nominal hits. Squares mark ties. Shading marks the two examples."),
           7.25, GREY, "center")


def contrast(p, data, rows):
    t = p.tr
    p.title(1.5, 169, "d", "组内命中数差值（原生法 − 双锥法）", "Native minus dual-cone hits per group")
    p.text(181, 169, t("描述性对照    每组 16 项", "Descriptive comparison    16 conditions per group"),
           7.35, GREY, "right")
    ax = p.ax(6.8, 174.4, 90.2, 17.5)
    ax.set(xlim=(-3.52, 3.52), ylim=(-.5, 10.6), xticks=range(-3, 4), yticks=[])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    delta = [sum(r[NATIVE+"_"+u]-r[CONE+"_"+u] for u in ("nominal", "virtual")) for r in rows]
    need(min(delta) == -3 and max(delta) == 3, "difference range")
    for x in range(-3, 4):
        n = delta.count(x)
        num = np.arange(n)
        color = GOLD if x < 0 else BLUE if x > 0 else GREY
        width = np.minimum(7, n-7*(num//7))
        ax.plot(x+(num%7-(width-1)/2)*.105, num//7, "o", color=color, ms=2.65, mew=0)
        ax.text(x, 10, str(n), color=color, weight="bold", ha="center", va="center", size=7.45)
    p.text(51.9, 201, t("命中数差值    每点一组", "Difference in hits    One dot per group"),
           7.3, GREY, "center")
    s = data["native_vs_cone"]
    p.text(105.5, 178, t("原生法", "Native"), 8, BLUE, bold=True)
    p.text(181, 178, t(f"{s['wins']} 胜    {s['ties']} 平    {s['losses']} 负",
                       f"{s['wins']} wins    {s['ties']} ties    {s['losses']} losses"), 7.8, INK, "right", True)
    a, b = [data["methods"][m]["after"]/2048 for m in (NATIVE, CONE)]
    n = -s["net_conditions"]
    need(a < b < .75, "comparison")
    p.text(105.5, 184.6, t(f"命中率    {a:.2%} 对 {b:.2%}", f"Hit rate    {a:.2%} vs {b:.2%}"), 7.8)
    p.text(105.5, 191.2, t(f"全部条件少命中 {n} 次。", f"{n} fewer hits across all conditions."), 7.5)
    p.text(105.5, 197.8, t("两法命中率均低于 75%。",
                          "Both rates are below 75%."), 7.45, GREY)


def batch(p, data, rows, maxima):
    reference(p, data, maxima)
    accounting(p, data)
    paired_groups(p, data, rows)
    contrast(p, data, rows)


def render(page, name, lang):
    fig = page.fig
    fig.canvas.draw()
    boxes = []
    for obj in fig.findobj(Text):
        if not obj.get_visible() or not obj.get_text().strip():
            continue
        box, label = obj.get_window_extent(fig.canvas.get_renderer()), obj.get_text()
        need(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), "outside "+label)
        for old, rect in boxes:
            need(not box.overlaps(rect), f"overlap {old} / {label}")
        boxes.append((label, box))
    print(name, lang, "text boxes checked", len(boxes))
    output = {}
    for ext in (("svg", "png") if lang == "zh" else ("svg", "pdf")):
        buf = BytesIO()
        meta = {"Date": None} if ext == "svg" else {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(buf, format=ext, metadata=meta)
        raw = buf.getvalue()
        if ext == "svg":
            raw = b"\n".join(s.rstrip() for s in raw.splitlines()) + b"\n"
            need(b"<image" not in raw, "unexpected raster")
        output[f"{name}-{lang}.{ext}"] = raw
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without replacing deliverables")
    args = parser.parse_args()
    data, rows, maxima = derive()
    table = StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output = {"groups.csv": table.getvalue().encode(),
              "source.json": (json.dumps(data, indent=2, allow_nan=False)+"\n").encode()}
    for lang in ("en", "zh"):
        p = Page(154, lang)
        cases(p, data)
        output.update(render(p, "cases", lang))
        p = Page(205, lang)
        batch(p, data, rows, maxima)
        output.update(render(p, "batch", lang))
    for name, raw in output.items():
        path = HERE/name
        if args.check:
            if name.endswith(".pdf") and not path.exists():
                continue
            old = path.read_bytes()
            need(raw == (old.replace(b"\r\n", b"\n") if name.endswith(".svg") else old), "differs "+name)
        else:
            path.write_bytes(raw)
        print("checked" if args.check else "wrote", name, len(raw))


if __name__ == "__main__":
    main()
