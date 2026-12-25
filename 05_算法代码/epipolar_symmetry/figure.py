"""Compact SVG from the sealed measurements, with every eligible observation."""
import argparse
import math
from xml.etree import ElementTree as et

from analyze import DIRS, HERE, PERIODS, complete, mm, read, subset, verify


def draw():
    verify()
    rows = read()
    svg = et.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1160 550",
                     width="1160", height="550")
    et.SubElement(svg, "title").text = "视差方向与纹理周期对中心去均值高度标准差的影响"
    et.SubElement(svg, "rect", width="1160", height="550", fill="white")
    dark, muted, rule, navy, red = "#162d43", "#456079", "#d7e2eb", "#176683", "#b84624"
    palette = (navy, "#5b92bb", "#6e4080", "#4f8379", red, "#bd7419")

    def text(x, y, content, size=15, color=dark, anchor="start", weight=400):
        et.SubElement(svg, "text", x=str(x), y=str(y), fill=color,
                      **{"font-family": "Microsoft YaHei,Noto Sans CJK SC,sans-serif",
                         "font-size": str(size), "font-weight": str(weight),
                         "text-anchor": anchor}).text = str(content)

    def line(x1, y1, x2, y2, color, dash="none"):
        et.SubElement(svg, "line", x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2),
                      stroke=color, **{"stroke-dasharray": dash})

    text(35, 42, "无沿视差纹理时的合成平面更新", 25, dark, weight=700)
    text(35, 73, "原始前向求解器 · 40 步 · 格距 2 m · 共同成像 σ = 0.6 px · 中心 24 × 24 格去均值标准差（mm）", 16, muted)
    for j, name in enumerate(DIRS):
        x = 48+132*j
        et.SubElement(svg, "circle", cx=str(x), cy="107", r="5", fill=palette[j])
        text(x+11, 112, ("0°", "90°", "45°", "26.57°", "E007", "E008")[j])
    line(864, 107, 902, 107, red, "5,4")
    text(911, 112, "1 mm 判据", 15, red)

    def panel(left, width, keys, groups, title, xlabel):
        text(left, 156, title, 18, weight=700)
        top, bottom = 182, 418
        ymax = max(1.1, max(mm(r) for g in groups for r in g if complete(r)))
        exponent = 10**math.floor(math.log10(ymax/4))
        step = next(v*exponent for v in (1, 2, 2.5, 5, 10) if 4*v*exponent >= ymax)
        def py(v):
            return bottom-(bottom-top)*v/(4*step)
        for i in range(5):
            y = py(i*step)
            line(left, y, left+width, y, rule)
            text(left-10, y+5, f"{i*step:g}", 13, muted, "end")
        line(left, py(1), left+width, py(1), red, "5,4")
        stride = width/len(keys)
        for col, (label, group) in enumerate(zip(keys, groups)):
            x = left+(col+.5)*stride
            text(x, bottom+24, label, 14, dark, "middle")
            for r in group:
                if not complete(r):
                    continue
                j, phase = DIRS.index(r["axis"]), int(r["phase"])
                offset = (phase-1.5)*.19 if len(keys) == 6 else (j-2.5)*.127+(phase-1)*.029
                circ = et.SubElement(svg, "circle", cx=f"{x+stride*offset:.2f}", cy=f"{py(mm(r)):.2f}",
                                     r="4.4" if len(keys) == 6 else "2.9", fill=palette[j], opacity=".85")
                et.SubElement(circ, "title").text = f"{r['id']}  {r['axis']}  φ{phase}  {mm(r):.4f} mm"
        text(left+width/2, 475, xlabel, 15, muted, "middle")

    panel(69, 388, DIRS, [subset(rows, family="main", axis=a) for a in DIRS],
          "A    三波叠加，每方向四组相位", "视差方向")
    panel(548, 580, PERIODS, [subset(rows, family="period", period=p) for p in PERIODS],
          "B    单频，每周期六个方向、三种相位", "周期（px，按类别等距）")
    missing = sum(not complete(r) for r in subset(rows, family="period"))
    text(35, 526, f"两图纵轴刻度独立。点的横向错开仅为减少遮挡。B 中 {missing} / 198 组中心覆盖不完整，未画为零。", 15, muted)
    return et.tostring(svg, encoding="unicode")+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--create", action="store_true")
    a = p.parse_args()
    path = HERE/"symmetry.svg"
    if a.create:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(draw())
    elif path.read_text(encoding="utf-8") != draw():
        raise ValueError("plot mismatch")
    print("Figure", "created" if a.create else "verified")
