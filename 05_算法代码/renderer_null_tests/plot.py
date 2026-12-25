"""Vector plots from profiles.csv only. All coordinates are in screen pixels."""
import csv
from pathlib import Path
from xml.etree import ElementTree as xml
import sys

HERE = Path(__file__).resolve().parent
blue, orange, ink, muted = "#125994", "#ad4718", "#162939", "#486173"


def plot():
    with (HERE/"profiles.csv").open(encoding="ascii") as f:
        values = {(r["case"], int(r["y"])): float(r["mean_delta_m"])*1000
                  for r in csv.DictReader(f) if r["method"] == "forward"}
    root = xml.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1120 494",
                       width="1120", height="494")
    xml.SubElement(root, "title").text = "零初值合成平面上的伪起伏"
    xml.SubElement(root, "rect", width="1120", height="494", fill="#fff")
    def label(x, y, text, size=16, color=ink, align="start", bold=False):
        style = {"font-family": "Microsoft YaHei, Noto Sans CJK SC, sans-serif",
                 "font-size": str(size), "text-anchor": align, "font-weight": "bold" if bold else "normal"}
        xml.SubElement(root, "text", x=str(x), y=str(y), fill=color, **style).text = str(text)
    def line(x, y, u, v, color, width=1, dash="none"):
        xml.SubElement(root, "line", x1=str(x), y1=str(y), x2=str(u), y2=str(v), stroke=color,
                       **{"stroke-width": str(width), "stroke-dasharray": dash})
    label(40, 38, "真平面上的逐行高度更新", 25, bold=True)
    label(40, 69, "两景仅有水平视差，纹理只随行变化。每点是中心 24 列的均值，横轴为零基行号。", 17, muted)
    for left, title, curves in [
        (78, "A   纹理下移一行，伪起伏反相", [("C12", "原纹理"), ("C14", "下移一行")]),
        (622, "B   多频纹理，共同模糊减弱伪起伏", [("C19", "无成像模糊"), ("C04", "两景共同模糊")]),
    ]:
        label(left-12, 112, title, 19, bold=True)
        for j, (_, name) in enumerate(curves):
            x = left+207*j
            line(x, 139, x+30, 139, (blue, orange)[j], 3, ("none", "6,3")[j])
            label(x+38, 145, name, 16)
        right = left+435
        for tick in range(-20, 21, 10):
            h = 277-4.35*tick
            line(left, h, right, h, "#8395a2" if not tick else "#e1e8ec")
            label(left-10, h+5, tick, 14, muted, "end")
        label(left-12, 171, "mm", 14, muted, "end")
        for y in range(12, 36):
            if y % 4 == 0 or y == 35:
                label(left+(y-12)*435/23, 413, y, 14, muted, "middle")
        for j, (case, _) in enumerate(curves):
            points = [(left+(y-12)*435/23, 277-4.35*values[case, y]) for y in range(12, 36)]
            color = (blue, orange)[j]
            xml.SubElement(root, "polyline", points=" ".join(f"{x:.2f},{y:.2f}" for x, y in points),
                           stroke=color, fill="none", **{"stroke-width": "2.2", "stroke-dasharray": ("none", "6,3")[j]})
            for x, y in points:
                xml.SubElement(root, "circle", cx=f"{x:.2f}", cy=f"{y:.2f}", r="3", fill=color)
    line(40, 436, 1080, 436, "#c9d4dc")
    label(40, 469, "2 m/格 · 泼溅核 σ = 0.6 px · 40 步 · 无边界遮盖 · 真值、初值和纯正则结果均为 0 mm", 16, muted)
    return xml.tostring(root, encoding="utf-8")+b"\n"


if __name__ == "__main__":
    path = HERE/"profiles.svg"
    if sys.argv[1:] == ["--create"]:
        with path.open("xb") as f:
            f.write(plot())
    elif path.read_bytes() != plot():
        raise SystemExit("plot differs")
    else:
        print("Profiles verified")
