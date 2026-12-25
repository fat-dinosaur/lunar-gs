"""只画主检验的端点留出误差。两类候选有重叠，分别估计平移。"""
import argparse
import csv
from pathlib import Path

from evaluate import HERE, OUTPUT


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot(src, out):
    obs = {(r["cohort"], r["target"], r["track"]): float(r["sample0"]) for r in csv_rows(src)}
    data = csv_rows(out/"points.csv")
    canvas = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 602" role="img">',
              '<title>两幅 2013 年目标图原始像面上的端点误差分布</title>',
              '<rect width="1080" height="602" fill="#fff"/>',
              '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#1b3549">']

    def label(x, y, text, size=15, align="start", weight=400):
        canvas.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{align}" '
                      f'font-weight="{weight}">{text}</text>')

    def sx(sample):
        return 92 + 938*sample/5064

    def dot(x, y, four):
        color = "#c64a26" if four else "#147d83"
        radius = 5.6 if four else 3.5
        canvas.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" '
                      'stroke="white" stroke-width="0.85" opacity="0.93"/>')

    label(40, 39, "只用中段估计平移，检查两端能否对齐", 25, weight=700)
    label(40, 69, "纵轴为二维残差（px），虚线标出 1 px。两类候选分别拟合，部分轨迹相同。", 15)
    dot(763, 39, True)
    label(776, 44, "四视图")
    dot(894, 39, False)
    label(906, 44, "三视图闭环")
    for panel, target in enumerate(sorted({r["target"] for r in data})):
        floor = 274+216*panel
        label(40, floor-165, target, 17, weight=700)
        canvas.append(f'<rect x="{sx(2048):.1f}" y="{floor-147}" width="{sx(3328)-sx(2048):.1f}" '
                      'height="147" fill="#edf1f4"/>')
        for y in range(4):
            level = floor-49*y
            label(75, level+5, str(y), 14, "end")
            style = 'stroke="#587386" stroke-dasharray="6,5"' if y == 1 else 'stroke="#d1dce2"'
            canvas.append(f'<path d="M92 {level} H1030" {style}/>')
        for mark in (2048, 2112, 3264, 3328):
            canvas.append(f'<path d="M{sx(mark):.2f} {floor} v-147" stroke="#b7c8d2"/>')
        label(sx(2688), floor-83, "训练区与边界缓冲", 15, "middle")
        for kind in ("triangle", "four"):
            for row in data:
                if row["cohort"] == kind and row["target"] == target and row["end_shift"]:
                    x = sx(obs[kind, target, row["track"]])
                    y = floor-49*float(row["end_shift"])
                    dot(x, y, kind == "four")
                    if kind == "four" and row["track"] == "10":
                        label(x-10, y-9, "10 号", 14, "end", 700)
    for tick in (0, 1024, 2048, 3328, 4096, 5063):
        label(sx(tick), 516, str(tick), 14, "middle")
    label(561, 550, "第一幅 2011 右景 M150361817RC 的原始列号（零基）", 16, "middle")
    label(561, 581, "留出区内全部候选均计入统计。空白位置表示缺少可用样本。", 14, "middle")
    canvas.append("</g></svg>")
    (out/"endpoints.svg").write_text("\n".join(canvas)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"observations.csv")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plot(args.input, args.out)
