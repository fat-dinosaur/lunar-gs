"""Draw the four matched development trajectories using only the recorded CSV."""
import csv
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
LINES = (("flat", "平面起步", "#994220", "0"),
         ("plant", "真高程起步", "#385191", "0"),
         ("plant0", "真高程，关平滑", "#385191", "7 4"),
         ("pair", "平面，加入配对", "#007768", "0"))


def main():
    curves = defaultdict(list)
    with (HERE / "steps.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["kind"] != "plane" and r["arm"] in {style[0] for style in LINES}:
                curve = curves[r["kind"], r["seed"], r["arm"]]
                if not curve:
                    curve.append(float(r["arm"].startswith("plant")))
                curve.append(curve[-1] + float(r["dbeta"]))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 544" role="img">',
           '<title>两种成像、两种开发纹理下的形态系数 β 随优化步数变化</title>',
           '<rect width="920" height="544" fill="#fff"/>',
           '<g font-family="sans-serif" font-size="14" fill="#20303c">',
           '<text x="19" y="25" font-size="17" font-weight="bold">形态系数 β</text>']
    for i, (_, name, color, dash) in enumerate(LINES):
        x = 165 + 183*i
        svg.append(f'<path d="M{x} 20 h30" stroke="{color}" stroke-width="2.6" '
                   f'stroke-dasharray="{dash}"/><text x="{x+37}" y="25">{name}</text>')
    for row, (kind, title) in enumerate((("independent", "独立渲染"), ("self", "高斯自生成"))):
        for col, seed in enumerate(("3", "9")):
            x, y = 60 + 452*col, 79 + 234*row
            svg.append(f'<text x="{x}" y="{y-17}" font-weight="bold">{title} · 纹理 {seed}</text>')
            for v in (1, .5, 0, -.25):
                sy = y + 136 * (1-v)
                color = "#9fafbd" if v in (0, 1) else "#e0e6ed"
                svg.append(f'<path d="M{x} {sy} h374" stroke="{color}"/>'
                           f'<text x="{x-8}" y="{sy+5}" text-anchor="end">{v}</text>')
            for k in (0, 25, 50, 75, 100):
                sx = x + 3.74*k
                svg.append(f'<text x="{sx}" y="{y+190}" text-anchor="middle">{k}</text>')
            for arm, _, color, dash in LINES:
                series = curves[kind, seed, arm]
                assert len(series) == 101 and min(series) > -.25 and max(series) < 1.08
                pts = " ".join(f"{x+3.74*k:.1f},{y+136*(1-v):.1f}" for k, v in enumerate(series))
                svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                           f'stroke-dasharray="{dash}" stroke-width="2.4"/>')
    svg.append('<text x="460" y="533" text-anchor="middle">Adam 更新步数</text></g></svg>')
    data = "\n".join(svg) + "\n"
    ET.fromstring(data)
    (HERE / "trajectory.svg").write_text(data, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
