"""Descriptive visualization of the locked renderer contrasts, no model execution."""
import csv
import itertools
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
COLS = ("L", "J", "P", "M", "F", "MAE", "B")


def color(value):
    base = (246, 248, 250)
    end = (141, 202, 205) if value > 0 else (242, 164, 131)
    f = min(1., abs(value)/.05)**.65
    return "#" + "".join(f"{round(lo+(hi-lo)*f):02x}" for lo, hi in zip(base, end, strict=True))


def main():
    with (HERE/"effects.csv").open(encoding="utf-8", newline="") as f:
        data = {(int(r["seed"]), r["effect"]): r for r in csv.DictReader(f) if int(r["step"]) == 100}
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 482" role="img">',
             '<title>第 100 步反查减泼溅的配对差，按母地形与开关分层</title>',
             '<rect width="1220" height="482" fill="white"/>',
             '<g font-family="sans-serif" fill="#152d41" font-size="15">',
             '<text x="24" y="28" font-size="20" font-weight="bold">只换渲染器后的差值　·　反查减泼溅，单位 m</text>',
             '<text x="24" y="53">T 为残差增益，A 为扫描锚，H 为二阶代价。1 表示开。W、Q 固定为 1。每行取八条件均值。</text>']
    for panel, seed in enumerate((3, 9)):
        x = 24 + 602*panel
        lines.append(f'<text x="{x}" y="87" font-weight="bold">地形 {seed}</text>')
        lines.append(f'<text x="{x+32}" y="115" text-anchor="middle">T A H</text>')
        for j, field in enumerate(COLS):
            lines.append(f'<text x="{x+111+70*j}" y="115" text-anchor="middle">{field}</text>')
        for i, (t, a, h) in enumerate(itertools.product((0, 1), repeat=3)):
            row = data[seed, f"R_T{t}A{a}H{h}"]
            y = 127+32*i
            lines.append(f'<text x="{x+32}" y="{y+20}" text-anchor="middle">{t} {a} {h}</text>')
            for j, field in enumerate(COLS):
                v = float(row[field])
                value = f"{v:+.3f}" if abs(v) >= .0005 else "·"
                left = x+77+70*j
                lines.append(f'<rect x="{left}" y="{y}" width="68" height="30" fill="{color(v)}"/>')
                lines.append(f'<text x="{left+34}" y="{y+20}" font-size="14" '
                             f'text-anchor="middle">{value}</text>')
            if (t, a, h) == (1, 0, 1):
                lines.append(f'<rect x="{x}" y="{y-1}" width="568" height="32" '
                             'fill="none" stroke="#183755" stroke-width="1.5"/>')
    lines.extend(['<rect x="24" y="404" width="18" height="15" fill="#8dcacd"/>',
                  '<text x="52" y="417">正值，泼溅较小</text>',
                  '<rect x="220" y="404" width="18" height="15" fill="#f2a483"/>',
                  '<text x="248" y="417">负值，反查较小</text>',
                  '<text x="460" y="417">边框标出默认组合。绝对差 ≥ 0.05 m 时颜色饱和，· 表示绝对差小于 0.0005 m。</text>',
                  '<text x="24" y="451">L 为配对误差，J 为三个世界的平均绝对高差误差。P、M、F 为分世界绝对高差误差。B 为相消量，仅供诊断。</text>',
                  '</g></svg>'])
    svg = "\n".join(lines)+"\n"
    assert len(ET.fromstring(svg).findall(".//{*}rect")) == 2*8*7+5
    (HERE/"effects.svg").write_text(svg, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
