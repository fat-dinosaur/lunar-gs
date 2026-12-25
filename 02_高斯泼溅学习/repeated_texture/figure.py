"""Vector figure of exact synthetic ambiguity sets. No training/test inputs."""

from camera import HERE, np
import json, sys
from xml.etree import ElementTree as ET


def figure():
    D = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    details = D["probe"]["exact"]
    labels = [
        ("diagonal", "01   单一斜向频率", "6 条连续解线"),
        ("two", "02   两个正交频率", "6 个离散解"),
        ("three", "03   再加独立周期", "1 个解"),
    ]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 438" width="1120" height="438">',
        "<title>RT01 合成双目中无噪声高度和行偏的精确相容集合</title>",
        '<rect width="1120" height="438" fill="#fafbfc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#172e43">',
    ]

    def text(x, y, value, size=14, anchor="start", extra=""):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" {extra}>{value}</text>'
        )

    def line(x, y, u, v, col="#d8dfe7", w=1):
        out.append(f'<path d="M{x:.2f},{y:.2f} L{u:.2f},{v:.2f}" stroke="{col}" stroke-width="{w}"/>')

    text(28, 35, "重复纹理如何限制高度判别", 23, extra='font-weight="bold"')
    text(1092, 33, "E007 探针的局部几何  /  人造周期纹理  /  无噪声", 14, "end")
    for i, (k, label, summary) in enumerate(labels):
        X = 60 + 365 * i
        x = lambda h: X + 300 * (h + 80) / 160
        y = lambda b: 312 - 200 * (b + 2) / 4
        text(X, 76, label, 17, extra='font-weight="bold"')
        text(X + 300, 97, summary, 14, "end", 'fill="#136c70"')
        for p in [-80, -40, 0, 40, 80]:
            line(x(p), 112, x(p), 312)
            text(x(p), 334, p, 13, "middle")
        for p in [-2, -1, 0, 1, 2]:
            line(X, y(p), X + 300, y(p))
            text(X - 10, y(p) + 4, p, 13, "end")
        text(X + 150, 361, "相对高度 h（m）", 14, "middle")
        r = details[k]
        for n, lo, hi in zip(r["integers"], r["lower"], r["upper"]):
            if k == "diagonal":
                a, b = r["M"][0]
                f = lambda h: (r["phases"][0] + n[0] - a * h) / b
                line(x(lo[0]), y(f(lo[0])), x(hi[0]), y(f(hi[0])), "#087c80", 2.8)
            else:
                out.append(
                    f'<circle cx="{x(lo[0]):.2f}" cy="{y(lo[1]):.2f}" r="4.9" fill="#087c80"/>'
                )
        h, b = D["theta"]
        out.append(
            f'<circle cx="{x(h):.2f}" cy="{y(b):.2f}" r="9" stroke="#cf542a" stroke-width="2.5" fill="none"/>'
        )
    text(16, 212, "行偏 b（行）", 14, "middle", 'transform="rotate(-90 16 212)"')
    line(28, 379, 1092, 379)
    text(
        30,
        411,
        "青色表示所有相容解，橙圈标出构造真值 (17.4 m, 0.37 行)。左图与中图使用不同纹理，右图在中图基础上加入第三个频率。",
        14,
    )
    out.append("</g></svg>")
    src = "\n".join(out) + "\n"
    ET.fromstring(src)
    return src


if __name__ == "__main__":
    f = HERE / "branches.svg"
    if sys.argv[1:] == ["--save"]:
        f.write_text(figure(), encoding="utf8", newline="\n")
    else:
        assert not sys.argv[1:] and f.read_text(encoding="utf8") == figure()
