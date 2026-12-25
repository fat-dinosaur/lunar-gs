"""Draw the geometry and selected equal-cost comparison as a standalone SVG."""
import csv
from io import StringIO
import math


def render(files):
    def read(name):
        return list(csv.DictReader(StringIO(files[name])))
    orbit = [a for a in read("orbits.csv") if a["sample"] == "3-4"]
    plans = {a["name"]: a for a in read("plans.csv")}
    choice = plans["six_4_expanded"]
    opt = next(r for r in read("optima.csv") if r["name"] == choice["name"])
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 748" width="1120" height="748">',
           '<title>公开轨道方向和固定回波预算下的合成设计</title>',
           '<rect width="1120" height="748" fill="#f9fafb"/>',
           '<g font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif">']
    ink, gray, teal, rust = "#142d47", "#425974", "#00796e", "#b85d1c"

    def text(x, y, words, size=15, anchor="start", fill=ink, weight=400):
        out.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>')

    def line(x, y, a, b, color, width=1):
        out.append(f'<path d="M{x:.3f} {y:.3f} L{a:.3f} {b:.3f}" stroke-width="{width}" stroke="{color}"/>')

    def dot(x, y, r, color, fill=None):
        out.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r}" stroke="{color}" '
                   f'stroke-width="1.5" fill="{fill or color}"/>')

    text(38, 41, "相近的轨道轴向，不能替代同一地点的多方向观测", 25, weight=600)
    text(38, 72, "左侧是已开放的水平几何，右侧和下图是同一假想地点的条件设计。角度均指基线轴向，北起顺时针。", 16, fill=gray)
    text(38, 118, "A   八轨 3↔4 轴向（放大）", 19, weight=600)
    text(607, 118, "B   假想交叉观测，基准加四轮", 19, weight=600)
    for u in [18.25, 18.5, 18.75, 19., 19.25]:
        x = 116+(u-18.25)*398
        line(x, 135, x, 334, "#d6dee9")
        text(x, 354, f"{u:.2f}°", 13, "middle", gray)
    for i, row in enumerate(orbit):
        y = 148+i*25
        a = float(row["axis_deg"])
        text(82, y+5, row["orbit"], 14, "end", gray)
        dot(116+(a-18.25)*398, y, 4.2, rust)
    text(38, 388, "219 个地点中，同一地点拥有多轨覆盖的数量为 0。", 15, fill=gray)
    x, y = 820, 239
    dot(x, y, 83, "#c6d6df", "none")
    line(x, y-85, x, y+85, "#c6d6df")
    line(x-86, y, x+86, y, "#c6d6df")
    for i, code in enumerate(choice["layout"].split()):
        a = float(code.split("@")[1].split(":")[0])
        u, v = math.sin(math.radians(a)), -math.cos(math.radians(a))
        color = ink if i == 0 else teal
        line(x-83*u, y-83*v, x+83*u, y+83*v, color, 2.8)
        text(x+106*u+3, y+106*v+5, f"{a:.2f}°", 14, "start", color, 600)
    text(607, 388, "深蓝为基准，绿色为追加轮。图示没有轨道可达性承诺。", 15, fill=gray)
    line(38, 410, 1082, 410, "#c0ced9")
    text(38, 445, "C   同为追加 12 帧、保留 24 个回波，连续频带的最坏增益仍相差很大", 19, weight=600)
    text(38, 473, "区间左端是方案下界，右端是已找到的弱点。下界为零仅表示未证出正下界。", 15, fill=gray)
    left, scale = 197, 40000.
    for tick in [0., .004, .008, .012, .016]:
        x = left+scale*tick
        line(x, 490, x, 640, "#d4dde6")
        text(x, 659, f"{tick:.3f}", 14, "middle", gray)
    for i, (key, label) in enumerate([("copy","原样重复"), ("restricted","受限方向候选"),
                                       ("even","方位均分对照"), ("expanded","交叉目录候选")]):
        y = 509+i*38
        row = plans["six_4_"+key]
        a, b = float(row["floor"]), float(row["feasible"])
        text(171, y+5, label, 15, "end")
        color = teal if i == 3 else gray
        line(left+scale*a, y, left+scale*b, y, color, 5.)
        dot(left+scale*a, y, 4., color, "#f9fafb")
        dot(left+scale*b, y, 4., color)
        text(883, y+5, f"[{a:.5f}, {b:.5f}]", 15, fill=color)
    bound = float(opt["upper"])
    text(38, 699, f"整个交叉目录的最优值上界约为 {bound:.5f}。预设 0.05 和 0.10 两条线均在图外。", 16, fill=rust)
    text(38, 728, "连续波长 12–64 m，共同圆盘直径 4–8 m。每轮分别允许最不利相位和未知通道常量。", 14, fill=gray)
    return "\n".join(out+["</g></svg>"])+"\n"
