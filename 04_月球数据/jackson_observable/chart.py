"""Draw directly from the exported numerical tables and synthetic coefficients."""
from layout import HERE, load, np, lattice, N, csv
from packet import basis
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
import json
import math

INK, MUTED, GRID, PAPER = "#142e41", "#435e70", "#c8d5dc", "#ffffff"
TEAL, ORANGE, DASH = "#007970", "#ba4c21", "#915088"
SCALE = 2
COLORS = {"E008": ORANGE, "E014": TEAL}


def read(name):
    with (HERE/(name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size*SCALE)


def scale(a):
    return tuple(round(v*SCALE) for v in a)


class Page:
    def __init__(self, h, title, subtitle):
        self.im = Image.new("RGB", scale((1400, h)), PAPER)
        self.d = ImageDraw.Draw(self.im)
        self.t(52, 44, title, 32, INK, True)
        self.t(52, 91, subtitle, 19, MUTED)
        self.line([(52, 125), (1348, 125)], GRID, 1)

    def save(self, name):
        self.im.resize((1400, self.im.height//SCALE), Image.Resampling.LANCZOS).save(HERE/name)

    def t(self, x, y, s, size=17, color=INK, bold=False, anchor="lm"):
        self.d.text(scale((x, y)), str(s), font=font(size, bold), anchor=anchor, fill=color)

    def line(self, pts, color, width=2):
        self.d.line([scale(pt) for pt in pts], fill=color, width=round(SCALE*width), joint="curve")

    def dot(self, x, y, color, radius=3):
        self.d.ellipse(scale((x-radius, y-radius, x+radius, y+radius)), fill=color)

    def dash(self, x, y, x2):
        for i in range(int(x), int(x2)-7, 12):
            self.line([(i, y), (i+7, y)], DASH, 1.5)

    def axis(self, left, top, title, label, xs, ys, logx=False, logy=False, mark=False):
        self.t(left-44, top-52, title, 21, INK, True)
        width, height = 559, 232
        def unit(v, ticks, log):
            f = math.log if log else float
            return (f(v)-f(ticks[0]))/(f(ticks[-1])-f(ticks[0]))
        def project(x, y):
            return left+width*unit(x, xs, logx), top+height*(1-unit(y, ys, logy))
        for y in ys:
            py = project(xs[0], y)[1]
            self.t(left-12, py, f"{y:g}", 15, MUTED, anchor="rm")
            self.line([(left, py), (left+width, py)], GRID, 1)
        for x in xs:
            px = project(x, ys[0])[0]
            self.t(px, top+height+22, f"{x:g}", 15, MUTED, anchor="mm")
            self.line([(px, top), (px, top+height)], GRID, .7)
        self.t(left+width/2, top+height+54, label, 17, MUTED, anchor="mm")
        if mark:
            self.dash(left, project(xs[0], .1)[1], left+width)
        return project


def response():
    p = Page(970, "同帧差分能看见哪些变化？", "方位角指波矢方向，从正北顺时针量取。增益为按原权重计算的边差 RMS 与单位试波峰幅之比。")
    for i, (st, c) in enumerate(COLORS.items()):
        x = 957+i*113
        p.line([(x, 50), (x+28, 50)], c, 4)
        p.t(x+37, 50, st, 18, c, True)
    p.dash(1190, 50, 1228)
    p.t(1234, 50, "0.10 参考线", 17, DASH)
    a = p.axis(100, 213, "A    24 m 单波   |   分轨消去通道与坡度后的相位最小增益",
               "波矢方位角（°）", list(range(0, 181, 30)), [0, .25, .5, .75, 1, 1.25], mark=True)
    b = p.axis(783, 213, "B    同相单波   |   分轨消去通道与坡度后的最弱增益",
               "波长（m，对数轴）", [2, 4, 8, 12, 16, 24, 32, 64, 128], [.001, .01, .1, 1], True, True, True)
    c = p.axis(100, 603, "C    各窗独立选相位、消去通道   |   共用波矢的最弱增益",
               "波长（m，对数轴）", [12, 16, 24, 32, 48, 64], [.0001, .001, .01, .1, 1], True, True, True)
    d = p.axis(783, 603, "D    各窗独立选方向与相位   |   有弱方向的窗占原权重（%）",
               "波长（m，对数轴）", [12, 16, 24, 32, 48, 64], [0, 25, 50, 75, 100], True)
    polar, spectra, mass = map(read, ("polar", "spectra", "mass"))
    for st, color in COLORS.items():
        def selected(row):
            return st == row["study"] and 12 <= float(row["wavelength_m"]) <= 64
        points = [(float(r["angle_deg"]), float(r["joint"])) for r in polar
                  if r["study"] == st and r["wavelength_m"] == "24" and not float(r["angle_deg"]) % 1]
        p.line([a(x, y) for x, y in points+[(180, points[0][1])]], color, 2.4)
        for mode, fn in [("joint", b), ("site_free", c)]:
            pts = [fn(float(r["wavelength_m"]), float(r["min_gain"])) for r in spectra
                   if r["study"] == st and r["kernel"] == "p1d5" and r["nuisance"] == mode
                   and (mode == "joint" or selected(r))]
            p.line(pts, color, 2.5)
            for pt in pts:
                p.dot(*pt, color, 2.4)
        pts = [d(float(r["wavelength_m"]), 100*float(r["weak_mass"])) for r in mass if selected(r)]
        p.line(pts, color, 2.5)
        for pt in pts:
            p.dot(*pt, color, 3)
    p.t(52, 933, "P1-D5  ·  A 按 1° 展示，B–D 按 0.5° 搜索并连接波长样点。D 未消去通道，判据为窗内归一最弱增益 < 0.10。此图不含实测高程。", 17, MUTED)
    p.save("response.png")


def fields():
    p = Page(912, "相同的光斑读数可以对应不同的局部起伏", "E014 人工反例   /   每个方框覆盖 192 m × 192 m，北向上、东向右。色阶为带符号的节点幅值，绝对峰值归一至 1。")
    geom = load("E014")
    demo = json.loads((HERE/"witness.json").read_text(encoding="utf-8"))["E014"]["demo"]
    unit = basis(lattice)
    stops = np.array([[28, 68, 143], [107, 174, 212], [247, 248, 240], [232, 142, 73], [159, 45, 27]])
    def paint(arr):
        return np.stack([np.interp(arr, [-1, -.25, 0, .25, 1], col) for col in stops.T], axis=-1).astype("uint8")
    for i, tag in enumerate(("coefficients", "shared_coefficients")):
        coef = [r for r in read(tag) if r["study"] == "E014"]
        v = np.array([float(r[c]) for c in ("cosine", "sine") for r in coef])
        field = (unit@v).reshape(N, N)
        field /= abs(field).max()
        x, y, width = 100+690*i, 207, 512
        p.t(x-30, 165, ("A    单窗 " + demo["window"] + "   |   按单位 RMS 最大化中心 D5",
                         "B    全窗共用 772 个系数   |   最小奇异向量")[i], 21, INK, True)
        # Display individual node squares; outer boundary nodes have half a cell inside the box.
        idx = np.floor(np.arange(width*SCALE)*(N-1)/(width*SCALE)+.5).astype(int)
        tile = Image.fromarray(paint(field[idx[:, None], idx]))
        p.im.paste(tile, scale((x, y)))
        p.d.rectangle(scale((x, y, x+width, y+width)), outline=GRID, width=2)
        for t in (-96, -48, 0, 48, 96):
            p.t(x+(96+t)*width/192, y+width+23, t, 16, MUTED, anchor="mm")
            p.t(x-12, y+(96-t)*width/192, t, 16, MUTED, anchor="rm")
        pts = geom.xy if i else geom.xy[geom.point_site == geom.ids.index(demo["window"])]
        for e, n in pts:
            px, py = x+width*(96+e)/192, y+width*(96-n)/192
            if i:
                p.dot(px, py, INK, .95)
            else:
                radius = 2.5*width/192
                p.d.ellipse(scale((px-radius, py-radius, px+radius, py+radius)), outline=INK, width=3)
        if not i:
            p.t(x+width/2, 786, f"黑圈为 {len(pts)} 个 D5 圆盘，中心 D5 仍改变 {demo['center_peak1']:.3f}", 18, INK, True, "mm")
        else:
            p.t(x+width/2, 786, f"黑点为 {len(pts):,} 个盘心，全部盘均值的绝对值 < 1e-8", 18, INK, True, "mm")
    yscale = np.linspace(1., -1., 380*SCALE)
    p.im.paste(Image.fromarray(paint(np.repeat(yscale[:, None], 17*SCALE, axis=1))), scale((661, 270)))
    for j, label in enumerate(("1", "0.5", "0", "−0.5", "−1")):
        p.t(686, 270+95*j, label, 16)
    p.line([(52, 827), (1348, 827)], GRID, 1)
    p.t(52, 863, "节点波长为 12–64 m，坐标单位为米。圆盘读数按 P1 三角网积分。图中为数学构造，未使用实景、测高或算法预测。", 18, MUTED)
    p.save("packet.png")


def draw():
    response()
    fields()


if __name__ == "__main__":
    draw()
