"""R400 双眼人工题。仅在预测冻结后读取 --key 或本文件。

米制右手相机坐标，投影以 px 计，灰度和峰值不透明度均无量纲。
valid 标注生成条件是否符合名义模型，truth 标注生成动作，不保证逆解唯一。
所有样例均为确定性构造，未读取任何场景数据、重建输出或评分器。
"""

from math import cos, exp, isfinite, pi, sin, sqrt
import json
import sys


def spot(cam, x, y, z, rx, ry, rz, roll, tilt):
    """由基线中点处的名义像位和尺度构造三轴核。旋转为 Rz(roll) Ry(tilt)。"""
    f, b, _ = cam
    c, s = cos(roll / 2), sin(roll / 2)
    h, t = cos(tilt / 2), sin(tilt / 2)
    return dict(xyz=[b / 2 + x * z / f, y * z / f, z],
                scale=[r * z / f for r in (rx, ry, rz)],
                quat=[c * h, -s * t, c * t, s * h])


def kernel(cam, pixels, g):
    # 展开四元数旋转的三列，逐列通过针孔微分后累加外积。
    w, x, y, z = g["quat"]
    cols = ((1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)),
            (2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)),
            (2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)))
    f, b, blur = cam
    X, Y, Z = g["xyz"]
    q = []
    for eye in (0, 1):
        h, k = (X - b * eye) / Z, Y / Z
        a, cross, d = blur, 0.0, blur
        for (dx, dy, dz), sigma in zip(cols, g["scale"], strict=True):
            ux = sigma * f / Z * (dx - h * dz)
            vy = sigma * f / Z * (dy - k * dz)
            a += ux * ux
            cross += ux * vy
            d += vy * vy
        q.append((f*h, f*k, a, cross, d, a*d - cross*cross))
    result = []
    for eye, u, v in pixels:
        p, r, a, cross, d, det = q[eye]
        du, dv = u-p, v-r
        result.append(exp(-0.5 * (d*du*du - 2*cross*du*dv + a*dv*dv) / det))
    return result


def render(scene, truth, colors, alpha):
    layers = [(g, g["alpha"], c)
              for g, c in zip(scene["old"], colors[:len(scene["old"])], strict=True)]
    if truth >= 0:
        layers.append((scene["options"][truth], alpha, colors[-1]))
    layers.sort(key=lambda layer: layer[0]["xyz"][2])  # 稳定，等深时旧核在前
    out = [scene["bg"]] * len(scene["pixels"])
    for g, opacity, gray in reversed(layers):
        ks = kernel(scene["cam"], scene["pixels"], g)
        out = [v + opacity * k * (gray - v) for k, v in zip(ks, out, strict=True)]
    return out


_OFFSETS = ((0, 0), (-1.8, .1), (.05, 1.7), (2.3, -.45), (0, -2.4),
            (-4, -3.6), (-4, 3.9), (4.1, 3.3), (4, -3.7), (-7, 0),
            (6.7, -.2), (.8, 6.3), (-.4, -6), (5.7, 5.9), (-6, -6.2),
            (-5.3, 5.6), (6.1, -6.4), (2.7, 2.3), (-1.2, -1.2), (1.3, 1.1))


def stage(i, n, count, bg, *, cam=None, z=2.8, interval=(.17, .94), eps=2.e-5):
    """相同分布的候选与旧核供不同机制复用。这里的 count 是候选数量。"""
    cam = list(cam or (71. + (i*7 % 19), .23 + .016*(i % 6), .14 + .03*(i % 4)))
    f, b, _ = cam
    pixels = [[eye, (1 - 2*eye)*f*b/(2*z) + u, v]
              for eye in (0, 1) for u, v in _OFFSETS[:13 + (i % 8)]]
    anchors = [(-4.1, -2.9, 3.5, 2.6, 2.1, 1.2, -.6, .5),
               (4.4, 2.7, 4.8, 2.5, 1.8, 1.3, .6, .75),
               (-4.6, 3.1, 2.2, 1.8, 2.0, 2.5, .1, -.7),
               (4.5, -3.9, 5.7, 2.4, 3.1, 1.2, 1., 1.1),
               (-.3, 5.9, 3.1, 1.4, 2.4, 1.2, .45, -.9)]
    old = []
    for j, (x, y, d, rx, ry, rz, roll, tilt) in enumerate(anchors[:n]):
        g = spot(cam, x, y, d + .04*(i % 3), rx, ry, rz, roll + .13*i, tilt)
        old.append(dict(g, alpha=.49 + .06*((i+2*j) % 7), gray=.18 + .15*((3*i+j) % 5)))
    shapes = [(0., 0., z, 2.1, 1.8, 1.2, .37, -.6),
              (4., -2.6, 1.87, 1.62, 1.9, 1., -.64, .36),
              (-3., 4., 4.34, 1.4, 2.1, 1.3, .9, -.73),
              (.04, .25, 6.4, 1.3, 1.1, 1.7, .15, .6)]
    opts = [spot(cam, *p) for p in shapes[:count]]
    return dict(cam=cam, pixels=pixels, bg=bg, old=old, options=opts,
                interval=list(interval), eps=eps)


def rings(i):
    # 两个深度对应圆形投影。两眼分别沿等核值的阿波罗尼乌斯圆取样。
    s = stage(i, 3, 3, .11, cam=(66., .36, .15))
    s["old"][2]["xyz"][2] = 4.1
    f, b, blur = s["cam"]
    d1, d2, r1, r2 = 2., 3.4, 2.4, 4.8
    u1, u2 = f*b/(2*d1), f*b/(2*d2)
    center = (r2*r2*u1 - r1*r1*u2) / (r2*r2-r1*r1)
    radius = (u1-u2)*r1*r2 / (r2*r2-r1*r1)
    s["pixels"] = [[e, (1-2*e)*center + radius*cos(2*pi*k/15),
                    radius*sin(2*pi*k/15)] for e in (0, 1) for k in range(15)]
    for j, (z, r) in enumerate(((d1, r1), (d2, r2))):
        s["options"][j] = spot(s["cam"], 0., 0., z,
                               sqrt(r*r-blur-(b/(2*z))**2),
                               sqrt(r*r-blur), 1., 0., 0.)
    return s


def close(x, y, bound):
    return max(abs(a-b) for a, b in zip(x, y, strict=True)) <= bound


def check_unique(s, truth):
    # 逐像素放宽全部颜色及峰值。即使允许每像素另选，也能排除每个错误动作。
    def maximum_opacity(g):
        opacity = g.get("alpha", s["interval"][1])
        return [opacity*k for k in kernel(s["cam"], s["pixels"], g)]
    for j in range(-1, len(s["options"])):
        if j == truth:
            continue
        trans = [1.] * len(s["pixels"])
        for g in s["old"] + (s["options"][j:j+1] if j >= 0 else []):
            trans = [t*(1-a) for t, a in zip(trans, maximum_opacity(g), strict=True)]
        if not any(y + s["eps"] < s["bg"]*t or y - s["eps"] > 1-(1-s["bg"])*t
                   for y, t in zip(s["image"], trans, strict=True)):
            raise ArithmeticError("无法用标量包络确认预定的可辨场景")


def pack(s, kind, note, old_colors=None, action=None, *, observed=None,
         noise=0., unique=False, alternate=None):
    """action 的三项依次是候选下标、峰值和灰度。构造图像后再匿名置换。"""
    old = [g["gray"] for g in s["old"]] if old_colors is None else list(old_colors)
    j, a, c = (-1, 0., None) if action is None else action
    colors = old + ([] if j < 0 else [c])
    key = dict(kind=kind, valid=observed is None, truth=j, colors=colors, alpha=a, note=note)
    if observed is None:
        image = render(s, j, colors, a)
        if noise:
            image = [y + noise*s["eps"]*sin(1.19*i+.4) for i, y in enumerate(image)]
    else:
        image = observed
    s["image"] = image
    if unique:
        check_unique(s, j)
    if alternate is not None:
        other = render(s, *alternate)
        if not close(image, other, s["eps"]):
            raise ArithmeticError("预定的替代解释超出逐点容差")
    return s, key

def cases():
    s = stage(1, 5, 4, .33)
    yield pack(s, "joint", "五个旧核同时换色，未改几何与透明度。",
               [.93, .22, .11, .84, .35])
    s = stage(2, 3, 2, .44)
    yield pack(s, "joint", "多个旧色位于闭盒边界，含有界读数误差。",
               [0., 1., .75], noise=.95)
    s = stage(3, 4, 3, .21)
    c = [g["gray"] for g in s["old"]]
    c[2] = .97
    yield pack(s, "single", "仅更改第三个旧核的灰度。", c)
    s = stage(4, 2, 3, .5)
    yield pack(s, "unchanged", "保留原场及背景。")

    s = stage(5, 2, 4, .06)
    yield pack(s, "insert", "双眼均见前方亮核，单点包络可分别排除其余动作。",
               action=(0, .91, .99), unique=True)
    s = stage(6, 3, 3, .97, z=6.6)
    yield pack(s, "insert", "亮背景前出现远处暗核，同时旧层换色。",
               [.3, .1, .5], (0, .92, .01), unique=True)
    s = stage(7, 4, 3, .12)
    yield pack(s, "insert", "非中心候选位于两旧层之间，改变多个旧色。",
               [.08, .16, .13, .07], (2, .88, .92))
    s = stage(8, 3, 4, .18)
    s["old"][1].update(spot(s["cam"], 0., .2, 2.8, 1.9, 2.4, 1.5, -.3, .9))
    yield pack(s, "tie", "等深重叠处按稳定次序先合成旧层遮挡。",
               [.7, .09, .4], (0, .84, .96))

    s = rings(9)
    c = [.23, .09, .28, .98]
    yield pack(s, "depth_alias", "两眼沿等响应圆取样，两种相异深度同色同峰且都在旧层前方。",
               c[:-1], (0, .91, c[-1]), alternate=(1, c, .91))
    s = rings(10)
    s["old"][0].update(s["options"].pop(1), alpha=.88)
    bg = s["bg"]
    yield pack(s, "recolor_alias", "亮新核有非零贡献，另一深度的单个旧核换色即可精确重现。",
               [bg]*3, (0, .66, .95), alternate=(-1, [bg+.75*(.95-bg), bg, bg], 0.))
    s = stage(11, 3, 3, .26)
    s["old"][0].update(spot(s["cam"], 0., 0., 1.7, 2.3, 1.2, 1.7, .8, .2))
    s["old"][0]["alpha"] = 1.
    s["options"][1] = spot(s["cam"], 0., 0., 1.7, 2.3, 1.2, 1.7, .8, .2)
    f, b, _ = s["cam"]
    # 让被完全消光的中心与仍可见的翼部同时出现。
    for row in s["pixels"]:
        if row[2] == 0. and abs(row[1] - (1-2*row[0])*f*b/(2*2.8)) < 1.e-10:
            row[1] = (1 - 2*row[0])*f*b/(2*1.7)
    yield pack(s, "extinction", "同深旧核在中心完全消光，新层仍能从翼部贡献。",
               [.09, .23, .21], (1, .92, .96))
    s = stage(12, 2, 3, .31)
    s["options"][2]["xyz"][2] = 6.
    c = [.29, .83]
    yield pack(s, "background_alias", "新核最后合成且与背景同色，插入前后完全相同。",
               c, (2, .8, s["bg"]), alternate=(-1, c, 0.))
    s = stage(13, 2, 3, .07, interval=(.33, .89), eps=.0003)
    yield pack(s, "boundary", "上端峰值与纯白灰度，读数误差小于给定容差。",
               [0., .5], (0, .89, 1.), noise=.98, unique=True)
    s = stage(14, 3, 4, .43, eps=5.e-5)
    yield pack(s, "weak", "亮度差非零，误差盒同时包含空动作与真实动作。",
               [.43]*3, (0, .65, .430075), alternate=(-1, [.43]*3, 0.))
    s = stage(15, 2, 2, .98, interval=(.55, .91))
    yield pack(s, "boundary", "下端峰值与纯黑灰度。", [1., 1.],
               (0, .55, 0.), unique=True)
    s = stage(16, 3, 4, .1, eps=.0003)
    s["options"][2] = spot(s["cam"], 0., 0., 2.8005, 2.1, 1.8, 1.2, .37, -.6)
    c = [.25, .75, .43, .88]
    yield pack(s, "near_alias", "相邻深度对应不同投影，在给定读数容差内均可解释。",
               c[:-1], (2, .81, c[-1]), alternate=(0, c, .81))

    s = stage(17, 3, 3, .17)
    c = [.35, .36, .59]
    yield pack(s, "background", "实际背景较名义值高 0.16。", c,
               observed=render(dict(s, bg=.33), -1, c, 0.))
    s = stage(18, 3, 3, .08)
    c = [.31, .25, .14]
    hidden = dict(s["options"][0], alpha=.82, gray=.95)
    actual = dict(s, old=s["old"]+[hidden])
    yield pack(s, "omission", "旧表漏列原有亮核，名义插入可重现读数但不能判定层的历史。",
               c, observed=render(actual, -1, c+[.95], 0.),
               alternate=(0, c+[.95], .82))
    s = stage(19, 4, 4, .2)
    c = [.21, .36, .58, .46]
    y = render(s, 1, c+[.74], .7)
    yield pack(s, "exposure", "左右读数分别乘 1.12 和 0.87，几何未动。",
               c, (1, .7, .74), observed=[v*(1.12 if p[0] == 0 else .87)
                                         for p, v in zip(s["pixels"], y, strict=True)])
    s = stage(20, 3, 3, .19)
    c = [.28, .71, .37]
    samples = [render(dict(s, pixels=[[e, u+dx, v+dy] for e, u, v in s["pixels"]]),
                      0, c+[.91], .79) for dx in (-.31, .31) for dy in (-.31, .31)]
    yield pack(s, "sample", "实际以四个偏移子样本等权平均，名义按单点计算。",
               c, (0, .79, .91), observed=[sum(v)/4 for v in zip(*samples, strict=True)])
    s = stage(21, 3, 3, .28)
    c = [.11, .31, .59]
    f, b, blur = s["cam"]
    yield pack(s, "camera", "实际右眼基线比名义长 0.008 m，世界坐标固定。",
               c, observed=render(dict(s, cam=[f, b+.008, blur]), -1, c, 0.))
    s = stage(22, 2, 3, .09)
    f, b, blur = s["cam"]
    c = [.08, .17]
    yield pack(s, "blur", "实际模糊方差多 0.42 px²，曝光及地址未动。",
               c, (0, .84, .99),
               observed=render(dict(s, cam=[f, b, blur+.42]), 0, c+[.99], .84))


def panel():
    # 固定置换与匿名标识独立于样例数值和答案。
    order = (12, 6, 19, 0, 8, 15, 10, 21, 3, 20, 2, 7, 16, 4, 11, 13, 17, 9, 1, 14, 5, 18)
    labels = "KTJB QFAC ZCVG HJFA WUMR CJWV FYDC AHWQ KBCX DGCZ MBQG " \
             "WBZN GAXD VCGU CHRA MPNH TBPJ UQCT LRPB QKBR JKSG NZRD"
    data = list(cases())
    if sorted(order) != list(range(len(data))) or len(set(labels.split())) != len(data):
        raise ValueError("题目置换错误")
    blind, answer = [], []
    for k, (id_, i) in enumerate(zip(labels.split(), order, strict=True)):
        s, key = data[i]
        opts = s["options"]
        r = (k*k + 3*i + 1) % len(opts)
        s["options"] = opts[r:] + opts[:r]
        if key["truth"] >= 0:
            key["truth"] = (key["truth"]-r) % len(opts)
        if not all(isfinite(y) and 0 <= y <= 1 for y in s["image"]):
            raise ValueError("读数越界")
        if key["valid"]:
            replay = render(s, key["truth"], key["colors"], key["alpha"])
            if not close(replay, s["image"], s["eps"]):
                raise ValueError("名义重演失败")
        blind.append(dict(id=id_, **s))
        answer.append(dict(id=id_, **key))
    return blind, answer


if __name__ == "__main__":
    if sys.argv[1:] not in (["--blind"], ["--key"]):
        sys.exit("usage: panel.py (--blind | --key)")
    rows = panel()[int(sys.argv[1] == "--key")]
    print(json.dumps(rows, ensure_ascii=True, allow_nan=False, separators=(",", ":")))
