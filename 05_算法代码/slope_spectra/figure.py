"""Illustrate the archived nominal responses and LS counterexample, with no external data."""
import os
from pathlib import Path
import json
import sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
from spectra import PITCH, need, LAWS
from witness import hill, scale, independent_rays, brightness, material_on_plane, material_on_hill


def build():
    laws = json.loads((HERE/"linear.json").read_text("ascii"))["law"]
    dark, blue, red, grey, light = "#162d41", "#14698d", "#b14613", "#486479", "#d3dfe4"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="582" viewBox="0 0 1320 582">',
           '<title>R195 名义 A 方向的一阶谱差权重与完整成像同像对</title>',
           '<rect x="0" y="0" width="1320" height="582" fill="#ffffff"/>']

    def label(x, y, title, size=16, color=dark, anchor="start", weight=400):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="Microsoft YaHei, sans-serif" text-anchor="{anchor}">{title}</text>')

    def path(xs, ys, color, width=1, dash=""):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys, strict=True))
        style = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" '
                   f'fill="none" stroke-linejoin="round"{style}/>')

    def plot(x0, x1, y0, y1, xticks, yticks, fmt, bottom=True):
        def x(u):
            return x0 + (u-xticks[0])*(x1-x0)/(xticks[-1]-xticks[0])
        def y(v):
            return y1 - (v-yticks[0])*(y1-y0)/(yticks[-1]-yticks[0])
        for v in xticks:
            path([x(v)]*2, [y0, y1], light)
            if bottom:
                label(x(v), y1+24, v, 15, grey, "middle")
        for v in yticks:
            path([x0, x1], [y(v)]*2, light if v != 0 else grey, 1 if v else 1.25)
            label(x0-10, y(v)+5, fmt.format(v), 15, grey, "end")
        return x, y

    label(41, 46, "同一方向，反射律能翻转谱差符号。不同坡度，也能产生同一幅图。", 27, weight=700)
    label(41, 80, "R195   /   名义 A 向量   /   人工平行相机   /   左为一阶理论，右为完整非线性模拟", 16, grey)
    label(41, 130, "方向权重 Q", 21, weight=700)
    for start, color, key in [(310, blue, "Lambert"), (485, red, "LS")]:
        path([start, start+36], [123]*2, color, 3)
        label(start+45, 130, key, 17, color)
    fx, fy = plot(86, 590, 171, 456, [0, 30, 60, 90, 120, 150, 180], [-.6, -.4, -.2, 0, .2, .4], "{:.1f}")
    axis = np.linspace(0, 180, 361)
    direction = np.column_stack((np.cos(np.radians(axis)), np.sin(np.radians(axis))))
    for key, color in zip(LAWS, (blue, red)):
        t = np.array(laws[key]["geometry"]["tensor"])
        path(fx(axis), fy((direction @ t*direction).sum(axis=1)), color, 3.2)
    label(338, 510, "频率方向（°，从东向北）", 16, grey, "middle")
    label(681, 130, "两种世界", 21, weight=700)
    path([915, 951], [123]*2, dark, 4)
    label(960, 130, "平地", 17, dark)
    path([1067, 1103], [123]*2, red, 3, "5 4")
    label(1112, 130, "起伏", 17, red)
    label(681, 166, "向东坡度 (m/m)", 16, grey)
    xx, yy = plot(759, 1260, 184, 278, [-64, -32, 0, 32, 64], [-.04, 0, .04], "{:.2f}", False)
    coord = (np.arange(256)+.5)*.5-64
    path(xx(coord), yy(np.zeros_like(coord)), dark, 3)
    path(xx(coord), yy(hill(coord)[1]), red, 3, "5 4")
    label(681, 327, "第二景 LS 盒亮度相对均值的变化 (%)", 16, grey)
    xx, yy = plot(759, 1260, 349, 456, [-64, -32, 0, 32, 64], [-4, 0, 4], "{:.0f}")
    n, w = np.polynomial.legendre.leggauss(5)
    q = coord[:, None] + PITCH*n/2
    x, g, _ = independent_rays(q, 1)
    ref = scale(1)["scale"]
    plane = (material_on_plane(q, 1, ref)*brightness(1, 0., 1)) @ (w/2)
    rough = (material_on_hill(x, 1, ref)*brightness(1, g, 1)) @ (w/2)
    need(max(abs(plane-rough)) < 1e-10, "comparison")
    for data, color, width, dash in [(plane, dark, 5, ""), (rough, red, 2.7, "5 4")]:
        delta = (data/plane.mean()-1)*100
        need(max(abs(delta)) < 4, "plot range")
        path(xx(coord), yy(delta), color, width, dash)
    label(1009, 510, "东坐标 (m)，上为地面，下为投影面", 16, grey, "middle")
    label(41, 553, "两世界内的材质各自跨景共享。下图两条曲线重合，第一景也相同。没有用月面像元。", 16, grey)
    return "\n".join(out+["</svg>", ""])


if __name__ == "__main__":
    result = build()
    target = HERE/"diagnostic.svg"
    if sys.argv[1:] == ["--record"]:
        with target.open("x", encoding="utf-8", newline="\n") as f:
            f.write(result)
    else:
        need(len(sys.argv) == 1 and target.read_text("utf-8") == result, "figure mismatch")
