"""Generate the E029 simulated plate. Editable SVG labels, indexed PNG data layers."""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import base64
from pathlib import Path
import struct
import sys
from xml.etree import ElementTree as ET
import zlib
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/f) for f in ("04_月球数据", "05_算法代码")]
import numpy as np
from pit_forward import simulate_a

OUT = HERE/"native.svg"
MAP = ["142e48", "23586c", "368783", "7db395", "cbdb98", "fff4bb"]
DIV = ["1c4f85", "6498c2", "f2f4ef", "e6a568", "9e3d28"]


def chunk(tag, data):
    return (struct.pack(">I", len(data))+tag+data+
            struct.pack(">I", zlib.crc32(tag+data)))


def layer(values, palette, lo, hi):
    if not (values.shape == (96, 96) and lo <= values.min() <= values.max() <= hi):
        raise ValueError("scale or crop")
    t = np.rint((values-lo)*255/(hi-lo)).astype("u1")
    colors = np.array([list(bytes.fromhex(k)) for k in palette])
    rgb = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(a)), a)
                    for a in colors.T], axis=1)
    data = b"".join(b"\x00"+a.tobytes() for a in t)
    png = (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", struct.pack(">IIBBBBB", 96, 96, 8, 3, 0, 0, 0))+
           chunk(b"PLTE", np.rint(rgb).astype("u1").tobytes())+
           chunk(b"IDAT", zlib.compress(data, 9))+chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def draw():
    data = np.array([[simulate_a(0, world, rotate=r).images for world in "PMF"]
                     for r in (False, True)])
    fields = [data[0, :, 0], data[0, :, 1], data[1, :, 1]]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
           ' width="1250" height="1076" viewBox="0 0 1250 1076">',
           '<title>E029 模拟 · 地表同亮与传感器同像的区别</title>',
           '<rect width="1250" height="1076" fill="#fff"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#142e48">']

    def label(x, y, s, size=17, color="#142e48", anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{s}</text>')

    def bar(x, w, name, stops, ticks):
        svg.append(f'<g id="{name}" shape-rendering="crispEdges">')
        cols = np.array([list(bytes.fromhex(k)) for k in stops])
        for j in range(128):
            rgb = bytes(int(round(np.interp(j/127, np.linspace(0, 1, len(a)), a)))
                        for a in cols.T).hex()
            svg.append(f'<rect x="{x+w*j/128}" y="951" width="{w/128+.25}" '
                       f'height="12" fill="#{rgb}"/>')
        svg.append('</g>')
        for j, tick in enumerate(ticks):
            label(x+w*j/(len(ticks)-1), 986, tick, 15, anchor="middle")

    label(42, 45, "E029    /    模拟观测    ·    组 0", 17, "#12685d", weight=700)
    label(42, 93, "A1 同一地表位置等亮，原生像元仍有差异", 32, weight=700)
    label(1205, 47, "Lambert    /    2 × 2 盒积分    /    无读出噪声", 16, anchor="end")
    label(1205, 88, "96 × 96 原生窗    ·    列向右，行向下", 16, anchor="end")
    xs = (216, 466, 716, 978)
    for j, title in enumerate(("P   真坑", "M   同貌平地", "F   普通平地", "P − M   亮度差")):
        label(xs[j]+112, 143, title, 20, anchor="middle", weight=600)
    for i, (row, title, subtitle) in enumerate(zip(fields, ("A1", "A2", "A2"),
            ("名义日照", "名义日照", "太阳方位 +85°"), strict=True)):
        y = 164+249*i
        diff = row[0]-row[1]
        label(42, y+68, title, 26, weight=700)
        label(42, y+103, subtitle, 17)
        label(42, y+156, "P − M 均方根", 15, "#426374")
        label(42, y+184, f"{np.sqrt(np.mean(diff**2)):.6f}", 19, "#12685d", weight=600)
        for j, arr in enumerate((*row, diff)):
            png = layer(arr, MAP, .16, .30) if j < 3 else layer(arr, DIV, -.06, .06)
            svg.append(f'<image id="row{i}_field{j}" x="{xs[j]}" y="{y}" width="224" '
                       'height="224" style="image-rendering:pixelated" '
                       f'xlink:href="data:image/png;base64,{png}"/>')
    label(42, 961, "模拟亮度", 16, weight=600)
    bar(216, 724, "brightness", MAP, ["0.16", "0.195", "0.23", "0.265", "0.30"])
    bar(978, 224, "contrast", DIV, ["−0.06", "0", "+0.06"])
    label(42, 1024, "前三列共用亮度色标，末列共用差值色标。均为无量纲，全窗有效。第三行只旋转 A2 日照，保持原相机、地形和反照率。", 16)
    label(42, 1055, "E029 开发 v1  ·  primary 中心  ·  原生推扫视角，未正射或垂直夸张  ·  来源：pit_forward/figure.py  ·  全部像素为模拟。", 15, "#426374")
    return "\n".join(svg+["</g></svg>", ""])


if __name__ == "__main__":
    svg = draw()
    root = ET.fromstring(svg)
    if len(root.findall(".//{http://www.w3.org/2000/svg}image")) != 12:
        raise ValueError("panels")
    if sys.argv[1:] == ["--record"]:
        with OUT.open("x", encoding="utf-8", newline="\n") as f:
            f.write(svg)
    elif sys.argv[1:] != ["--check"]:
        raise ValueError("use --record or --check")
    if OUT.read_text(encoding="utf-8") != svg:
        raise AssertionError("SVG mismatch")
    print("verified", OUT.name)
