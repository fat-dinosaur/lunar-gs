"""Post-hoc E037 illustration, using recorded selections only. No score recomputation."""
from pathlib import Path
import csv
import os
import sys
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from inverse import model
from forward import truth
from camera import need

CASES = [("wideG+", "base", 128, "T", "G", "真实隆起", "名义配准"),
         ("flat", "shear", 128, "F", "T", "平地上的假坡", "仿射漂移"),
         ("flat", "bend", 64, "T", "G", "平地上的假隆起", "扫描曲弯")]
INK, BLUE, ORANGE, MUTED = "#192c3e", "#176694", "#b94713", "#496479"


def make():
    with (HERE/"predictions.csv").open(encoding="ascii", newline="") as f:
        records = {(r["terrain"], r["condition"], int(r["width"]), r["family"]): r
                   for r in csv.DictReader(f) if r["g"] == "0"}
    a = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="608" viewBox="0 0 1320 608">',
         '<title>E037 模拟，包 0 的三个南北剖面</title>',
         '<rect width="1320" height="608" fill="white"/>']

    def text(x, y, value, size=17, fill=INK, align="start", weight=400):
        a.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{align}" '
                 f'font-weight="{weight}" font-family="Microsoft YaHei, sans-serif">{value}</text>')

    def stroke(coords, c, px, dash=""):
        geom = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        spec = f' stroke-dasharray="{dash}"' if dash else ""
        a.append(f'<polyline points="{geom}" fill="none" stroke="{c}" stroke-width="{px}"{spec}/>')

    text(42, 45, "复核相关提高，地形误差可能反而增大", 28, weight=700)
    text(42, 77, "E037   /   人工模拟   /   纹理包 0   /   东坐标 0 m", 17, MUTED)
    for j, (title, color, style) in enumerate((("真形", INK, ""), ("基准解", BLUE, "7 5"),
                                              ("比较解", ORANGE, "3 4"))):
        x = 834 + j*142
        stroke([(x, 68), (x + 42, 68)], color, 4, style)
        text(x + 50, 74, title, 17, color)

    for j, (scene, mode, width, first, next_, title, sub) in enumerate(CASES):
        left = 68 + j*422
        text(left, 131, title, 22, weight=700)
        text(left, 159, f"{sub}   ·   {width} m 窗   ·   {first} → {next_}", 16, MUTED)
        pos = lambda y: left + (y + 64)*2.76
        elev = lambda z: 306 - z*26
        if width == 64:
            for x in (-64, 32):
                a.append(f'<rect x="{pos(x)}" y="202" width="88.32" height="208" fill="#f0f4f6"/>')
        for v in (-4, -2, 0, 2, 4):
            stroke([(pos(-64), elev(v)), (pos(64), elev(v))], "#c3d0d8", 1.35 if v == 0 else .7)
            text(left - 11, elev(v) + 5, str(v), 14, MUTED, "end")
        for v in (-64, -32, 0, 32, 64):
            stroke([(pos(v), 202), (pos(v), 410)], "#d6e1e7", .7)
            text(pos(v), 431, str(v), 14, MUTED, "middle")
        text(left-10, 190, "z (m)", 14, MUTED, "end")
        text(pos(0), 456, "北坐标 N (m)", 15, MUTED, "middle")
        n = np.linspace(-width/2, width/2, 201)
        x = np.column_stack((np.zeros_like(n), 2*n/width))
        z = truth(0, scene, x[:, 0], n)[0]
        stroke(zip(pos(n), elev(z)), INK, 5)
        scores, errors = [], []
        for i, key in enumerate((first, next_)):
            rec = records[scene, mode, width, key]
            scores.append(min(float(rec[k]) for k in ("verify7", "verify6")))
            picks = {int(rec[k]) for k in ("id7", "id6")}
            need(min(picks) >= 0 and (i == 0 or len(picks) == 1), "selection")
            u = (np.arange(64) - 31.5)/32
            p = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
            target = truth(0, scene, *p.T*(width/2))[0]
            errors.append(max(float(np.std(model(cid, p) - target)) for cid in picks))
            for cid in sorted(picks):
                stroke(zip(pos(n), elev(model(cid, x))), (BLUE, ORANGE)[i], 3.4, ("7 5", "3 4")[i])
        text(left, 496, f"复核相关      {scores[0]:.4f}  →  {scores[1]:.4f}", 18)
        text(left, 528, f"相对误差      {errors[0]:.3f}  →  {errors[1]:.3f} m", 18,
             ORANGE if errors[1] > errors[0] else BLUE, weight=700)
    text(42, 575, "曲线为未量化的高程，两向解不同时分别绘出。灰区在窗外。相对误差为全窗去均值 RMS，取两向较大值。", 16, MUTED)
    return "\n".join(a + ["</svg>", ""])


if __name__ == "__main__":
    svg = make()
    path = HERE/"profiles.svg"
    if sys.argv[1:] == ["--record"]:
        with path.open("x", encoding="utf-8", newline="\n") as dst:
            dst.write(svg)
    else:
        need(not sys.argv[1:] and path.read_text(encoding="utf-8") == svg, "figure mismatch")
