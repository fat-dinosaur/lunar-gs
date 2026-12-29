"""解析造景先行。第二灯直接重绘与离散干预分别检验。"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from block import cross, diff, evaluate, inject, motion, need, patches, probe, scores
from lights.scene import pair
from tables import archive, describe, packet, quant, validate

Y, X = np.mgrid[:64, :64].astype(float)
CASES = ("same", "gain", "invert", "contrast", "edge", "screen")


def scene(mode, eye, i, dx=0.):
    if mode == "screen":
        return pair(eye, i, dx=dx)
    # 两眼各是控制组的一次平移试验；独立频谱，非相同视场。
    rng = np.random.default_rng([328, i, int(eye == "right")])
    phase = rng.uniform(0., 2*np.pi, (24, 1, 1))
    angle = rng.uniform(0., 2*np.pi, phase.shape)
    k = 2*np.pi*rng.uniform(.05, .17, phase.shape)
    u, v = k*np.cos(angle), k*np.sin(angle)

    def tex(x):
        return np.tanh(np.cos(x*u+Y*v+phase).sum(0)/5)

    def render(d, lit):
        x = X-d
        z = tex(x)
        if mode == "contrast":
            return 950+4*z
        if mode == "edge":
            # 前方不透明竖板在第二帧向右动 2 px，背景不动。黑白变化与遮挡同时存在。
            fg = x <= 31.5+(2. if lit else 0.)
            a = np.where(fg, 2100 + 70*tex(x-(2 if lit else 0)), 700+270*z)
            return a*(1.1 if lit else 1.)
        if lit and mode == "invert":
            return 1350-550*z
        a = 1350+550*z
        return 1.4*a+65 if lit and mode == "gain" else a

    return render(0., False), render(dx, True)


def test():
    rng = np.random.default_rng(328)
    a = rng.uniform(300, 2400, (64, 64))
    for x, y in ((1, 0), (-2, 0), (0, 3)):
        b = inject(a, (x, y))
        f, t = patches(a), patches(b)
        h = scores(f, t)
        for i, j in ((0, 0), (5, 7), (12, 12)):
            s = np.corrcoef(f[6:38, 6:38].ravel(), t[i:i+32, j:j+32].ravel())[0, 1]
            need(abs(h[i, j]-s) < 2.e-12, "NCC")
        v = motion(a, b)
        need((v["ix"], v["iy"]) == (x, y), "integer sign")
        c = cross(a, b)[None, :, :]
        p, m = evaluate(c, [x, y]), evaluate(c, [-x, -y])
        need((p[0, :, 1] > 0).all() and np.max(abs(p[..., 2]-p[..., 1]+m[..., 1])) < 1.e-12,
             "opposite sign")
    blank = np.zeros_like(a)
    need(motion(blank, a)["reason"] == "constant", "no textured pair")
    need(motion(a, inject(a, (6, 0)))["reason"] == "edge", "search edge")
    need(quant([0., np.inf], 50) == np.inf and quant([0., 1., np.inf], 50) == 1, "bounds")


def run():
    test()
    results = {}
    for mode in CASES:
        bundles = {}
        for eye in ("left", "right"):
            rows, spectra = [], []
            for i in range(48):
                a, b = scene(mode, eye, i)
                _, moved = scene(mode, eye, i, .4)
                for image in (a, b, moved):
                    need(image.min() >= 0 and image.max() <= 4095, "render range")
                base = probe(a, b)
                shifted = motion(a, moved)
                err = diff(base, shifted, (.4, 0.))
                rows.append(dict(i=i//8, j=i%8, **base, moved_R=shifted["repeat"], direct=err))
                spectra.append(cross(a, b))
            bundles[eye] = rows, np.stack(spectra)
        result = {}
        for eye, (rows, spectrum) in bundles.items():
            other = bundles["right" if eye == "left" else "left"][0]
            models, tab, ok, _ = validate(rows, other, spectrum, "X")
            direct = [r["direct"] for r in rows if r["repeat"] and r["moved_R"]]
            dr = [r["direct"] for r in rows if r["direct"] is not None]
            by_group = {g: describe(rows, g) for g in ("integer", "calc", "R", "X")}
            check = len(direct) >= .8*len(rows) and quant(direct, 95) <= .20
            result[eye] = dict(**packet(rows), summary=by_group, direct_R=len(direct),
                               error95_direct_R=quant(direct, 95), direct_all=len(dr),
                               error95_direct_all=quant(dr, 95), positive_check=check,
                               gate=ok, models=models,
                               validation=[r for r in tab if r["target"] == "all"])
        results[mode] = result
    results["positive_pass"] = all(results[c][eye]["positive_check"] for c in ("same", "gain")
                                   for eye in ("left", "right"))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", action="store_true")
    outcomes = run()
    archive("synthetic.json", outcomes, cli.parse_args().emit)
    print("control gate", outcomes["positive_pass"])
    for mode in CASES:
        for side, row in outcomes[mode].items():
            x = row["summary"]["X"]
            print(mode, side, "R X", row["summary"]["R"]["n"], x["n"],
                  "median", x["dx50"], x["dy50"], "paired +0.4", row["direct_R"],
                  "p95", row["error95_direct_R"], "held", row["gate"])
