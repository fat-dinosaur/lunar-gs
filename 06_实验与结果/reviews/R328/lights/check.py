"""只核对合成场景，不调用配准算法。"""

import math
from pathlib import Path
import runpy

import numpy as np


pair = runpy.run_path(str(Path(__file__).with_name("scene.py")))["pair"]


def witness():
    """独立标量核对。按世界点、光线相交和屏幕相位求值。"""
    rng = np.random.Generator(np.random.PCG64(328))
    freq = rng.uniform(.051, .158, 32)
    angle, phase = rng.uniform(0., math.tau, (2, 32))

    def evaluate(eye, i, a, b, source_x, dx=0., dy=0.):
        px = (i % 8) * 64 + a + .5 - 256 - dx
        py = (i // 8) * 64 + b + .5 - 192 - dy
        height = 0 if i < 24 else 200
        t = 1 - height / 1000
        center = (-1 if eye == "left" else 1) * 7.25 / 2
        x = center + t * px + (1000 - height) * source_x
        y = t * py
        assert 580 <= x <= 1270 and -200 <= y <= 200
        waves = math.fsum(math.cos(math.tau * f *
                          (x * math.cos(q) + y * math.sin(q)) + p)
                          for f, q, p in zip(freq, angle, phase))
        return 4095 * (.5 + .45 * waves / 32)

    return evaluate


def main():
    scalar = witness()
    deviations = {}
    count = 0
    low, high, contrast = math.inf, -math.inf, math.inf

    def compare(label, a, b):
        e = float(np.abs(a - b).max())
        if not e <= 1e-8:
            raise ArithmeticError((label, e))
        deviations[label] = max(e, deviations.get(label, 0.))

    for eye in ("left", "right"):
        for i in range(48):
            a, b = pair(eye, i)
            count += 1
            for img in (a, b):
                assert img.shape == (64, 64) and img.dtype == np.float64
                assert 0 <= img.min() < img.max() <= 4095
                low = min(low, img.min())
                high = max(high, img.max())
                contrast = min(contrast, img.std())
            for dx, dy in [(0., 0.), (.4, 0.), (-.4, 0.), (0., .4), (1., 0.)]:
                ref, x = pair(eye, i, dx, dy)
                compare("unchanged_first", a, ref)
                for u, v in [(0, 0), (0, 63), (63, 0), (63, 63), (21, 38)]:
                    compare("scalar", ref[v, u], scalar(eye, i, u, v, 1.))
                    compare("scalar", x[v, u], scalar(eye, i, u, v, .9994, dx, dy))
                if dx == .4:
                    compare("net_one", x[:, 1:], a[:, :-1])
                    if i % 8:
                        compare("tile_seam", x[:, 0], prev[:, -1])
                if dx == 1.:
                    compare("extra_one", x[:, 1:], b[:, :-1])
            if eye == "left":
                # 同名点在右眼左移 d。第二灯的 0.6 px 已含在总偏移内。
                d = 7.25 if i < 24 else 9.0625
                right = pair("right", i, d - .6)[1]
                compare("stereo", a, right)
            prev = a
    print(f"{count} pairs, DN=[{low:.6f},{high:.6f}], min block std={contrast:.6f}")
    for k, e in deviations.items():
        print(f"{k}: max error {e:.4g} DN")


if __name__ == "__main__":
    main()
