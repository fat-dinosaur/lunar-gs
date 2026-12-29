"""从 R273 目录运行 python -B -m scene.check。只读人工场景，不载入任何匹配器。"""

from math import cos, inf, sin, sqrt

import numpy as np

from .generator import Back, Ball, _WORLDS, _radiance, render


def _single(obj, x0, a, b):
    """标量复核：二分隐式背景、球心投影半弦、盒的六个面逐一求交。"""
    if isinstance(obj, Back):
        lo, hi = 0., 10.
        for _ in range(42):
            z = (lo + hi) / 2
            x, y = x0 + a * z, b * z
            if z + obj.qx * x * x + obj.qy * y * y < obj.z0 + obj.ax * x + obj.ay * y:
                lo = z
            else:
                hi = z
        return (lo + hi) / 2

    x, y, z = obj.center
    if isinstance(obj, Ball):
        length = sqrt(a * a + b * b + 1)
        mid = ((x - x0) * a + y * b + z) / (length * length)
        gap = (x0 + mid * a - x)**2 + (mid * b - y)**2 + (mid - z)**2
        if gap > obj.radius**2:
            return inf
        return mid - sqrt(obj.radius**2 - gap) / length

    c, s = cos(obj.roll), sin(obj.roll)
    p = ((x0 - x) * c - y * s, (x - x0) * s - y * c, -z)
    direction = (a * c + b * s, b * c - a * s, 1.)
    best = inf
    for k, h in enumerate(obj.half):
        if not direction[k]:
            continue
        i, j = (k + 1) % 3, (k + 2) % 3
        for bound in (-h, h):
            t = (bound - p[k]) / direction[k]
            if (0 < t < best and abs(p[i] + direction[i] * t) <= obj.half[i]
                    and abs(p[j] + direction[j] * t) <= obj.half[j]):
                best = t
    return best


def _ray(world, x0, u, v):
    a, b = (u - 51.5) / 96, (v - 27.5) / 96
    z, k = min((_single(row[0], x0, a, b), k) for k, row in enumerate(world))
    return z, k, x0 + a * z, b * z


def check(n):
    world = _WORLDS[n]
    image, truth = render(n)
    again, replay = render(n)
    assert np.array_equal(image, again)
    assert set(truth) == {"disparity", "visible", "edge"}
    assert all(np.array_equal(truth[k], replay[k]) for k in truth)
    d, vis, edge = (truth[k] for k in ("disparity", "visible", "edge"))
    assert image.shape == (3, 56, 104) and image.dtype == np.float64
    assert 0 <= image.min() <= image.max() <= 1
    assert d.shape == (56, 104) and d.dtype == np.float64
    assert 2.5 <= d.min() < d.max() <= 13.5 and (abs(d - np.rint(d)) > .1).any()
    assert vis.shape == (2, 56, 104) and vis.dtype == bool
    assert edge.shape == d.shape and edge.dtype == bool
    expected_edge = np.zeros_like(edge)
    in_frame = np.zeros_like(vis)
    for v in range(56):
        for u in range(104):
            p = float(d[v, u])
            z, k, x, y = _ray(world, 0., u, v)
            assert abs(p - 14.4 / z) < 1e-9
            for j, cx in enumerate((-.15, .15)):
                side = 51.5 + (x - cx) * 96 / z
                assert abs(side - (u + (1 - 2 * j) * p)) < 1e-9
                in_frame[j, v, u] = 0 <= side <= 103
                z1, k1, x1, y1 = _ray(world, cx, side, v)
                assert z1 <= z + 1e-8
                same = k == k1 and max(abs(x - x1), abs(y - y1), abs(z - z1)) <= 1e-8
                assert vis[j, v, u] == (in_frame[j, v, u] and same)
            for y1, x1 in ((v + 1, u), (v, u + 1)):
                if y1 < 56 and x1 < 104 and abs(p - d[y1, x1]) >= 1:
                    expected_edge[max(v - 1, 0):y1 + 2, max(u - 1, 0):x1 + 2] = True
    assert np.array_equal(edge, expected_edge)
    occulted = in_frame & ~vis
    if n < 2:
        assert not edge.any() and not occulted.any()
    else:
        assert edge.any() and occulted[0].any() and occulted[1].any()
    if n == 4:
        assert occulted.all(axis=0).any()

    # 固定格点和最多 20 个边缘点。独立求交与积分，共用材质函数和噪声定义。
    probes = {(v, u) for v in (0, 21, 34, 55) for u in (0, 22, 51, 77, 103)}
    cuts = np.argwhere(edge)
    if len(cuts):
        for v, u in cuts[np.linspace(0, len(cuts) - 1, 20, dtype=int)]:
            probes.add((int(v), int(u)))
    for j, cx in enumerate((0., -.15, .15)):
        rng = np.random.Generator(np.random.PCG64([273, n, j]))
        noise = rng.random((56, 104)) * .006 - .003
        for v, u in probes:
            total = 0.
            for du in (-.375, -.125, .125, .375):
                for dv in (-.375, -.125, .125, .375):
                    z, k, x, y = _ray(world, cx, u + du, v + dv)
                    assert 2.5 <= 14.4 / z <= 13.5
                    total += _radiance(x, y, z, *world[k][1:])
            assert abs(image[j, v, u] - noise[v, u] - total / 16) < 1e-9
    left, right = occulted.sum(axis=(1, 2))
    print(n, f"{d.min():.5f}", f"{d.max():.5f}", edge.sum(), left, right,
          occulted.all(axis=0).sum(), 3 * len(probes))


if __name__ == "__main__":
    print("景号 最小视差 最大视差 边缘 左遮挡 右遮挡 双遮挡 积分复核数")
    for index in range(6):
        check(index)
