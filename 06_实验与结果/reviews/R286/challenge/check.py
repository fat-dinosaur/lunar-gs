"""从 R286 目录运行 python -B -m challenge.check，独立复核几何并检查冻结清单。"""

from argparse import ArgumentParser
from hashlib import sha256
from math import floor, inf
from pathlib import Path

import numpy as np

from .generator import _PAINT, _SCENES, _inside, render


_CSV = Path(__file__).with_name("inputs.csv")


def _ray(i, f, b, eye, u, v):
    """标量米制光线。沿给定方向代入隐式曲面，去除非物理解 Z=0。"""
    dx, dy = (u - 51.5)/f, (v - 27.5)/f
    hit, material = inf, None
    for plane in _SCENES[i]:
        # X=eye+dx*Z, Y=dy*Z。原方程除以 Z 后，一次项 A、常数项 B。
        linear = plane.p + f*(plane.a*dx + plane.c*dy) + plane.k*(f*dy)**2
        const = plane.a*f*eye - f*b
        if linear <= 0.:
            continue
        z = -const/linear
        x, y = eye + z*dx, z*dy
        if 0 < z < hit and _inside(plane.outline, f*x/z, f*y/z):
            hit, material = z, plane.material
    assert material is not None
    return eye + dx*hit, dy*hit, hit, material


def _gray(i, tables, x, y, z, m):
    base, contrast, rate, mix = _PAINT[i][m]
    u = rate*(x + .21*y + .11*z)
    v = rate*(y - .16*x + .07*z)
    value = 0.
    for j, weight in enumerate((.51, .32, .17)):
        a, b = u*(2**j), v*(2**j)
        row, col = floor(b), floor(a)
        for dy in (0, 1):
            t = 1 - abs(b - (row + dy))
            for dx in (0, 1):
                s = 1 - abs(a - (col + dx))
                value += (weight * (3*t*t - 2*t**3) * (3*s*s - 2*s**3)
                          * tables[m][j, (row + dy) % 128, (col + dx) % 128])
    h = (x + .07*y)*rate
    wave = 4*abs(h - floor(h) - .5) - 1
    return base + contrast*(mix*wave + (1 - mix)*value)


def _integral(i, images, f, b, edge):
    probes = {(v, u) for v in (0, 4, 17, 28, 40, 51, 55) for u in (0, 18, 35, 50, 64, 85, 103)}
    chosen = np.argwhere(edge)
    if len(chosen):
        for v, u in chosen[np.linspace(0, len(chosen) - 1, 24, dtype=int)]:
            probes.add((int(v), int(u)))
    tables = []
    for m in range(len(_PAINT[i])):
        gen = np.random.Generator(np.random.PCG64([286, i, 0, m]))
        tables.append(2*gen.random((3, 128, 128)) - 1)
    for j, eye in enumerate((0., -b, b)):
        rng = np.random.Generator(np.random.PCG64([286, i, 1, j]))
        noise = .004*rng.random((56, 104)) - .002
        for v, u in sorted(probes):
            total = 0.
            for dv in (-.375, -.125, .125, .375):
                for du in (-.375, -.125, .125, .375):
                    x, y, z, m = _ray(i, f, b, eye, u + du, v + dv)
                    assert 2.5 <= f*b/z <= 13.5
                    total += _gray(i, tables, x, y, z, m)
            assert abs(images[j, v, u] - noise[v, u] - total/16) < 1e-10, (i, j, v, u)


def check(i):
    images, camera, truth = render(i)
    second, cam, replay = render(i)
    assert set(camera) == {"f", "b", "cx", "cy"} and cam == camera
    assert all(type(x) is float for x in camera.values())
    assert (camera["cx"], camera["cy"]) == (51.5, 27.5)
    f, b = camera["f"], camera["b"]
    assert 80 <= f <= 120 and .11 <= b <= .19
    assert images.shape == (3, 56, 104) and images.dtype == np.float64
    assert 0 <= images.min() < images.max() <= 1
    assert np.array_equal(images, second)
    assert set(truth) == {"disparity", "visible", "edge"}
    assert all(np.array_equal(truth[k], replay[k]) for k in truth)
    d, vis, edge = truth["disparity"], truth["visible"], truth["edge"]
    assert d.shape == (56, 104) and d.dtype == np.float64
    assert 2.5 <= d.min() < d.max() <= 13.5 and (abs(d - np.rint(d)) > .1).any()
    assert vis.shape == (2, 56, 104) and vis.dtype == bool
    assert edge.shape == d.shape and edge.dtype == bool
    in_frame = np.zeros_like(vis)
    expected = np.zeros_like(edge)
    for v in range(56):
        for u in range(104):
            x, y, z, _ = _ray(i, f, b, 0., u, v)
            assert abs(d[v, u] - f*b/z) < 1e-10, (i, v, u)
            for j, eye in enumerate((-b, b)):
                side = 51.5 + f*(x - eye)/z
                assert abs(side - (u + (1 - 2*j)*d[v, u])) < 1e-10
                in_frame[j, v, u] = 0 <= side <= 103
                px, py, pz, _ = _ray(i, f, b, eye, side, v)
                assert pz <= z + 1e-8, (i, j, v, u, pz, z)
                same = max(abs(x - px), abs(y - py), abs(z - pz)) <= 1e-8
                assert vis[j, v, u] == (in_frame[j, v, u] and same), (i, j, v, u)
            for y2, x2 in ((v + 1, u), (v, u + 1)):
                if y2 < 56 and x2 < 104 and abs(d[v, u] - d[y2, x2]) >= 1:
                    expected[max(0, v - 1):y2 + 2, max(0, u - 1):x2 + 2] = True
    assert np.array_equal(edge, expected)
    assert in_frame[:, 4:52, 18:86].all()
    left, right = vis[:, 4:52, 18:86]
    if i < 2:
        assert not edge.any() and np.array_equal(in_frame, vis)
    else:
        assert edge[4:52, 18:86].any() and (left ^ right).sum() >= 64
        assert (left & ~right).any() and (right & ~left).any()
    if i == 3:
        assert (~left & ~right).any()
    _integral(i, images, f, b, edge)
    digest = sha256(images.astype("<f8", copy=False).tobytes(order="C")).hexdigest()
    return f, b, digest


def main():
    parser = ArgumentParser()
    parser.add_argument("--freeze", action="store_true", help="仅首次登记使用，拒绝覆盖")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("自检不得关闭 assert")
    rows = ["i,images_sha256"]
    cameras = set()
    for i in range(8):
        f, b, digest = check(i)
        cameras.add((f, b))
        rows.append(f"{i},{digest}")
    assert len(cameras) == 4
    raw = ("\n".join(rows) + "\n").encode("utf-8")
    if args.freeze:
        with _CSV.open("xb") as stream:
            stream.write(raw)
    assert _CSV.read_bytes().replace(b"\r\n", b"\n") == raw, "输入指纹失配"
    print("OK 8/8 SHA256(LF)", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
