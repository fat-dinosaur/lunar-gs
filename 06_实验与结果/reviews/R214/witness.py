"""Fixed pure LS counterexample using vertical sections and ray bisection.

No imports from the optimization programs. The material and the two shifts are
fixed for all quadrature orders. Outputs are numerical, not interval arithmetic.
"""

from pathlib import Path
import math
import json
import numpy as np

HERE = Path(__file__).resolve().parent
R = 16.0
D = 0.5
C = 2.272
LIGHT_STRIP = 2.153
assert 1 < LIGHT_STRIP < C
CENTER = 32.0


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def directions():
    raw = json.loads(
        (HERE.parents[2] / "04_月球数据" / "ratio_geometry" / "vectors.json").read_text(
            encoding="utf-8-sig"
        )
    )
    (entry,) = [r for r in raw if r["k"] == 0]
    g = entry["views"][0]
    v = unit(np.array(g["v"]))
    s = unit(np.array(g["s"]))
    normal = unit(np.array([0.0, 63.0, -77.0]))
    delta = normal @ s
    t = normal * delta + np.cross(np.array([1.0, 0.0, 0.0]), normal) * np.sqrt(
        1 - 0.75**2 - delta**2
    )
    lamps = np.array([t + [0.75, 0.0, 0.0], t + [-0.75, 0.0, 0.0]])
    assert max(abs(np.linalg.norm(lamps, axis=1) - 1)) < 2e-15
    return v, lamps


V, LAMPS = directions()


def pure(x, y):
    # Projected inputs. Solve z=terrain(u+a*z) in [0,2].
    lo = np.zeros(np.broadcast_shapes(x.shape, y.shape))
    hi = lo + 2
    for _ in range(48):
        z = (lo + hi) / 2
        X = x + z * V[0] / V[2]
        Y = y + z * V[1] / V[2]
        positive = 2 * np.exp(-(X * X + Y * Y) / 2048) > z
        lo = np.where(positive, z, lo)
        hi = np.where(positive, hi, z)
    normals = unit(np.stack([X * z / 1024, Y * z / 1024, np.ones_like(X)], axis=-1))
    i = normals @ LAMPS.T
    e = (normals @ V)[..., None]
    assert np.min(i) > 0 and np.min(e) > 0
    return i / (i + e) * (1 + V[2] / LAMPS[:, 2])


def evaluate(n):
    u, w = np.polynomial.legendre.leggauss(n)
    area = math.pi * R * R

    def section(center, a, b):
        # x=center+R sin(theta), separately for each limiting disc.
        lo = math.asin((a - center) / R)
        hi = math.asin((b - center) / R)
        t = 0.5 * ((hi - lo) * u + hi + lo)
        x = center + R * np.sin(t[:, None])
        h = R * np.cos(t)
        y = h[:, None] * u
        return np.einsum("i,j,ijk->k", w * h * h * (hi - lo) / 2, w, pure(x, y)) / area

    def window(c, high):
        middle = c + D / 2
        overlap = section(c + D, c + D - R, middle) + section(c, middle, c + R)
        full = [section(t, t - R, t + R)[j] for j, t in enumerate([c, c + D])]
        full[1 - high] += (C - 1) * (full[1 - high] - overlap[1 - high])
        return np.array(full)

    west = window(-CENTER, 1)
    east = window(CENTER, 0)
    # Inside the east overlap: y in [-4,9], width one next to shifted left edge.
    y = 2.5 + 6.5 * u[:, None]
    x = CENTER + D - np.sqrt(R * R - y * y) + (1 + u) / 2
    assert np.max((x - CENTER) ** 2 + y * y) <= R * R
    assert np.max((x - CENTER - D) ** 2 + y * y) <= R * R
    strip = np.einsum("i,j,ijk->k", w, w, pure(x, y)) * 6.5 * 0.5 / area
    east += (LIGHT_STRIP - 1) * strip
    side = area - 2 * R**2 * math.acos(D / (2 * R)) + 0.5 * D * math.sqrt(4 * R**2 - D**2)
    a = 1 + (C - 1) * side / area
    hill = np.log(np.stack((west, east)))
    flat = np.log(np.array([[1.0, a], [a, 1.0]]))
    # Compare log readings after per-lamp exposure centering. Construct common data.
    gain = (flat - hill).mean(axis=0)
    data = 0.5 * (flat + hill + gain)
    worst = max(np.max(np.abs(data - flat)), np.max(np.abs(data - hill - gain)))
    assert worst < 0.009997
    dy = (hill[0] - hill[1]) - (flat[0] - flat[1])
    assert abs(4 * worst - np.max(np.abs(dy))) < 1.0e-14
    print(n, dy, worst)
    return dict(order=n, delta_y=dy.tolist(), ln_gain=gain.tolist(), max_noise=float(worst))


if __name__ == "__main__":
    assert __debug__
    result = [evaluate(n) for n in (16, 32, 64, 128)]
    assert np.ptp([r["delta_y"] for r in result], axis=0).max() < 1.0e-10
    path = HERE / "witness.json"
    if path.exists():
        for r, s in zip(result, json.loads(path.read_text("utf8")), strict=True):
            assert r.keys() == s.keys() and r["order"] == s["order"]
            for k in r:
                np.testing.assert_allclose(r[k], s[k], rtol=0.0, atol=1.0e-12)
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
