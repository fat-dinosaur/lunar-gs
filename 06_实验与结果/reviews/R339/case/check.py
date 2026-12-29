"""R339. Deterministic synthetic screens. Length in m. Image in px."""
from itertools import product
from math import exp, sqrt

F = 100.0
TOL = 1e-10


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def gram(rows):
    return [[dot(a, b) for b in rows] for a in rows]


def make(u, z, alpha, color=0.8, slope=0., t=0.01, stereo=False):
    # Rows multiply independent standard normal variates: du_L, dv, dZ.
    if stereo:
        assert slope == 0
        k = F / (2 * z * z)  # baseline = 1 m
        assert 4 > (k * t)**2
        du = (sqrt(4 - (k * t)**2), 0, -k * t)
    else:
        du = (2, 0, 0)
    dv, dz = (0, 2, 0), (2 * slope, 0, t)
    assert z > 0 and t > 0
    dx = [(z * a + u * b) / F for a, b in zip(du, dz, strict=True)]
    dy = [z * a / F for a in dv]
    return u * z / F, z, gram((dx, dy, dz)), alpha, color


def screen(obj, p, camera, lam):
    x, z, cov, peak, color = obj
    u = F * (x - camera) / z
    j = ((F / z, 0, -u / z), (0, F / z, 0))
    jc = [[dot(r, c) for c in cov] for r in j]
    s = [[dot(r, c) for c in j] for r in jc]
    assert max(abs(s[i][k] - (4 if i == k else 0))
               for i, k in product(range(2), repeat=2)) < TOL
    a, b, c = s[0][0] + lam, s[0][1], s[1][1] + lam
    det = a * c - b * b
    inv = ((c / det, -b / det), (-b / det, a / det))
    cross = (jc[0][2], jc[1][2])
    beta = [dot(r, cross) for r in inv]
    offset = (p[0] - u, p[1])
    dist2 = dot(offset, [dot(r, offset) for r in inv])
    alpha = peak * exp(-dist2 / 2)
    m = z + dot(offset, beta)
    v = cov[2][2] - dot(beta, cross)
    assert 0 < v and 0 < m and 0.1 < alpha < 0.99 and dist2 < 9
    return z, m, v, alpha, color


def render(scene, p, lam, camera=0, by_m=False):
    first, last = sorted([screen(g, p, camera, lam) for g in scene],
                         key=lambda r: r[int(by_m)])
    _, m1, v1, a, c1 = first
    _, m2, v2, b, c2 = last
    w = b * (1 - a)
    mass = a + w
    assert 1 - mass > 0.001
    q = a / mass
    image = a * c1 + w * c2 + (1 - mass) * 0.1
    mean = q * m1 + (1 - q) * m2
    spread = q * v1 + (1 - q) * v2 + q * (1 - q) * (m1 - m2)**2
    return image, mass, mean, spread


def same(a, b):
    err = max(abs(a[i] - b[i]) for i in (0, 1))
    assert err < TOL
    return err


def crossings(lam):
    def order(dz, by_m=False):
        pair = (make(0, 10, 0.975, 1, 0.3), make(0, 10 + dz, 0.62, 0, -0.3))
        return render(pair, (1, 0), lam, by_m=by_m)

    center, local = order(0.1), order(0.1, True)
    assert 10 / (1 - 0.3 / 10) > 10.1 / (1 + 0.3 / 10.1)
    assert center[0] > local[0] and center[2] > local[2] and center[3] < local[3]
    pos, neg = order(1e-9), order(-1e-9)
    jumps = [pos[i] - neg[i] for i in (0, 2, 3)]
    assert abs(jumps[0] - 0.975 * 0.62 * exp(-1 / (4 + lam))) < TOL
    assert min(jumps[0:2]) > 0.2 and jumps[2] < -0.01
    print("center / by_m", center, local, "jumps", jumps)


def escape(lam):
    def pair(a, b, z=11, t=0.01):
        return make(0, 10, a, t=t), make(0, z, b, t=t)

    scenes = [pair(0.5, 0.95), pair(0.95, 0.5),
              pair(0.5, 0.95, z=10.01), pair(0.5, 0.95, t=0.001)]
    for p in product(range(-1, 2), repeat=2):
        base, swap, move, thin = [render(g, p, lam) for g in scenes]
        for alt in (swap, move, thin):
            same(base, alt)
            assert alt[3] < base[3]
        assert swap[2] < base[2] < 11 and move[2] < base[2]
        assert abs(base[3] - thin[3] - 0.000099) < TOL
        if p == (0, 0):
            print("base / swap / move / thin", base, swap, move, thin)


def stereo(lam):
    def pairing(r):
        return [make(u, F / (u - v), 0.7, stereo=True)
                for u, v in zip((0, 2), r, strict=True)]

    crossed, smooth = pairing((-9, -10)), pairing((-10, -9))
    for camera, grid in ((0, range(-1, 4)), (1, range(-11, -7))):
        records = []
        for p in product(grid, range(-1, 2)):
            a, b = [render(g, p, lam, camera) for g in (crossed, smooth)]
            records.append((same(a, b), a[3], b[3], a[3] / b[3], abs(a[2] - b[2])))
        print("camera", camera, "N", len(records), "ranges err, Lx, Ls, Lx/Ls, dmean")
        print([(min(k), max(k)) for k in zip(*records)])
        assert min(row[3] for row in records) > 2.6
        assert max(row[4] for row in records) > 0.2


if __name__ == "__main__":
    for width in (0, 0.3):
        print("lambda =", width)
        crossings(width)
        escape(width)
        stereo(width)
