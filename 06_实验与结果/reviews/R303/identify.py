"""R303. Exact moment recovery from three affine projections. Standard library only."""

from fractions import Fraction as F
from itertools import product
from math import comb


DIRECTIONS = ((1, 0), (0, 1), (1, 1))
VIEWS = ((1, 1), (-1, -2), (2, 3))
APERTURES = (F(1, 3), F(1, 4))


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F())


def mv(a, v):
    return tuple(dot(row, v) for row in a)


def mm(a, b):
    return tuple(mv(tuple(zip(*b)), row) for row in a)


def inverse(a):
    (x, y), (z, t) = a
    s = F(1) / (x * t - y * z)
    return ((t * s, -y * s), (-z * s, x * s))


def symmetric(d):
    x, y, z = (d[a] for a in DIRECTIONS)
    r = F(z - x - y, 2)
    return ((x, r), (r, y))


def normal_moment(indices, cov):
    """Wick pairing for zero-mean Gaussian slope errors."""
    if not indices:
        return 1
    return sum(cov[indices[0]][indices[j]]
               * normal_moment(indices[1:j] + indices[j + 1:], cov)
               for j in range(1, len(indices)))


def even_convolution(x, y):
    """Even moments through degree six, both laws symmetric and independent."""
    return tuple(sum(comb(2 * n, 2 * j) * x[j] * y[n - j]
                     for j in range(n + 1)) for n in range(4))


def cumulants(m):
    _, s, t, u = m
    return s, t - 3 * s**2, u - 15 * t * s + 30 * s**3


def observe(a, eta, model):
    """Forward generator via conditional Gaussian raw moments, then finite pixel."""
    s, b, v, t = model
    l = tuple(i + eta * j for i, j in zip(a, b))
    c = (*a, eta)
    # Conditional variance as a polynomial in two random slope components.
    terms = [((), dot(l, mv(s, l)) + dot(c, mv(t, c)))]
    terms += [((i,), 2 * eta * w) for i, w in enumerate(mv(s, l))]
    terms += [((i, j), eta**2 * s[i][j]) for i, j in product(range(2), repeat=2)]
    powers = {(): F(1)}
    raw = [1]
    for scale in (1, 3, 15):
        new = {}
        for seq, value in powers.items():
            for extra, weight in terms:
                key = tuple(sorted(seq + extra))
                new[key] = new.get(key, 0) + value * weight
        powers = new
        raw.append(scale * sum(w * normal_moment(k, v) for k, w in new.items()))
    u, v = [tuple((j * width / 2)**(2 * n) / (2 * n + 1) for n in range(4))
            for j, width in zip(a, APERTURES)]
    pixel = even_convolution(u, v)
    measured = even_convolution(raw, pixel)
    return tuple(y - x for x, y in zip(cumulants(pixel), cumulants(measured)))


def data(model):
    return {a: {dot(a, q): observe(a, dot(a, q), model) for q in VIEWS}
            for a in DIRECTIONS}


def quadratic(points):
    """Lagrange interpolation in ascending powers of eta."""
    p = [F(0)] * 3
    assert len(points) == 3
    for t, value in points.items():
        j, k = (i for i in points if i != t)
        factor = value / ((t - j) * (t - k))
        for i, x in enumerate((j * k, -j - k, 1)):
            p[i] += factor * x
    return p


def recover(profiles):
    fits = {a: [quadratic({eta: m[k] / eta**(2 * k) for eta, m in obs.items()})
                for k in range(3)] for a, obs in profiles.items()}
    for order in range(3):
        assert len({f[order][2] for f in fits.values()}) == 1
        assert fits[1, 1][order][1] == fits[1, 0][order][1] + fits[0, 1][order][1]
    total, m, n = [symmetric({a: f[k][0] / scale for a, f in fits.items()})
                   for k, scale in enumerate((1, 12, 360))]
    b = mv(inverse(m), tuple(fits[a][1][1] / 24 for a in DIRECTIONS[:2]))
    s = mm(mm(m, inverse(n)), m)
    v = mm(mm(inverse(s), m), inverse(s))
    sb = mv(s, b)
    tz = tuple(fits[a][0][1] / 2 - sb[i] for i, a in enumerate(DIRECTIONS[:2]))
    zz = fits[1, 0][0][2] - dot(b, sb) - sum(mm(s, v)[i][i] for i in range(2))
    t = tuple((total[i][0] - s[i][0], total[i][1] - s[i][1], tz[i])
              for i in range(2)) + ((*tz, zz),)
    return s, b, v, t


def main():
    truth = (
        ((2, F(1, 2)), (F(1, 2), 1)),
        (F(1, 3), F(-1, 4)),
        ((F(1, 4), F(1, 16)), (F(1, 16), F(1, 8))),
        ((F(1, 3), F(1, 30), F(-1, 24)),
         (F(1, 30), F(1, 4), F(1, 12)),
         (F(-1, 24), F(1, 12), F(1, 5))),
    )
    profiles = data(truth)
    estimate = recover(profiles)
    assert estimate == truth
    print("9 corrected (k2,k4,k6) triples: exact recovery of S,b,V,T")
    print("a=(1,0), eta=1:", *(str(v) for v in profiles[1, 0][1]))
    for slope in (F(0), F(1, 4)):
        def pair(width):
            return (((1, 0), (0, width)), (F(1, 3), 0), ((slope, 0), (0, 0)),
                    ((1, 0, 0), (0, 3 - width, 0), (0, 0, 1)))
        assert pair(1) != pair(2) and data(pair(1)) == data(pair(2))
    print("rank zero and rank one: both indistinguishable pairs verified")


if __name__ == "__main__":
    main()
