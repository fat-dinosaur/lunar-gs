"""Independent LS dictionary proof by integer interval bounds on 125 x 33 proposals."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

from certify import AXES, LEVELS, lit, D, box, bounds, gaussian, parameters, sample


def offsets(axis):
    for x, y in product(axis, repeat=2):
        z = gaussian(lit(x), lit(y))
        yield x, y, z*lit(F(1, 2))  # G


def rounded(x, y, g, a, b, d):
    t = g.scale(8*d)+lit(F(a*x+b*y, 8))
    values = [round(F(z, D)) for z in (t.l, t.h)]
    assert values[0] == values[1]
    return values[0]


def winner(n=2):
    cams = [box(*c, n) for c in parameters()]

    @lru_cache(None)
    def observation(j, x, y, h):
        assert abs(h) <= 160
        return sample(cams[j], x, y, lit(F(h, 8)))

    rows = []
    for axis in AXES:
        points = list(offsets(axis))
        contenders = {}
        for a, b, d in product(LEVELS, repeat=3):
            shifts = [rounded(x, y, g, a, b, d) for x, y, g in points]
            for h in range(-16, 17):
                im = [[observation(j, x, y, off+4*h) for (x, y, _), off in zip(points, shifts)]
                      for j in range(2)]
                contenders[a, b, d, h] = bounds(im, n)
        key = (0, 0, -2, 0)
        floor = min(x[2] for x in contenders.values())
        _, hi, _ = contenders.pop(key)
        lo = min(x[0] for x in contenders.values())
        assert lo > hi and len(contenders) == 4124
        rows.append(dict(axis=len(axis), subdivisions=n, tested=1+len(contenders),
                         winner_upper=hi/D, others_lower=lo/D, rms_floor=floor/D,
                         margin_floor=(lo*lo-hi*hi)/(2*D*D)))
    return rows


if __name__ == "__main__":
    for record in winner():
        print(record)
