"""Frozen artificial geometry, aggregate readings and separate constructive witnesses."""
from fractions import Fraction as Q
from itertools import product

from area import q, exact

TARGET = Q(1, 8), Q(1, 8)
D = ((Q(0), Q(0)), (Q(1), Q(0)), (Q(-1, 2), Q(1)), (Q(-1, 2), Q(-1)))
FRAMES = (
    ((1, 0, "-1/2", "1/2"), (0, 1, "-1/2", "1/2")),
    ((1, 0, "-5/4", "13/4"), (0, 1, -1, 1)),
    ((0, 1, "-5/4", "13/4"), (1, "1/2", -1, 1)),
    ((0, -1, "-5/4", "13/4"), (1, "-1/2", -1, 1)),
)
MAIN = (0, 1, 2, 3)
PAIR = (0, 2)


def case(ids=MAIN, pair=False, **changes):
    cams = []
    for i in ids:
        mean = "18/25" if not i else "69/1250" if pair else "9/125"
        cam = dict(s=[a+b for a, b in zip(TARGET, D[i])], mean=mean, frame=FRAMES[i],
                   shift="1/100", radius="1/40", tail="1/1000", error="1/1000")
        cams.append(dict(cam, **changes))
    return exact(dict(H="9/4", L=["9/40", "7/40"], target=cams[0], sources=cams[1:]))


def band(trim, ids=MAIN):
    w = q(trim)
    h = Q(1, 2)
    boxes = {1: [-h+w, h, -h, h], 2: [-h, h, -h+w, h], 3: [-h, h, -h, h-w]}
    return exact(dict(upper=Q(54, 125)+w*Q(19, 20),
                      boxes=[boxes[i] for i in ids[1:]],
                      weights=[Q(1, len(ids)-1)]*(len(ids)-1)))


def lobe(i, bad=False):
    tri = [(Q(-1, 100), Q(0)), (Q(1, 50), Q(1, 200)), (Q(1, 200), Q(1, 50))]
    for _ in range(i):
        tri = [(-y, x) for x, y in tri]
    if bad and i:
        return [(Q(9, 10), tri), (Q(1, 10), [(20+x, y) for x, y in tri])]
    return [(1, tri)]


def patch(x, y, radius, mean, increments):
    out = []
    for (i, j), diff in zip(product((-1, 0), repeat=2), increments, strict=True):
        out.append((x+i*radius, x+(i+1)*radius, y+j*radius, y+(j+1)*radius, mean+q(diff)))
    return out


def world(ids=MAIN, pair=False, kind="high"):
    bad = kind == "sidelobe"
    c = Q(69, 1250) if pair else Q(9, 125)
    base = c if kind == "high" or 0 not in ids else Q(0)
    z, p = 0, (0, 0)
    tiles = []
    if 0 in ids:
        center = base+(Q(18, 25)-base)*Q(100, 81)
        tiles += patch(0, 0, Q(9, 20), center, ["-1/20", "1/25", "3/100", "-1/50"])
        if kind == "high":
            z, p = 2, (Q(1, 20), Q(-1, 20))
            for i in ids[1:]:
                x, y = D[i]
                tiles += patch(3*x, 3*y, Q(1, 10), base,
                               ["-3/125", "3/250", "21/1000", "-9/1000"])
        elif kind == "low":
            omitted = next(i for i in MAIN[1:] if i not in ids)
            wx, wy = {1: (Q(-1, 5), Q(0)), 2: (Q(1, 10), Q(-3, 20)),
                      3: (Q(1, 10), Q(3, 20))}[omitted]
            k = 1+(wx+wy)/8
            p = wx/k, wy/k
        elif not bad:
            raise ValueError("unknown world")
    return exact(dict(z=z, p=p, chart=TARGET, base=base, tiles=tiles,
                      psfs=[lobe(i, bad) for i in ids]))
