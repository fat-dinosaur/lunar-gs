"""Independent rational rendering and scene construction for piecewise linear profiles."""
from fractions import Fraction as Q
from random import Random


def ray(p, s, delta):
    x, t, h, k, g, f = p
    return x-s*h+delta, t-s*k+delta


def measure(parts, s, delta, edges):
    """Integrate brightness by projected segment clipping, without cumulative moments."""
    means = []
    for l, r in zip(edges, edges[1:]):
        amount = covered = Q(0)
        for p in parts:
            a, b = ray(p, s, delta)
            if b <= a:
                raise ValueError("projection not strictly increasing")
            u, v = max(l, a), min(r, b)
            if u < v:
                g, f = p[4:]
                mid = g+(f-g)*((u+v)/2-a)/(b-a)
                amount += (v-u)*mid
                covered += v-u
        if covered != r-l:
            raise ValueError("incomplete field")
        means.append(amount/(r-l))
    return means


def interpolate(parts, x):
    a = b = Q(0)
    for x0, x1, h0, h1, g0, g1 in parts:
        if x < x0:
            break
        alpha = (min(x, x1)-x0)/(x1-x0)
        avg = g0+(g1-g0)*alpha/2
        a += avg*alpha*(x1-x0)
        b += avg*alpha*(h1-h0)
        if x <= x1:
            return h0+alpha*(h1-h0), a, b
    raise ValueError("requested point outside test field")


def inverse(parts, s, delta, u):
    for p in parts:
        l, r = ray(p, s, delta)
        if l <= u <= r:
            return p[0]+(u-l)*(p[1]-p[0])/(r-l)
    raise ValueError("no preimage")


def reconstruct(events):
    """Continuous piecewise linear heights, with binary material segments."""
    nodes = sorted(events)
    parts = []
    for (x, h, a, b), (y, k, c, d) in zip(nodes, nodes[1:]):
        midx, midh = x+c-a, h+d-b
        if x < midx:
            parts.append((x, midx, h, midh, Q(1), Q(1)))
        if midx < y:
            parts.append((midx, y, midh, k, Q(0), Q(0)))
    return parts


def verify_witness(model, z):
    assert model.witness(z)
    events = model.positions(z)
    parts = reconstruct(events)
    for i, (x, t, h, k, g, f) in enumerate(parts):
        assert 0 <= min(g, f) <= max(g, f) <= 1
        assert abs(h-k) <= model.L*(t-x) and t > x
        if i:
            assert x == parts[i-1][1] and h == parts[i-1][3]
    for x, h, a, b in events:
        assert interpolate(parts, x)[0] == h
    for s, shift, edges, means, ids in model.views:
        direct = measure(parts, s, shift.at(z), edges)
        assert all(l <= y <= u for y, (l, u) in zip(direct, means))
    return parts


def encode(model, parts, shifts):
    """Express an independently constructed physical scene in the LP variables."""
    point = [None]*len(model.box)

    def setvar(expr, value):
        if expr.a:
            (idx, coef), = expr.a.items()
            assert coef == 1 and expr.c == 0
            if point[idx] is not None:
                assert point[idx] == value
            point[idx] = value
        else:
            assert expr.c == value

    for (_, shift, *_), actual in zip(model.views, shifts, strict=True):
        setvar(shift, actual)
    _, basea, baseb = interpolate(parts, Q(0))
    for (u, s, delta), (_, h, a, b) in zip(model.geometry, model.events):
        x = inverse(parts, s, delta.at(point), u)
        height, alpha, beta = interpolate(parts, x)
        setvar(h, height)
        setvar(a, alpha-basea)
        setvar(b, beta-baseb)
    assert None not in point
    return point


def generated(count=120, seed=27101):
    rng = Random(seed)
    knots = list(map(Q, [-8, -4, -2, -1, 0, 1, 2, 4, 8]))
    for j in range(count):
        heights = [Q(0)]*len(knots)
        heights[4] = Q(rng.randint(-4, 4), 8)
        for i in (3, 2, 1, 0, 5, 6, 7, 8):
            k = i-1 if i > 4 else i+1
            heights[i] = heights[k]+(knots[i]-knots[k])*Q(rng.randint(-4, 4), 8)
        parts = []
        for i, (x, y) in enumerate(zip(knots, knots[1:])):
            g, f = (Q(rng.randint(0, 10), 10) for _ in range(2))
            parts.append((x, y, heights[i], heights[i+1], g, f))
        views, shifts = [], []
        for s in (Q(0), Q((-1)**j), Q(-3*(-1)**j, 2))[:2+j%2]:
            shift = Q(rng.randint(-1, 1), 20) if s else Q(0)
            shifts.append(shift)
            edges = [Q(-1), Q(rng.randint(-1, 1), 8) if s else Q(0), Q(1)]
            values = measure(parts, s, shift, edges)
            eps = Q(1, 200)
            views.append(dict(s=str(s), shift=["-1/20", "1/20"] if s else [0, 0],
                              edges=list(map(str, edges)),
                              mean=[[str(z-eps), str(z+eps)] for z in values]))
        queries = [dict(x=0, a=0, b="1/2", w="1/2"),
                   dict(x="3/4", a="1/8", b="-1/4", w="1/2")]
        yield dict(H=1, L="1/2", views=views, queries=queries), parts, shifts


def hidden_wave():
    # A signed subpixel height change with zero mean, viewed on a genuine gray ramp.
    x = [Q(k, 4) for k in range(5)]
    a = [Q(0), Q(1, 8), Q(0), Q(-1, 8), Q(0)]
    g = [Q(1, 4)+t/2 for t in x]
    scenes = []
    for h in ([Q(0)]*5, a):
        parts = [(x[i], x[i+1], h[i], h[i+1], g[i], g[i+1]) for i in range(4)]
        scenes.append(parts)
    views = [Q(-3, 2), Q(-1), Q(0), Q(1), Q(3, 2)]
    for s in views:
        assert measure(scenes[0], s, Q(0), [Q(0), Q(1)]) == [Q(1, 2)]
        assert measure(scenes[1], s, Q(0), [Q(0), Q(1)]) == [Q(1, 2)]
    energy = sum((t-x)*(h*h+h*k+k*k)/3 for x, t, h, k, g0, g1 in scenes[1])
    assert energy == Q(1, 192)
    return dict(views=list(map(str, views)), pixel_mean="1/2", peak_difference="1/8",
                integrated_gain_possible=[str(-energy), str(energy)])
