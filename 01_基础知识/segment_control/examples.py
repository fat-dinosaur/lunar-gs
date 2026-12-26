"""Fixed stress cases. No image, altimeter or previous experimental data."""
from dataclasses import asdict
from fractions import Fraction
from math import prod

from bounds import bounds, chain
from certify import certify
from closure import Empty, Model, Work, functional


def bracket(result, den=1):
    return [str(Fraction(v, den)) for v in
            (result.lower, result.low.value, result.high.value, result.upper)]


def inspect(p, q, den, B=None, branches=0):
    w = Work()
    result = bounds(p, q, B, branches=branches, work=w)
    for z in (result.low, result.high):
        assert all(abs(z.labels[i]-z.labels[j]) <= d for i, j, d in p.edges)
        assert all(z.labels[i] in a for i, a in enumerate(p.heights))
        assert sum(r[a.index(t)] for r, a, t in zip(
            p.costs, p.heights, z.labels, strict=True)) == z.cost
        assert B is None or z.cost <= B
        assert sum(a*b for a, b in zip(z.labels, q, strict=True)) == z.value
    naive = [sum(f(w*z for z in r) for w, r in zip(q, p.heights, strict=True)) for f in (min, max)]
    return dict(marginal=[str(Fraction(x, den)) for x in naive],
                bounds=bracket(result, den), denominator=den, work=asdict(w),
                attained_costs=[result.low.cost, result.high.cost], exact=result.exact)


def winners(p):
    z = [h[c.index(min(c))] for h, c in zip(p.heights, p.costs, strict=True)]
    return sum(abs(z[i]-z[j]) > d for i, j, d in p.edges)


def simple():
    out = {}
    n = 16
    links = [(i, i+1, 1) for i in range(n-1)]
    p = Model([(0, 8)]*n, links, [(i % 2, 1-i % 2) for i in range(n)])
    mean, den = functional([1]*n)
    q, d = functional([1]*8+[0]*8, [0]*8+[1]*8)
    g, v = bounds(p, mean, 8), bounds(p, q, 8)
    assert (g.lower, g.upper, v.lower, v.upper) == (0, 8*den, 0, 0)
    assert winners(p) == 15
    out["coherent"] = dict(mean=inspect(p, mean, den, 8), difference=inspect(p, q, d, 8),
                           local_winner_bad_edges=winners(p))
    try:
        bounds(p, q, 7)
    except Empty:
        out["coherent"]["budget_7"] = "empty"
    else:
        raise AssertionError("incompatible budget admitted")
    # Opposite slopes. No edge can bridge the two modes.
    tilt = Model([(i, 40-i) for i in range(n)], links)
    end_q, end_d = functional([0]*(n-1)+[1], [1]+[0]*(n-1))
    r = bounds(tilt, end_q)
    assert (r.lower, r.upper) == (-15, 15)
    out["opposite_tilts"] = inspect(tilt, end_q, end_d)
    # Under a shared max cost <= 1 both modes survive. A sum budget discards one.
    may = Model([(0, 8)]*n, links, [(0, 1)]*n)
    original = bounds(may, mean)
    wrong_sum = bounds(may, mean, 1, branches=None)
    wrong_clip = bounds(Model([(0,)]*n, links), mean)
    assert original.upper == 8*den and wrong_sum.upper == wrong_clip.upper == 0
    out["false_certainty"] = dict(true_max_budget=bracket(original, den),
                                  unlicensed_sum=bracket(wrong_sum, den),
                                  top1=bracket(wrong_clip, den))
    # Every site can attain its own upper label, but not all at once.
    many = Model([(0, 1)]*10, links[:9], [(0, 1)]*10)
    u, d = functional([1]*10)
    out["shared"] = inspect(many, u, d, 3)
    assert bounds(many, u, 3, branches=None).upper == chain(many, u, 3).upper == 3
    # Nonseparable chain cost. Adjacent unequal labels cost one each.
    transition = [((0, 1), (1, 0))]*9
    l = Model([(0, 1)]*10, links[:9])
    e = [1]+[0]*8+[-1]
    out["transition"] = dict(ignore=bracket(bounds(l, e)), exact=bracket(chain(l, e, 0, transition)))
    assert out["transition"]["exact"] == ["0"]*4
    # Unsupported optimum of the Lagrange relaxation.
    tiny = Model([(0, 1, 4)], [], [(0, 1, 2)])
    gap = bounds(tiny, [1], 1)
    closed = bounds(tiny, [1], 1, branches=1)
    assert gap.upper == 2 and gap.high.value == 0 and closed.exact and closed.upper == 1
    out["dual_gap"] = dict(root=bracket(gap), one_split=bracket(closed),
                           chain=bracket(chain(tiny, [1], 1)))
    confirmed = dict(model_covered=True, witnesses_valid=True)
    out["decisions"] = dict(
        mean_tol_3=certify(g, den, 3, **confirmed)["status"],
        mean_tol_4=certify(g, den, 4, **confirmed)["status"],
        mean_at_0_tol_4=certify(g, den, 4, estimate=0, **confirmed)["status"],
        mean_tol_4_radius_1=certify(g, den, 4, radius=1, **confirmed)["status"],
        unknown_support=certify(v, 8, 0)["status"],
        root_tol_half=certify(gap, 1, Fraction(1, 2), **confirmed)["status"],
        split_tol_half=certify(closed, 1, Fraction(1, 2), **confirmed)["status"])
    assert list(out["decisions"].values()) == [
        "impossible_at_tolerance", "certified_within_model", "impossible_at_tolerance",
        "undecided", "reject_missing_coverage", "undecided", "certified_within_model"]
    return out


def grid(side=32):
    # Checkerboard favours alternating low and high peaks. Two local sublevels
    # in each peak permit within-mode relief. Only coherent modes satisfy all slopes.
    points = [(i, j) for i in range(side) for j in range(side)]
    n = len(points)
    edges = [(i*side+j, u*side+v, 1) for i, j in points
             for u, v in ((i+1, j), (i, j+1)) if u < side and v < side]
    base = [(i//5+j//5) % 2 for i, j in points]
    h = [(z, z+1, z+9, z+10) for z in base]
    parity = [(i+j) % 2 for i, j in points]
    costs = [(2*x, 3, 2-2*x, 5) for x in parity]
    p = Model(h, edges, costs)
    a, b = [[int((i-16)**2+(j-x)**2 <= 11**2) for i, j in points] for x in (12, 19)]
    mass, den = functional(a)
    diff, d = functional(a, b)
    assert winners(p) == len(edges)
    output = dict(shape=[side, side], sites=n, labels_per_site=4, edges=len(edges),
                  assignment_count_bits=prod(len(r) for r in p.heights).bit_length(),
                  mass=sum(a), overlap=sum(i*j for i, j in zip(a, b, strict=True)),
                  local_winner_bad_edges=winners(p), scenarios={})
    for name, q, divisor in (("mean", mass, den), ("difference", diff, d)):
        for B in (None, n, n+64):
            output["scenarios"][name+"_"+str(B)] = inspect(p, q, divisor, B)
        # At budget n only the two coherent base modes can be afforded.
        nominal = sum(x*y for x, y in zip(q, base, strict=True))
        z = bounds(p, q, n)
        assert z.lower <= nominal <= nominal+9*sum(q) <= z.upper
        if z.exact:
            assert (z.lower, z.upper) == (nominal, nominal+9*sum(q))
    return output
