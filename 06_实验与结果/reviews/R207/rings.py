"""R207, finite closed paths. Uses no observations and executes no other review."""
import json
from pathlib import Path
from directed import (I, S, show, require, hull, unit, dot, norm, add, mul,
                      slope, basics, lamp, A, D, E, N, MID, BASE, SUN, VIEW)

HALF = norm(BASE)/2
THIRD = unit(*MID, 1)
NEW = lamp(0, I(".60"))
D3 = NEW[2]+THIRD[2]
PERP = I.box("-.001", ".001")
# Each tuple is (higher,lower,side,initial axial bracket).
# +1 denotes the WEST / positive-slope contrast. For each of these
# three pairs and both sides a zero of the closing displacement is required.
BRACKETS = (
    (1, 0, 1, "-29.41", "-29.35"),
    (1, 0, -1, "29.22", "29.28"),
    (0, -1, 1, "-29.28", "-29.22"),
    (0, -1, -1, "29.35", "29.41"),
    (1, -1, 1, "-23.34", "-23.15"),
    (1, -1, -1, "21.92", "22.12"),
)


def solve(u, axis, sign, y):
    """Enclose z in X=u E+y N+axis*z by intersecting fixed-point images."""
    if not sign:
        return I(0)
    a, b = dot(E, axis), dot(N, axis)
    z = sign*I.box(0, 2)
    for _ in range(10):
        r2 = (u+a*z).sq()+(y+b*z).sq()
        w = sign*2*(r2/2048).decay()
        z = I.raw(max(w.lo, z.lo), min(w.hi, z.hi))
    return z


def word(h, l, side):
    if (h, l) == (1, -1):
        return (1, -1)
    t = (h+l)*side
    return (t, -t)*67+(t,)


def advance(u, h, l, direction, y):
    # q_j^h(u)=q_j^l(v) with j=1 on a negative step, j=2 otherwise.
    idx = (direction+1)//2
    q = u+direction*HALF*solve(u, MID, h, y)
    v = q-direction*HALF*solve(q, A[idx], l, y)
    return q, v


def path(start, h, l, steps, y):
    u = start
    us, qs = [u], []
    for direction in steps:
        q, u = advance(u, h, l, direction, y)
        qs.append(q)
        us.append(u)
    return us, qs


def projected(z):
    return dot(z, E), dot(z, N)


def envelope(u, h, idx):
    """Log ratios of third to old normalized responses, including both pure laws."""
    z = solve(u, MID, h, PERP)
    pe = -(u+dot(E, MID)*z)*z/1024
    pn = -(PERP+dot(N, MID)*z)*z/1024
    p = (pe, pn)

    def g(s):
        return 1-dot(projected(slope(s)), p)
    la = g(NEW)/g(SUN[idx])
    ls = la*(D[idx]/D3)*g(add(SUN[idx], VIEW[idx]))/g(add(NEW, THIRD))
    return hull(la.log(), ls.log())


def certify(h, l, side, start_lo, start_hi):
    steps = word(h, l, side)
    bounds = []
    for end in (start_lo, start_hi):
        u = I(end)
        loop, _ = path(u, h, l, steps, PERP)
        bounds.append(loop[-1]-u)
    require((bounds[0]*bounds[1]).hi < 0, ("IVT", h, l, side, [r.ends() for r in bounds]))
    us, qs = path(I.box(start_lo, start_hi), h, l, steps, PERP)
    rays = us+qs
    max_diameter = max(x.hi-x.lo for x in rays)
    # The entire rectangle has radius below 0.5 m about its known midpoint.
    require(max_diameter < I(".99").lo, ("support", show(max_diameter)))
    require(max(x.abs().hi for x in rays) < 32*S, "field")
    high, low = [], []
    for u, v, direction in zip(us[:-1], us[1:], steps, strict=True):
        idx = (direction+1)//2
        high.append(side*envelope(u, h, idx))
        low.append(side*envelope(v, l, idx))
    high, low = sum(high)/len(steps), sum(low)/len(steps)
    mean = high-low
    require(mean.lo > I(".04").hi, ("contrast", h, l, side, mean.ends()))
    return dict(templates=[h, l], side=side, start=[start_lo, start_hi],
                length=len(steps), old_counts=[steps.count(-1), steps.count(1)],
                endpoint_displacement_m=[x.ends() for x in bounds],
                axial_range_m=hull(*rays).ends(),
                max_axial_support_width_m=show(max_diameter),
                signed_mean_lower=show(mean.lo),
                H_signed_lower=show(high.lo), L_signed_upper=show(low.hi))


def certificate():
    basics()
    require(norm(MID).hi < I(".013").lo and NEW[2].lo > I(".35").hi, "third geometry")
    certs = [certify(*args) for args in BRACKETS]
    decisions = []
    for pos, neg in zip(certs[::2], certs[1::2], strict=True):
        require(pos["templates"] == neg["templates"], "paired rings")
        bh = I(pos["H_signed_lower"])+I(neg["H_signed_lower"])
        bl = I(pos["L_signed_upper"])+I(neg["L_signed_upper"])
        diff = abs(pos["old_counts"][0]-neg["old_counts"][0])
        imbalance = I(diff)/pos["length"]
        allowance = I(".04")+imbalance   # |old log-ratio error| <= 1
        gap = bh-bl
        threshold = (bh+bl)/2
        require((bh-allowance).lo > threshold.hi > (bl+allowance).hi, "decision gap")
        decisions.append(dict(templates=pos["templates"], high_lower=show(bh.lo),
                              low_upper=show(bl.hi), threshold=show(threshold.hi),
                              noiseless_gap_lower=show(gap.lo),
                              old_ratio_imbalance=imbalance.ends(),
                              remaining_gap_for_log_one=show((gap-2*allowance).lo)))
    return dict(decisions=decisions, a3=[x.ends() for x in MID], sun3=[x.ends() for x in NEW],
                transverse_m=PERP.ends(), rings=certs,
                old_plus_new_readings=2*sum(x["length"] for x in certs),
                smallest_signed_mean_lower=min(x["signed_mean_lower"] for x in certs))


if __name__ == "__main__":
    result = json.dumps(certificate(), indent=2, sort_keys=True)+"\n"
    target = Path(__file__).with_suffix(".json")
    if target.exists():
        require(target.read_text(encoding="ascii") == result, "check archived rings")
    print(result, end="")
