"""R207. Independent checks on the nominal views and a continuum of new viewing slopes."""
import json
from pathlib import Path
from directed import (I, S, R, show, require, add, sub, dot, norm, mul, slope, hull,
                      basics, lamp, A, D, BASE, SUN, VIEW)

B = tuple(map(slope, SUN))
W = tuple(slope(add(s, v)) for s, v in zip(SUN, VIEW))
G = sub(sub(W[1], B[1]), sub(W[0], B[0]))
C = -dot(G, BASE)
require(C.lo > 0, "sign")


def quad(a):
    return dot(G, a).sq()/C


def top(*xs):
    return I.raw(max(t.lo for t in xs), max(t.hi for t in xs))


def remainder(x, y):
    b = R*top(norm(x), norm(y))
    return R*norm(sub(x, y))*b/(1-b)


def old():
    basics()
    parts = [remainder(*B), remainder(*W), (quad(A[0])-quad(A[1])).abs()/512]
    mismatch = sum(parts)
    flat = (D[1]/D[0]).log()
    require(mismatch.hi < I(".000714").lo and flat.hi < I(".00121").lo, "old mismatch")
    require(2*norm(BASE).hi < I("1.58").lo, "padding")
    fmax = (66*(G[0].abs()+G[1].abs())).sq()/C/2048
    rmax = top(*(R*norm(sub(b, w))/(1-R*top(norm(b), norm(w))) for b, w in zip(B, W)))
    log61 = 2*I(2).log()+I("1.525").log()
    spans = (fmax+2*(rmax+I(".0092")), fmax+D[1].log()+I(".0174"),
             fmax+2*(rmax+I(".00963")), fmax+D[1].log()+I(".01998"))
    require(fmax.hi < I("1.372835").lo and all(x.hi < log61.lo for x in spans), "range")
    require(spans[0].hi < I("1.47538").lo and spans[1].hi < I("1.78954").lo, "old spans")
    return dict(G=[x.ends() for x in G], minus_G_dot_base=C.ends(),
                quadratic_coefficient=(1/(1024*C)).ends(),
                remainder_upper=[show(x.hi) for x in parts], mismatch_upper=show(mismatch.hi),
                flat_ratio=flat.ends(), F_upper=show(fmax.hi), log61_lower=show(log61.lo),
                original_then_extended_log_spans=[show(x.hi) for x in spans]), mismatch


def support(terms, sign):
    """Upper bound for sign*sum coeff log(1-vector.p), |p| <= R."""
    parts = [(sign*factor, v) for factor, v in terms]
    k = sum((norm(v)/(1-R*norm(v))).sq() for factor, v in parts if factor < 0)
    # terms consist of two plus and two minus logarithms
    answers = []
    for t in (0, sign, -sign):
        h = (t*R, I(0))
        val = I(0)
        grad = (I(0), I(0))
        for factor, v in parts:
            denom = 1-dot(h, v)
            grad = sub(grad, mul(factor/denom, v))
            if t:
                val += factor*denom.log()
        x = val-dot(h, grad)+k*(R.sq()+dot(h, h))/2+R*norm(sub(grad, mul(k, h)))
        answers.append(x.hi)
    return min(answers)


def repeat(i, light):
    terms = [(1, slope(light)), (-1, slope(add(light, VIEW[i]))),
             (-1, B[i]), (1, W[i])]
    return support(terms, 1), support(terms, -1)


def slope_box(i, r):
    # A Euclidean ball is enclosed by its component box, but norm(da) <= r below.
    box = tuple(x+I.box(-r, r) for x in A[i])
    upper = 1/(1+norm(box).sq()).sqrt()
    require(upper.lo > R.hi and norm(box).hi < I(".5").lo, "new visibility")
    require((2*(norm(BASE)+r)).hi < 2*S, "new padding")
    return box, upper


def drift(i, light, r, box, upper):
    """Bound new minus nominal LS and F drift by retaining the linear cancellation."""
    v = VIEW[i]
    w = slope(add(light, v))
    height = light[2]+upper
    wnew = mul(1/height, add(light[:2], mul(upper, box)))
    # wnew-w = upper/height*(a-A[i])+(upper-vz)/height*(A[i]-w)
    beta = upper/height
    rad = (upper-v[2]).abs()*norm(sub(A[i], w))/height
    du = beta*r+rad
    # M=GG'/C has eigenvalues 0,|G|^2/C.
    linear = top(beta, (beta-dot(G, G)/C).abs())*r + rad
    k = R*top(norm(wnew), norm(w))
    quadratic = dot(G, G)/C*r*(2*norm(A[i])+r)/512
    return R*linear+R*du*k/(1-k)+quadratic


def cover(i, arc, r, mismatch):
    box, upper = slope_box(i, r)
    leaves = []

    def visit(lo, hi, depth):
        t = lamp(arc, I.raw(lo, hi))
        require(t[2].lo > R.hi, "sun visibility")
        up, down = repeat(i, t)
        old_dist = (D[i]/(t[2]+VIEW[i][2])).log().abs()
        tau = max(up, down)-old_dist.lo//2
        new_D = t[2]+upper
        # Interval lower bound for dist(log D3, [log D1,log D2]).
        width = max(0, (D[0]/new_D).log().lo, (new_D/D[1]).log().lo)
        err = drift(i, t, r, box, upper)
        span_cost = up+down+2*err.hi+mismatch.hi-width
        if tau < I(".03770").lo and span_cost < I(".079").lo:
            leaves.append((lo, hi, depth, tau, span_cost))
            return
        require(depth < 19, ("split", i, arc, show(lo), show(hi), show(tau), show(span_cost)))
        mid = (lo+hi)//2
        visit(lo, mid, depth+1)
        visit(mid, hi, depth+1)

    visit(I("-.82").lo, I(".82").hi, 0)
    require(all(x[1] == y[0] for x, y in zip(leaves, leaves[1:])), "coverage")
    return dict(view=i+1, arc=arc+1, slope_radius=show(r.lo),
                cells=len(leaves), max_depth=max(x[2] for x in leaves),
                original_tau_upper=show(max(x[3] for x in leaves)),
                new_span_minus_width_upper=show(max(x[4] for x in leaves)))


def two_new_lights():
    # Arbitrary same positive kernels at each site for both new lights.
    east, west = (lamp(0, I(x)) for x in ("-.75", ".75"))
    require(east[2].lo > I(".35").hi and west[2].lo > I(".35").hi, "new suns")
    radius = I(".5")+2*norm(A[0])
    # Endpoints of the absolute east coordinate, direction reversed on east site.
    xs = I(32)-radius, I(32)+radius
    mag = hull(*(x*(x.sq()/2048).decay() for x in (*xs, I(32))))
    pe = mag*I.box(0, radius.sq()/2048).decay()/512
    pn = I.box(-radius, radius)*(xs[0].sq()/2048).decay()/512

    def envelope(q):
        p = (q*pe, pn)
        def g(s):
            return 1-dot(slope(s), p)
        la = g(west)/g(east)
        ls = la*g(add(east, VIEW[0]))/g(add(west, VIEW[0]))
        return hull(la.log(), ls.log())
    diff = envelope(1)-envelope(-1)
    require(diff.lo > I(".15").hi, "two-light separation")
    return dict(radius_outer_m=show(radius.hi), abs_contrast=diff.ends())


def certificate():
    legacy, mismatch = old()
    return dict(old=legacy, two_new_lights=two_new_lights(), covers=[cover(i, arc, I(radius), mismatch)
                for i, radius in enumerate((".02", ".04")) for arc in range(2)])


if __name__ == "__main__":
    result = json.dumps(certificate(), indent=2, sort_keys=True)+"\n"
    target = Path(__file__).with_suffix(".json")
    if target.exists():
        require(target.read_text(encoding="ascii") == result, "check archived cones")
    print(result, end="")
