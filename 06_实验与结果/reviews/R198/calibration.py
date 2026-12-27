"""Supplement to R198. Clear denominators and bound a quadratic on a disk."""
from certify import (
    D, I, S, V, Q, P, R, D0, M, HERE, by_east, check, east_min, hull, inc,
    log_ratios, norm, radial, slope_coeff, width,
)
import json
import sys


def positive_part(x):
    return I(max(D(0), x.a), max(D(0), x.b))


def quad(v, w, f, r, g):
    """Upper bound (1-vp)(1-wp)-g(1-fp)(1-rp) over |p|<=R."""
    lx, ly = (g*(a+b)-c-d for a, b, c, d in zip(f, r, v, w))
    xx = v[0]*w[0] - g*f[0]*r[0]
    yy = v[1]*w[1] - g*f[1]*r[1]
    xy = (v[0]*w[1]+v[1]*w[0]-g*(f[0]*r[1]+f[1]*r[0]))/2
    # Choose a positive scalar. Even a nonoptimal choice gives a certificate.
    length = norm((lx, ly))
    k0 = length/(2*R)
    if length.a > D("0.1"):
        k0 += (xx*lx.sq()+2*xy*lx*ly+yy*ly.sq())/length.sq()
    k = I(max(D("0.01"), k0.b))
    a, c = k-xx, k-yy
    det = a*c-xy.sq()
    if a.a <= 0 or det.a <= 0:
        return None
    return 1-g+k*R.sq()+(c*lx.sq()+2*xy*lx*ly+a*ly.sq())/(4*det)


def side(t, reverse, threshold):
    j, k = (t, S) if reverse else (S, t)
    w = -width(t) if reverse else width(t)
    a, b = slope_coeff(j), slope_coeff(k)
    g = (threshold+positive_part(w)).exp()
    bound = 1-g+R*norm([g*x-y for x, y in zip(a, b)])
    if bound.b < 0:
        return "L", bound.b
    c, d = slope_coeff(j, True), slope_coeff(k, True)
    g = (threshold+positive_part(-w)).exp()
    bound = quad(b, c, a, d, g)
    if bound is not None and bound.b < 0:
        return "LS", bound.b
    return None


def certify_sides(threshold, outside=False):
    todo = [(I("-.816"), I(".816"))]
    if outside:
        todo = [(I("-.816"), I("-.5375")), (I("-.537"), I(".816"))]
    n = 0
    counts = {"L": 0, "LS": 0}
    margin = None
    while todo:
        lo, hi = todo.pop()
        j = by_east(I(lo.a, hi.b))
        p, m = (side(j, rev, threshold) for rev in (False, True))
        if p and m:
            for name, upper in (p, m):
                counts[name] += 1
                if margin is None or upper > margin:
                    margin = upper
            n += 1
        else:
            check((hi-lo).a > D("1e-10"), "inconclusive at " + str(I(lo.a, hi.b).fmt()))
            mid = (lo+hi)/2
            check(mid.a == mid.b, "inexact bisection")
            todo += [(lo, mid), (mid, hi)]
    return dict(cells=n, count=counts, polynomial_upper=I(margin).fmt()[1],
                excess_upper=threshold.fmt()[1])


def witness(x):
    t = by_east(x)
    check(width(t).a > 0, "flat upper endpoint")
    baseline = log_ratios(t, I(0), I(0))[1]
    left, right = [], []
    divisions = 64
    for k in range(-divisions, divisions):
        q = I(k, k+1) * I(Q.b) / divisions
        left += list(log_ratios(t, P, q))
        right += list(log_ratios(t, -P, q))
    positive = hull(*left)-baseline
    negative = hull(*right)-baseline
    exact_pos = hull(*log_ratios(t, R, I(0)))-baseline
    exact_neg = hull(*log_ratios(t, -R, I(0)))-baseline
    check(negative.b < 0 and exact_neg.b < 0 and positive.a > D(".04"), "known witness")
    return dict(east=x.fmt(), base=baseline.fmt(),
                positive=positive.fmt(), negative=negative.fmt(),
                actual_slope_pos=exact_pos.fmt(), actual_slope_neg=exact_neg.fmt())


def point_design(x):
    # Aim at the slope parallel to the horizontal illumination difference.
    t = by_east(x)
    dv = [S[i]-t[i] for i in range(2)]
    h = [u/norm(dv) for u in dv]
    p, q = [R*c for c in h]
    delta = inc(t, p, q)-inc(S, p, q)
    baseline = log_ratios(t, I(0), I(0))[1]
    check(width(t).a > 0, "flat LS maximum")
    gap = hull(*log_ratios(t, p, q))-baseline
    # A ray through X=-32*h on the bump has intersection -X on the pit after reflection.
    z = 2*I("-.5").exp()
    u = [-32*h[i]-z*V[i]/V[2] for i in range(2)]
    xe, xn = [abs(u[i]+I(-2, 2)*V[i]/V[2]) for i in range(2)]
    check(u[0].b < -2 and xe.a > 30 and xe.b < 34 and xn.b < 3, "opposite-surface ray")
    opp_p = -I(east_min(I(30), I(34), I(3)).a, R.b)
    opp_q = I(-3, 3)/512
    opposite = hull(*log_ratios(t, opp_p, opp_q))-baseline
    check(gap.a > D(".043624137") and opposite.b < 0, "ideal rays")
    return dict(east=x.fmt(17), incidence_gap=delta.fmt(17), base=baseline.fmt(17),
                west_ray=[a.fmt() for a in u], slope=[a.fmt() for a in (p, q)],
                positive=gap.fmt(), opposite=opposite.fmt(),
                success_radius_strict=((gap-I(".04"))/2).fmt()[0])


def exact():
    low, high = I(".537"), I(".5375")
    x = I(low.a, high.b)
    j = by_east(-x)
    threshold = I(".04362413")
    outside = certify_sides(threshold, outside=True)
    reverse = side(j, True, threshold)
    check(reverse is not None and width(j).a > 0, "reversed gap")
    a, b = slope_coeff(S), slope_coeff(j)
    g = (threshold+width(j)).exp()
    below = 1-g+(g*a[0]-b[0])*I("-.038", ".035")+(g*a[1]-b[1])*I("-.038", ".038")
    check(below.b < 0, "off-axis slopes")
    check((R.sq()-I(".035").sq()).root().b < D(".015"), "northern range")

    p, q = I(".035", ".038"), I("-.015", ".015")
    i, e = inc(j, p, q), inc(V, p, q)
    du = -63*x/(M*(1-x.sq()-D0.sq()).root())
    dn = 77*du/63
    di = du+p-dn*q
    flat = V[2]*du/(j[2]*(j[2]+V[2]))
    L, LS = di/i-flat, e*di/(i*(i+e))-flat
    speed = -du-R*norm((I(1), dn))
    check(L.b < 0 < LS.a and speed.a > 0, "slope monotonicity")

    def contact(r):
        t = by_east(-r)
        return S[2]-t[2]-R*norm([S[k]-t[k] for k in range(2)])

    check(contact(low).b < 0 < contact(high).a, "contact bracket")
    for _ in range(56):
        mid = (low+high)/2
        val = contact(mid)
        if val.a > 0:
            high = mid
        elif val.b < 0:
            low = mid
        else:
            break
    check(contact(low).b < 0 < contact(high).a, "root enclosure")
    root = I(low.a, high.b)
    t = by_east(-root)
    gap = -log_ratios(t, I(0), I(0))[1]
    slack = width(t)-radial(t)-(gap-I(".08"))
    check(gap.a > threshold.b and slack.a > 0, "attainment at equality")
    return dict(outside=outside, local_reverse=[reverse[0], I(reverse[1]).fmt()[1]],
                below=below.fmt()[1], L_derivative=L.fmt(), LS_derivative=LS.fmt(),
                root_derivative_lower=speed.fmt()[0], root_design=point_design(-root),
                excess=gap.fmt(17), critical_delta=((gap-I(".04"))/2).fmt(17),
                equality_slack_lower=slack.fmt()[0])


def result():
    return dict(upper=certify_sides(I(".043624138")), footprint=witness(I("-.537")),
                point=point_design(I("-.537268438")), sharp=exact())


if __name__ == "__main__":
    text = json.dumps(result(), indent=2, sort_keys=True, allow_nan=False)+"\n"
    output = HERE / "calibration.json"
    if sys.argv[1:] == ["--check"]:
        check(output.read_text(encoding="utf8") == text, "supplement changed")
        print("R198 calibration verified")
    elif sys.argv[1:] == ["--write"]:
        output.write_text(text, encoding="utf8", newline="\n")
    elif sys.argv[1:]:
        raise SystemExit("use --write, --check, or no flags")
    else:
        print(text, end="")
