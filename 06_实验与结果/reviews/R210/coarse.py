"""Uniform contact-free counterexample at coarse resolution. Standard library only."""
import json
import sys
from boxes import Geometry, I, HERE, S, ZERO, ONE, decay, dot, sub, add, mul, need


def norm(x):
    return (x[0].sq()+x[1].sq()).sqrt()


def matnorm(entries):
    xx, xy, yy = entries
    return ((xx+yy).absmax()+norm((xx-yy, 2*xy)))/2


def design(lam, h_min, h_max, left=".565", right=".225", eta=".01"):
    geo = Geometry(lam)
    low, high = I(h_min), I(h_max)
    k = I(left), I(right)
    d = k[0]-k[1]
    base = I(eta)
    eta_min = 1-base-(k[1]/d)*(1/decay(2*d/low)-1)
    need(base.a > 0 and eta_min.a > 0, "packet positivity")
    cross = [2*(geo.b[0]-geo.b[2]), 2*(geo.b[2]-geo.b[1])]
    need(all(0 < x.a and x.b < low.a for x in cross), "one-column transfers")

    # H is the height in image 3 ray coordinates.
    R = decay(I(".5"))/16
    A = norm(geo.projectors[2])
    inv = 1/(1-A*R)
    P = R*inv
    N = I(2)*inv*inv*inv/1024
    grad_conversion = A*R.sq()*inv
    diff = N*high/2+grad_conversion
    fields = [geo.projectors, geo.incidence, geo.scattering]
    bounds = []
    linear = []
    residual = []
    for j in (0, 1):
        # log(L_j^S/L_3^S), normalized, with projection Jacobians.
        terms = [(c, j, 1) for c in fields[:2]]+[(fields[2], 2, 1)]
        signed = [(sg, vec[which]) for vec, ix, _ in terms for sg, which in ((1, ix), (-1, 2 if ix == j else j))]
        g = tuple(-sum(s*v[i] for s, v in signed) for i in (0, 1))
        quad = matnorm([-sum(s*v[a]*v[b] for s, v in signed) for a, b in ((0,0),(0,1),(1,1))])
        rem = ZERO
        for _, v in signed:
            r = R*norm(v)
            rem += r*r*r/(3*(1-r))
        response = R.sq()*quad/2+rem

        # Log of the multiplicative mass factor, as function of a finite slope.
        t = d*P
        den = 1-(k[j]/d)*(1/decay(t)-1)
        need(den.a > 0, "mass factor")
        second = k[j]*k[1-j]/(den.sq()*decay(t))
        mass = k[j]*diff+second*P.sq()/2
        b = add(g, (k[j], ZERO))
        linear.append(b)
        residual.append(response+mass)
        bounds.append(dict(first_order=(R*norm(b)).fmt()[1], second_and_tail=response.fmt()[1],
                           mass_error=mass.fmt()[1], total=(R*norm(b)+response+mass).fmt()[1]))

    # Columns 1 and 2 use the right and left endpoint slopes respectively.
    pair = (R*norm(sub(*linear)) + norm(linear[0])*high*2*inv/1024+sum(residual))
    worst = max([pair.b]+[(R*norm(b)+r).b for b,r in zip(linear,residual)])
    need(worst < I(".04").a, "noise boxes")
    return dict(lam=lam, step=[h_min, h_max], parameters=[left, right, eta],
                max_steps=[x.fmt()[1] for x in cross], right_packet_min=eta_min.fmt()[0],
                height_slope=P.fmt()[1], height_hessian=N.fmt()[1], slope_error=diff.fmt()[1],
                old_vs_new=bounds, old_vs_old=pair.fmt()[1], worst=I.raw(worst, worst).fmt()[1])


def certify():
    return dict(middle=design(".5", ".79", "3"), original=design(".3", "1.11", "3"))


if __name__ == "__main__":
    out = HERE/"coarse.json"
    text = json.dumps(certify(), indent=2, sort_keys=True, allow_nan=False)+"\n"
    if sys.argv[1:] == ["--create"]:
        with out.open("x", encoding="ascii", newline="\n") as f:
            f.write(text)
    elif sys.argv[1:]:
        raise SystemExit("use --create once or no arguments to check")
    need(out.read_text(encoding="ascii") == text, "coarse bounds")
    print(text.strip())
