"""R210. Old-camera slack for the transverse phase obstruction, two bounds."""
import json
import sys
from boxes import Geometry, I, HERE, add, sub, mul, decay, hull, need
from coarse import norm, matnorm


def certify():
    geo = Geometry(".3")
    b, c = geo.incidence[:2]
    w, z = geo.scattering[:2]
    R = decay(I(".5"))/16

    def differential(u, v):
        t = R*hull(norm(u), norm(v)).hi()
        return t*R*norm(sub(u, v))/(1-t)

    linear = R*norm(sub(sub(b, c), sub(w, z)))
    total = linear+differential(b, c)+differential(w, z)
    need((total/2+I(".001")).b < I(".01").a, "old-view slack")

    # Cross-check the same old pair without log derivatives.
    k = I("1.019")
    def poly(a, b, c, d):
        g = sub(mul(k, add(c, d)), add(a, b))
        m = [(a[i]*b[j]+a[j]*b[i]-k*(c[i]*d[j]+c[j]*d[i]))/2
             for i, j in ((0, 0), (0, 1), (1, 1))]
        return 1-k+R*norm(g)+R.sq()*matnorm(m)

    pair = poly(b, z, c, w), poly(c, w, b, z)
    need(max(a.b for a in pair) < 0 and (k.sqrt()+I(".0004")).b < I("1.01").a,
         "quadratic cross-check")
    return dict(linear=linear.fmt()[1], log_spread=total.fmt()[1],
                single=(total/2).fmt()[1], quadratic_upper=[a.fmt()[1] for a in pair])


if __name__ == "__main__":
    text = json.dumps(certify(), indent=2, sort_keys=True)+"\n"
    out = HERE/"offset.json"
    if sys.argv[1:] == ["--create"]:
        with out.open("x", encoding="ascii", newline="\n") as f:
            f.write(text)
    elif sys.argv[1:]:
        raise SystemExit("use --create once or no arguments")
    need(out.read_text(encoding="ascii") == text, "offset certificate")
    print(text.strip())
