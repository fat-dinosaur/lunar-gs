"""Independent arithmetic checks. --certificate alone only needs the Python standard library."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys


def check(test, name):
    if not test:
        raise ValueError(name)


def certify():
    """Exact bounds for the published decimal inputs, without normalizing them again."""
    rows = json.loads((Path(__file__).with_name("vectors.json")).read_text(encoding="utf8"),
                      parse_float=F)
    u = F("0.05796853"), F("0.99831841")
    upper_norm = F("1.00000005")
    check(sum(x*x for x in u) <= upper_norm**2, "norm")
    check([x["k"] for x in rows] == list(range(-7, 8)), "all sites")
    for row in rows:
        def grad(k):
            out, denom = [F(0), F(0)], F(1)
            for sign, view in zip((-1, 1), row["views"]):
                s, v = view["s"], view["v"]
                d = s[2]+v[2]
                f = (1-k)*d+k
                check(s[2] > 0 and v[2] > 0 and f > 0, "positive factors")
                denom *= f
                for i in (0, 1):
                    out[i] += sign*(-s[i]/s[2]+k*(s[i]+v[i])/(f*d))
            return out, denom

        def value(k):
            g, denom = grad(k)
            return (sum(a*b for a, b in zip(u, g))-F(".00510415")*upper_norm)*denom

        c, y, z = map(value, (F(0), F(1, 2), F(1)))
        a = 2*(c+z-2*y)
        b = z-a-c
        check(c > 0 and z > 0, "endpoint")
        if a > 0 and -2*a < b < 0:
            check(4*a*c-b*b > 0, "vertex")
        if row["k"] == 7:
            g, _ = grad(F(".18825"))
            check(sum(x*x for x in g) < F(".00510416")**2, "upper witness")
    print("Exact decimal-input minimax bracket (0.00510415, 0.00510416)")


def verify():
    import numpy as np
    from audit import run, archive
    from footprint import weights, ratio_range
    from ratio import LAWS, geometry, response, ratio, finite_bounds, directions, norm

    rows = geometry()
    result, cases = run(rows)
    archive(rows, result)
    axes = dict(**directions(rows), M=result["design"]["direction"])
    errors = {name: 0. for name in ("ray", "direction", "p_grad", "log", "area", "box", "wave")}
    def track(name, err):
        check(np.all(np.isfinite(err)), "finite")
        errors[name] = max(errors[name], float(np.max(np.abs(err))))

    def area_check(a, b, off):
        # Clip the first parallelogram by the four half-planes of the second.
        points = [np.linalg.solve(a, x) for x in [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]]
        for e in np.vstack((b, -b)):
            poly = []
            for x, y in zip(points, points[1:]+points[:1]):
                u, v = e @ (x-off)-.5, e @ (y-off)-.5
                if u <= 0.:
                    poly.append(x)
                if (u > 0.) != (v > 0.):
                    poly.append(x+u/(u-v)*(y-x))
            points = poly
        return sum(abs(np.linalg.det(np.array([x-points[0], y-points[0]])))
                   for x, y in zip(points[1:-1], points[2:]))/2.

    nodes, weights1d = np.polynomial.legendre.leggauss(14)
    grid = np.array(np.meshgrid(nodes*.5, nodes*.5)).reshape(2, -1)
    coeff = np.outer(weights1d, weights1d).ravel()*.25
    for i, row in enumerate(rows):
        for v in row["views"]:
            track("ray", v["ray_gap"])
            track("direction", v["J"] @ v["v"])
        a, b = [v["J"][:, :2] for v in row["views"]]
        for dx in (0., .01):
            _, overlap, w = weights(row, dx)
            track("area", area_check(a, b, np.array([dx, 0.]))-overlap)
        means = {}
        for key in ("J", "J_fd"):
            means[key] = np.array([coeff @ np.cos(2*np.pi*np.linalg.solve(v[key][:, :2], grid)[0])
                                   for v in row["views"]])
        w0, w1 = [weights(row, dx)[2] for dx in (0., .01)]
        for name, axis in axes.items():
            for sign in (-1, 1):
                p = sign*.01*axis
                lo, hi = finite_bounds(row, p)
                for k in np.linspace(0., 1., 17):
                    for law in ("mix", "pow"):
                        delta = ratio(row, p, law, k)[0]-ratio(row, [0., 0.], law, k)[0]
                        check(lo-1.e-13 <= delta <= hi+1.e-13, "continuous envelope")
                for name_law, spec in LAWS.items():
                    item = cases[f"{name}/{sign}/{name_law}"][i]
                    rp, grad, _ = response(row, p, *spec)
                    r0 = response(row, [0., 0.], *spec)[0]
                    for j, e in enumerate(np.eye(2)*1.e-5):
                        def log_r(q):
                            return np.log(response(row, q, *spec)[0])
                        track("p_grad", (log_r(p+e)-log_r(p-e))/2.e-5-grad[:, j])
                    for w, tag in ((w0, ""), (w1, "shifted_")):
                        rho = item[tag+"rho"]
                        track("box", (w @ rho)*r0-.4*rp)
                        check(min(rho) > 0. and max(rho) <= 1., "albedo")
                        t = item[tag+"t"]
                        check(abs(max(abs(rho/.4-1.))-t) < 1.e-10, "contrast")
                    for key, k in (("wave", "J"), ("fd_wave", "J_fd")):
                        z = item[key]
                        check(0. < z["low"] and z["high"] <= 1., "smooth material")
                        track("wave", (z["a"]+z["b"]*means[k])*r0-.4*rp)
                    # Explicit multiplicative exposure ambiguity, with exact point albedo.
                    g2 = np.exp(item["dlog"])
                    track("log", np.log(g2*r0[1]/r0[0])-np.log(rp[1]/rp[0]))
    # Flat scene may change the unknown shared exponent, even with calibrated exposure.
    x = rows[7]
    r1 = response(x, .01*axes["M"], "pow", 1.)[0]
    f0, f1 = [ratio(x, [0., 0.], "pow", t)[0] for t in (0., 1.)]
    power = (np.log(r1[1]/r1[0])-f0)/(f1-f0)
    flat = response(x, [0., 0.], "pow", power)[0]
    rho = .4*r1[0]/flat[0]
    check(0. < power < 1. and 0. < rho < 1. and max(abs(rho*flat-.4*r1)) < 1.e-14,
          "unknown-law intersection")
    print("M/1/LS point mimic, flat exponent and scalar albedo", power, rho)
    check(errors["ray"] < 1.e-8 and errors["direction"] < 1.e-7, "pose")
    check(errors["p_grad"] < 2.e-8, "slope Jacobian")
    check(max(errors[k] for k in ("box", "wave", "area", "log")) < 1.e-12, "verification")
    check(np.max(abs(ratio_range(np.array([[.2, .8], [.2, .8]]), .1, .9))) < 1.e-15,
          "identical kernel")
    print("Passed", len(cases)*len(rows), "paired cases. Max absolute discrepancies", errors)


if __name__ == "__main__":
    certify()
    if sys.argv[1:] != ["--certificate"]:
        verify()
