"""PT01 deterministic synthetic checks. No data files needed to generate the report."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import geometry
import integrals
import moments


def check(ok):
    if not ok:
        raise ArithmeticError("PT01 synthetic check failed")


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=3e-13, atol=3e-14)


def pinhole_jets():
    q = np.array(moments.Q0, float)
    a = np.array(moments.A, float)
    t = float(moments.T0)
    x = q/(1+t*(a@q))
    r = a@x
    d = 1-t*r
    j = np.eye(2)/d+t*np.outer(x, a)/d**2
    ell = t*a/d
    pt = x*r/d**2
    jt = np.eye(2)*r/d**2+np.outer(x, a)*(1/d**2+2*t*r/d**3)

    def sym(matrix, b):
        v = matrix[:, :, None]*b
        return v+v.transpose(0, 2, 1)

    h = sym(j, ell)
    ht = sym(jt, ell)+sym(j, a/d**2)
    u = j[:, :, None, None]*ell[None, None, :, None]*ell
    third = 2*(u+u.transpose(0, 2, 1, 3)+u.transpose(0, 3, 2, 1))
    return q, a, x, t, d, ell, j, h, third, pt, jt, ht


def local_tests():
    q, a, x, t, d, ell, j, h, third, pt, jt, ht = pinhole_jets()
    gc = np.array([1+x[1], x[0]-1])/8
    hc = np.array([[0., .125], [.125, 0.]])
    z = geometry.coefficients(j, h)
    close(z["grad_log_area"], 3*ell)
    close(z["center"], 4*j@ell)
    close(z["equal_ground_weight"], d**3)
    close(z["equal_ground_center"], j@ell)
    r = geometry.height_terms(j, h, third, pt, jt, ht, gc, hc)
    close(r["velocity"], -q*(a@q)/(1+t*(a@q))**2)
    close([r["bias2"], r["height_bias2"]], [25/512, 13/64])
    close(r["path_drift_rate"], 4*(1+2*t*(a@q))*a)
    close(r["source_center_rate"], 4*(jt@ell+j@(a/d**2)))
    close(r["path_center_rate"],
          4*((jt+h@r["velocity"])@ell+j@((1+2*t*(a@q))*a)))
    check(np.linalg.norm(r["source_center_rate"]-r["path_center_rate"]) > .01)

    # General affine re-expression of the image plane, including orientation reversal.
    m = np.array([[1., .5], [1., -1.5]])
    js = np.stack([j, m@j])
    hs = np.stack([h, np.einsum("ij,jkl->ikl", m, h)])
    batch = geometry.coefficients(js, hs)
    close(batch["raw_drift"], np.stack([4*ell]*2))
    close(batch["center"][1], m@batch["center"][0])
    close(batch["equal_ground_weight"][1], d**3/abs(np.linalg.det(m)))
    close(geometry.coefficients(m, np.zeros_like(h))["center"], np.zeros(2))
    return dict(point_value2=float(r["bias2"]), point_derivative2=float(r["height_bias2"]),
                reflected_image_basis=True, source_and_path_rates_checked=True)


def anisotropic_test():
    # Integrate the actual first-order density polynomial using Gaussian quadrature.
    j = np.array([[1., .25], [-.5, 1.5]])
    h = np.array([[[.7, .25], [.25, -.25]], [[.5, -1.], [-1., .125]]])
    s = np.array([[1.5, .25], [.25, .75]])
    ds = np.array([[[.25, -.13], [.3, .15]], [[.3, .15], [-.2, .7]]])
    out = geometry.coefficients(j, h, S=s, grad_S=ds)
    nodes, weights = np.polynomial.hermite_e.hermegauss(4)
    for mode in ("raw", "center", "equal_ground_center"):
        b = np.zeros(2) if mode == "raw" else out[mode]
        result = np.zeros(2)
        for i, x in enumerate(nodes):
            for k, y in enumerate(nodes):
                v = np.linalg.cholesky(s)@np.array([x, y])
                hv = h@v
                sv = ds@v
                dual = np.linalg.solve(s, v)
                score = dual@np.linalg.solve(j, .5*hv@v-b)
                score += .5*(dual@sv@dual-np.trace(np.linalg.solve(s, sv)))
                if mode == "equal_ground_center":
                    score -= np.trace(np.linalg.solve(j, hv))
                result += weights[i]*weights[k]*v*score/(2*np.pi)
        close(result, out["raw_drift"] if mode == "raw" else np.zeros(2))
    try:
        geometry.coefficients(j, h, S=np.diag([1., -1.]))
    except ValueError:
        return True
    raise ArithmeticError("invalid covariance accepted")


def quadrature(exact):
    result = {}
    for inv_s in (16, 32, 64, 128):
        sigma = 1./inv_s
        base = integrals.perspective(sigma, n=18)
        coarse = integrals.perspective(sigma, n=12)
        step_check = integrals.perspective(sigma, n=18, step=1e-13)
        for name, val in base.items():
            coeff = {p: np.array([float(Q(x)) for x in exact[name][str(p)]]) for p in (2, 4, 6)}
            p = 2 if np.any(coeff[2]) else 4
            # These numerical checks do not set a rigorous quadrature error bound.
            check(np.max(abs(val-coarse[name])) < 1e-14)
            check(np.max(abs(val-step_check[name])) < 1e-14)
            to_six = sum(coeff[k]*sigma**k for k in coeff)
            check(np.max(abs(val-to_six)) < 1e4*sigma**8+1e-14)
            obj = result.setdefault(name, dict(power=p, scaled={}, error={}))
            obj["scaled"][str(inv_s)] = [round(float(x), 7) for x in val/sigma**p]
            obj["error"][str(inv_s)] = [float(f"{x:.7g}") for x in val]
            if inv_s == 128:
                check(np.max(abs(val/sigma**p/coeff[p]-1)) < .002)
                orders = np.log2(abs(prev[name]/val))
                check(np.max(abs(orders-p)) < .02)
                obj["last_orders"] = [round(float(v), 5) for v in orders]
        prev = base
    return result


def run():
    shear = moments.shear()
    pinhole = moments.pinhole()
    check(shear["cubic_center"]["4"] == ["3/4", "3"])
    check(shear["pixel_center"]["2"] == ["0", "0"])
    check(pinhole["raw"]["2"] == ["25/512", "13/64"])
    check(pinhole["projected_mean"]["2"] == ["75/2048", "39/256"])
    for key in ("center", "equal_ground_mean", "weight"):
        check(pinhole[key]["2"] == ["0", "0"] and "0" not in pinhole[key]["4"])
    return dict(scope="PT01 synthetic only", pair=["point_or_pixel_bias", "fixed_q_t_derivative"],
                shear=shear, pinhole_exact=pinhole, pinhole_quadrature=quadrature(pinhole),
                sampling=integrals.sampling(), local=local_tests(),
                pixel_mass_jet_checked=True, anisotropic_gaussian_moments=anisotropic_test())


def compare(a, b):
    if isinstance(a, dict):
        check(set(a) == set(b))
        for k, v in a.items():
            compare(v, b[k])
    elif isinstance(a, list):
        check(len(a) == len(b))
        for x, y in zip(a, b):
            compare(x, y)
    elif isinstance(a, float):
        np.testing.assert_allclose(a, b, rtol=3e-6, atol=1e-14)
    else:
        check(a == b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    start = perf_counter()
    evidence = run()
    dst = Path(__file__).with_name("synthetic.json")
    if args.save:
        dst.write_text(json.dumps(evidence, sort_keys=True, indent=2, allow_nan=False)+"\n",
                       encoding="utf-8", newline="\n")
    else:
        compare(evidence, json.loads(dst.read_text(encoding="utf-8")))
    print("PT01 verified, seconds", round(perf_counter()-start, 3))
