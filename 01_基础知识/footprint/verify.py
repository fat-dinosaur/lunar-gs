"""Synthetic-only regression checks. Run as a separate, single-threaded Python process."""
import os

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre
from threadpoolctl import threadpool_info

from footprint import FootprintGrid, integrate, major_diameter_m

HERE = Path(__file__).resolve().parent
DATUM = 1737400.
R = DATUM-600.
ANCHOR = R*np.array([.48, .64, .60])
B = np.array([.24, -.32])
H = np.array([[.009, .002], [.002, .005]])
CENTER = np.array([.37, -.89])
OFFSETS = np.array([[3., 4.], [-3., -4.], [0., 5.], [-5., 0.]])


def need(ok, message):
    if not ok:
        raise AssertionError(message)


def near(a, b, tol=2.e-8):
    np.testing.assert_allclose(a, b, rtol=0., atol=tol)


def grid(z, step=1., **kwargs):
    origin = kwargs.pop("origin_xy_m", np.array(z.shape[::-1])*(-.5*step)+.5*step)
    return FootprintGrid(z, anchor_xyz_m=ANCHOR, origin_xy_m=origin, step_xy_m=(step, step),
                         height_kind="radial", projection="ortho", **kwargs)


def predict(g, d=8., **kwargs):
    result = integrate(g, center_xy_m=kwargs.pop("center_xy_m", CENTER), diameter_m=d, **kwargs)
    need(result["ok"], result)
    return result


def synthetic_plane():
    # Independent inverse construction: grid ordinates on a specified plane of radial heights.
    # Convert an angular-plane position to a point on its ray at prescribed radius.
    spacing = np.array([[.81, -.14], [.11, -.74]])
    origin = -spacing @ np.array([26., 26.])
    row, col = np.mgrid[0:53, 0:53]
    q = origin + np.stack([col, row], axis=-1) @ spacing.T
    slope = B.copy()
    answer = []
    for axes in ("ENU", "ESU"):
        sign = np.array([1., 1. if axes == "ENU" else -1.])
        shear = np.array([.31, -.17])*sign
        u = np.zeros_like(row, dtype=float)
        for _ in range(32):
            xy = q - u[..., None]*shear
            angular = xy*R/(R+u[..., None])
            z = -598.75 + np.sum(angular*(slope*sign), axis=-1)
            u = (DATUM+z)/np.sqrt(1.+np.sum(angular**2, axis=-1)/R**2)-R
        for kind, image in [("up", u), ("radial", z)]:
            g = FootprintGrid(image, anchor_xyz_m=ANCHOR, origin_xy_m=origin, step_xy_m=spacing,
                              height_kind=kind, shear_xy=shear, axes=axes)
            direction = ANCHOR+np.array([-.8, .6, 0.])*CENTER[0]+np.array([-.36, -.48, .8])*CENTER[1]
            near(g.xy_from_direction(direction*2.7), CENTER*sign)
            out = predict(g, center_xy_m=CENTER*sign, guard_m=5., offsets_xy_m=OFFSETS*sign)
            errors = []
            for dx, item in zip(np.vstack(([0., 0.], OFFSETS)), [out]+out["offsets"]):
                ref = -598.75 + float((CENTER+dx) @ slope)
                for name in ("center_m", "disc_m", "gaussian_m"):
                    near(item[name], ref)
                    errors.append(abs(item[name]-ref))
            for name, half in [("shifted_center", 5.), ("disc", 4.), ("gaussian", 6.), ("guarded_disc", 9.),
                               ("guarded_gaussian", 11.), ("disc_shifted_mean", 5.),
                               ("gaussian_shifted_mean", 5.)]:
                ref = -598.75 + float(CENTER @ slope)
                near(out["bounds_m"][name], [ref-.4*half, ref+.4*half])
            answer.append(dict(axes=axes, kind=kind, max_error_m=max(errors),
                               nominal_m=out["disc_m"], bounds=out["bounds_m"]["guarded_gaussian"]))
    return answer


def curves():
    results = []
    for mode in ("moment", "fwhm"):
        sigma = 8./(4 if mode == "moment" else math.sqrt(8*math.log(2)))
        variance = sigma**2*(1-4.5/math.expm1(4.5))
        center = -597. + B @ CENTER + .5*CENTER @ H @ CENTER
        disc = center + .5*np.trace(H)*4.
        gaussian = center + .5*np.trace(H)*variance
        previous = None
        for step in (1., .5, .25):
            v = np.arange(-16., 16.+step/2, step)
            x, y = np.meshgrid(v, v)
            p = np.stack([x, y], axis=-1)
            z = -597. + p @ B + .5*np.sum((p @ H)*p, axis=-1)
            out = predict(grid(z, step), sigma_mode=mode, curvature_bound_per_m=float(np.linalg.eigvalsh(H)[1]))
            err = np.array([out["center_m"]-center, out["disc_m"]-disc, out["gaussian_m"]-gaussian])
            need(np.max(abs(err)) <= out["interpolation_bound_m"]+1.e-10, "curvature bound")
            if previous is not None:
                need(np.max(abs(err[1:])) < previous*.30, "convergence")
            previous = np.max(abs(err[1:]))
            results.append(dict(mode=mode, step_m=step, disc_error_m=err[1], gauss_error_m=err[2],
                                p1_bound_m=out["interpolation_bound_m"], exact_gauss_m=gaussian,
                                exact_disc_m=disc, gl_only_bound_m=out["gaussian_gl_bound_m"]))
    return results


def kink():
    # Independent adaptive 1D integration over vertical disk chords of a sharp ridge.
    y, x = np.mgrid[-30:31, -30:31]
    m = grid(-600.+.7*abs(x)+.2*y)
    errors, mass, gl = [], [], []
    for d, cx in [(.17, 0.), (1., .25), (4., 0.), (4., 2.), (7.2, -1.6), (20., .111)]:
        out = predict(m, d, center_xy_m=(cx, 0.))
        for mode in ("disc", "gaussian"):
            s = d/4
            r = d/2 if mode == "disc" else 3*s
            def integrand(angle):
                half = r*math.cos(angle)
                if mode == "disc":
                    weight = 2*half
                else:
                    weight = (math.sqrt(2*math.pi)*s*math.erf(half/(math.sqrt(2)*s)) *
                              math.exp(-.5*(r*math.sin(angle)/s)**2))
                return .7*abs(cx+r*math.sin(angle))*weight*half
            norm = math.pi*r*r if mode == "disc" else math.tau*s*s*(-math.expm1(-4.5))
            pts = [math.asin(-cx/r)] if abs(cx) < r else []
            area, _ = quad(integrand, -math.pi/2, math.pi/2, points=pts, epsabs=1.e-13, epsrel=1.e-12)
            err = abs(out[mode+"_m"] - (-600.+area/norm))
            need(err <= 1.e-9, ("kink", mode, d, err))
            errors.append(err)
            mass.append(out["mass_relative_error"][mode])
            gl.append(out["gaussian_gl_bound_m"])
    return dict(cases=len(errors), max_error_m=max(errors), max_mass_error=max(mass),
                max_gaussian_gl_bound_m=max(gl))


def polar(z, center, radius, nr, nt, gaussian):
    """Reference integration by polar product quadrature. Does not call the triangle mesh."""
    t, w = roots_legendre(nr)
    phi = (np.arange(nt)+.5)*math.tau/nt
    cs, sn = np.cos(phi), np.sin(phi)
    r = .5*(t+1)*radius
    weights = w*r
    if gaussian:
        weights *= np.exp(-4.5*(r/radius)**2)
    means = []
    for block in np.array_split(r, 8):
        x = center[0]+block[:, None]*cs+(z.shape[1]-1)/2
        y = center[1]+block[:, None]*sn+(z.shape[0]-1)/2
        j, i = np.floor(x).astype(int), np.floor(y).astype(int)
        dx, dy = x-j, y-i
        sample = ((1.-np.maximum(dx, dy))*z[i, j]+np.minimum(dx, dy)*z[i+1, j+1]
                  +np.maximum(0., dx-dy)*z[i, j+1]+np.maximum(0., dy-dx)*z[i+1, j])
        means.extend(np.mean(sample, axis=1))
    return float(np.average(means, weights=weights))


def rough():
    y, x = np.mgrid[-24:25, -24:25]
    z = -601.+np.sin(x*.73+y*.4)+.3*np.cos(x*y*.11)+.01*x**2-.2*y
    out = predict(grid(z), 9.6, offsets_xy_m=OFFSETS)
    result = {}
    for mode, radius in [("disc", 4.8), ("gaussian", 7.2)]:
        values = [polar(z, CENTER, radius, nr, nt, mode == "gaussian")
                  for nr, nt in ((96, 768), (384, 3072))]
        exact = out[mode+"_m"]
        need(abs(values[1]-exact) < 2.e-6, "independent quadrature")
        result[mode] = dict(value_m=exact, coarse_error_m=values[0]-exact, fine_error_m=values[1]-exact)
        low, high = out["bounds_m"][mode+"_shifted_mean"]
        for v in out["offsets"]:
            need(low <= v[mode+"_m"] <= high, "shift bounds")
    return result


def extremal():
    # Single high vertex outside the disc. The exact D/2 extremum occurs at a cut edge.
    z = np.zeros((31, 31))
    z[15, 19] = 10.
    out = predict(grid(z), 6.8, center_xy_m=(0., 0.), guard_m=1.)
    for name, maximum in [("disc", 4.), ("guarded_disc", 10.), ("gaussian", 10.)]:
        lo, hi = out["bounds_m"][name]
        # Check the outward allowance separately from the geometric extremum.
        need(lo <= 0 and hi >= maximum, "outward bounds")
        allowance = math.sqrt(2)*1.e-9*(1+10*math.sqrt(2))
        near([lo, hi], [-allowance, maximum+allowance], 1.e-12)
    # A surface invisible to centre and rim samples can carry a full-height internal peak.
    z[15, 19], z[16, 16] = 0., 7.
    second = predict(grid(z), 8., center_xy_m=(0., 0.))
    near(second["bounds_m"]["disc"], [0., 7.])
    near(second["center_m"], 0.)
    near(second["disc_m"], 7/(16*math.pi))
    return dict(edge_nominal=out["bounds_m"]["disc"], edge_guard=out["bounds_m"]["guarded_disc"],
                interior=second["bounds_m"]["disc"], interior_disc_m=second["disc_m"])


def failures():
    z = np.full((41, 41), -600.)
    ct = (0., 0.)
    out = {}

    def reject(label, model, reason, xy=ct, **params):
        v = integrate(model, center_xy_m=xy, diameter_m=8., **params)
        need(not v["ok"] and v["reason"] == reason, (label, v))
        need(all(v[k] is None for k in ("disc_m", "center_m", "gaussian_m", "bounds_m"))
             and not v["offsets"], label)
        out[label] = v["reason"]

    reject("empty", grid(z, valid=np.zeros(z.shape, dtype=bool)), "empty")
    reject("exact_tangency", grid(z), "boundary_or_missing", (14., 0.))
    reject("outside", grid(z), "outside_or_multiple", (29., 0.))
    bad = z.copy()
    bad[22, 23] = np.nan
    reject("interior_nan", grid(bad), "boundary_or_missing")
    bad = z.copy()
    bad[20, 26] = np.inf
    reject("gaussian_only", grid(bad), "boundary_or_missing")
    mask = np.ones(z.shape, dtype=bool)
    mask[27, 27] = False
    m = grid(z, valid=mask)
    predict(m, center_xy_m=ct)
    reject("diagonal_hole_in_guard", m, "boundary_or_missing", guard_m=3.)
    reject("offset_extends_guard", m, "boundary_or_missing", offsets_xy_m=[(0., 3.)])
    reject("fwhm_larger", m, "boundary_or_missing", sigma_mode="fwhm")
    yy, xx = np.mgrid[-20:21, -20:21]
    fold = FootprintGrid(2.*xx, anchor_xyz_m=ANCHOR, origin_xy_m=(-20., -20.), step_xy_m=(1., 1.),
                         shear_xy=(1., 0.))
    reject("fold", fold, "fold_or_degenerate")
    for name, invalid in [
            ("singular", lambda: grid(z, step=0.)),
            ("mask_dtype", lambda: grid(z, valid=mask.astype(int))),
            ("bad_diameter", lambda: predict(m, d=-3.)),
            ("bad_guard", lambda: predict(m, guard_m=-.1)),
            ("undefined_direction", lambda: m.xy_from_direction(ANCHOR)),
            ("invalid_incidence", lambda: major_diameter_m(2.e4, .0001, -.1))]:
        try:
            invalid()
        except ValueError:
            out[name] = "ValueError"
        else:
            raise AssertionError(name)
    return out


def artificial_scale():
    # Fictional length and incidence; no ephemeris or observations.
    d = major_diameter_m(30000., .0004, .8)
    near(d, 15.)
    y, x = np.mgrid[-130:131, -130:131]
    grid_up = FootprintGrid(np.zeros_like(x), anchor_xyz_m=ANCHOR, origin_xy_m=(-130., -130.),
                            step_xy_m=(1., 1.))
    near(grid_up.xy_from_direction(ANCHOR), (0., 0.))
    out = []
    for guard, mode in [(0., "moment"), (10., "moment"), (50., "moment"),
                        (100., "moment"), (50., "fwhm")]:
        v = predict(grid_up, d, center_xy_m=(0., 0.), guard_m=guard, sigma_mode=mode,
                    offsets_xy_m=[(guard, 0.), (0., -guard)])
        # Up=0 is tangent, so radial height increases with distance.
        exact = math.hypot(R, guard)-DATUM
        near(v["offsets"][0]["center_m"], exact)
        near(v["center_m"], R-DATUM)
        need(v["disc_m"] > v["center_m"] and v["gaussian_m"] > v["center_m"], "local vs radial")
        need(v["bounds_m"]["guarded_gaussian"][1] >= exact, "radial excursion")
        out.append(dict(mode=mode, guard_m=guard, support_m=v["support_radius_m"],
                        offset_center_minus_origin_m=exact-(R-DATUM)))
    return out


def stress():
    rng = np.random.default_rng(341)
    n, worst = 0, 0.
    for _ in range(20):
        z = rng.uniform(-1., 1., (25, 25))
        grid0 = FootprintGrid(z, anchor_xyz_m=(DATUM, 0., 0.), origin_xy_m=(-12., -12.),
                              step_xy_m=(1., 1.), shear_xy=(.15, -.08))
        for diameter in (.06, .35, 1., 3., 7.):
            offsets = rng.uniform(-1., 1., (4, 2))
            res = predict(grid0, diameter, center_xy_m=rng.uniform(-1., 1., 2),
                          offsets_xy_m=offsets, guard_m=1.5)
            json.dumps(res, allow_nan=False)
            for obj in [res]+res["offsets"]:
                for name, field in [("center_m", "shifted_center"), ("disc_m", "disc_shifted_mean"),
                                    ("gaussian_m", "gaussian_shifted_mean")]:
                    lo, hi = res["bounds_m"][field]
                    need(lo <= obj[name] <= hi, ("shift bound", name))
                worst = max(worst, max(obj["mass_relative_error"].values()))
                n += 1
    print("Seed 341: checked centres and kernels:", n, "worst relative mass discrepancy:", worst)


def rounded(v):
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [rounded(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 12)
    return v


def main():
    argv = argparse.ArgumentParser(description=__doc__)
    argv.add_argument("--write", action="store_true", help="write a new synthetic report, never overwrite")
    args = argv.parse_args()
    data = dict(planes=synthetic_plane(), quadratics=curves(), ridge=kink(), rough=rough(),
                extrema=extremal(), failure_cases=failures(), geometry=artificial_scale())
    stress()
    libs = threadpool_info()
    need(all(lib["num_threads"] == 1 for lib in libs), "unexpected native library thread limit")
    print("Single-threaded numerical libraries:", [(v["internal_api"], v["num_threads"]) for v in libs])
    if args.write:
        with (HERE/"synthetic.json").open("x", encoding="utf8", newline="\n") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    report = json.loads((HERE/"synthetic.json").read_text("utf8"))
    need(rounded(report) == rounded(data), "synthetic report drift, inspect numeric library versions")
    print("PASS: planes, curvature bounds, independent quadratures, extrema, geometry and failure gates")


if __name__ == "__main__":
    main()
