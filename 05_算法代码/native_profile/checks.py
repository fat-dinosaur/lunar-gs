"""Independent numerical checks on public E029 A geometry, no extra groups."""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import sys
import json
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码")]
import numpy as np
import pit_forward as pf
from pit_inverse import fit
from pit_inverse.optics import Frame, Design, check
import native_profile as native
from native_profile.projection import Problem, REG, D


def args(pair, geometry):
    return (pair.images, np.stack([v.sun for v in pair.views]), np.stack([v.view for v in pair.views]),
            pair.shape.w, (pair.shape.cx, pair.shape.cy), geometry)


def diff(x):
    return float(np.max(np.abs(x), initial=0.))


def close(a, b, tol):
    err = diff(a-b)
    check(err < tol, "delta "+str(err))
    return err


def defects(p, theta, h):
    state = p.evaluate(theta, inspect=True)
    jac = []
    for e in np.eye(3):
        plus = p.evaluate(theta+h*e, inspect=True)
        minus = p.evaluate(theta-h*e, inspect=True)
        jac.append((plus.residual-minus.residual)/(2*h))
    actual = np.column_stack(jac)
    grad = actual.T@state.residual
    return dict(jac=close(state.jac, actual, 5.e-6),
                gradient=close(state.grad, grad, 5.e-7),
                exact_gram=close(state.jac.T@state.jac, state.gram, 1.e-9))


def run():
    geometry = native.make_geometry()
    pair = pf.simulate_a(0, "P", rotate=True, noise=.002)
    frames = tuple(Frame(v) for v in pair.views)
    sealed = native.seal_frames(frames)
    check(geometry.flags.owndata and sealed.flags.owndata and
          np.array_equal(geometry, sealed), "camera-only geometry")
    inp = args(pair, sealed)
    prob = Problem(*inp)
    summaries = {}
    summaries["derivatives"] = [defects(prob, np.array([d, .37, -.026]), 1.e-7)
                                  for d in (1.321, -.571)]
    flat = [prob.evaluate([0., k, .058], inspect=True) for k in (0., .37, 1.)]
    for state in flat:
        check(state.loss == flat[0].loss and diff((state.matrix-flat[0].matrix).data) == 0.
              and diff(state.jac[:, 1]) == 0., "nonflat null profile")
    cone = prob.evaluate([0., 0., .058], cone=True, inspect=True)
    summaries["cone"] = close(flat[1].jac[:, 0], cone.jac[:, 0]+.37*cone.jac[:, 1], 5.e-11)
    known = prob.evaluate([1.321, .37, -.026], inspect=True)
    sol = fit.solve(known.matrix, prob.y[:, None], REG)
    summaries["solver_max_coef"] = close(sol["coef"][:, 0], known.coef, 1.e-9)
    summaries["solver_objective"] = close(sol["loss"][0], known.loss, 1.e-10)
    # Registered bilinear height design under actual ray/sphere closure.
    errors = {}
    for law, k in (("lambert", 0.), ("ls", 1.)):
        e = []
        for j, f in enumerate(frames):
            op = Design(f, 1.321, pair.shape, ray_only=True)
            v = pair.views[j]
            a = op.matrix(v, "height", law)/float(pf.reflectance(0., 0., v.sun, v.view, law))
            mat = prob.evaluate([1.321, k, 0.], inspect=True).matrix[j*1600:(j+1)*1600]
            e.append(close((mat-a).data, np.zeros_like((mat-a).data), 5.e-8))
        errors[law] = max(e)
    summaries["matrix_delta"] = errors
    worst, slope_ratio, elevation, margin = 0., 0., 1., 20.
    for group in range(8):
        pair0 = pf.simulate_a(group, "F")
        pr = Problem(*args(pair0, geometry))
        r = pr.rays
        speed = np.max(np.hypot(abs(r.a)+6*abs(r.u), abs(r.b)+6*abs(r.v)))
        slope = 3./pair0.shape.w/np.sqrt(np.e)
        slope_ratio = max(slope_ratio, slope*speed)
        for b in (pr.sun, pr.view):
            elevation = min(elevation, float(((b[2]-slope*np.hypot(b[0],b[1]))/np.sqrt(1+slope**2)).min()))
        margin = min(margin, 20.-max(diff(abs(r.x)+3.*abs(r.a)+9.*abs(r.u)),
                                       diff(abs(r.y)+3.*abs(r.b)+9.*abs(r.v))))
        for d in (-3., -1.23, 0., .1, 1.7, 3.):
            x, y, *_ = r.intersect(d)
            for j, f in enumerate(frames):
                ix = slice(j*6400, (j+1)*6400)
                u, v = f.hits(d, pair0.shape)[:2]
                worst = max(worst, diff(np.hypot(u-x[ix], v-y[ix])))
    check(worst < 5.e-8 and margin > 0. and slope_ratio < .95 and elevation > .01, "support")
    summaries.update(max_ray_m=worst, margin_m=float(margin), slope_ratio=float(slope_ratio),
                     cosine_lower=float(elevation))
    # Invariance tests on independently scaled images, including extreme positive units.
    base = native.predict(*inp)
    repeat = [native.predict(*inp) for _ in range(3)]
    check(base["depth_m"] != 0., "nonzero fixture")
    summaries["repeat"] = {}
    for name, val in base.items():
        if type(val) is float or name == "flat_eigen":
            summaries["repeat"][name] = max(close(np.asarray(r[name]), np.asarray(val), 1.e-10)
                                             for r in repeat)
        else:
            check(all(r[name] == val for r in repeat), "different status "+name)
    scale = np.array([1.e-90, 1.e100])[:, None, None]
    scaled = native.predict(inp[0]*scale, *inp[1:])
    summaries["units"] = {k: close(base[k], scaled[k], 1.e-8) for k in
                           ("depth_m", "score", "loss", "log_gain", "exponent")}
    constant = native.predict(np.ones_like(inp[0])*scale, *inp[1:])
    check(constant["depth_m"] == constant["score"] == 0. and constant["exponent"] is None,
          "constant profile")
    # No independent stereo information: use twice the same simulated A1 flat mimic.
    pair_m = pf.simulate_a(0, "M")
    obs, sun, view, w, center, geo = args(pair_m, geometry)
    duplicate = lambda a: np.repeat(a[:1], 2, axis=0)
    summaries["duplicate_m"] = native.predict(duplicate(obs), duplicate(sun), duplicate(view),
                                               w, center, duplicate(geo))
    for bad in (obs[0], obs.astype("f4"), obs*0., np.full_like(obs, np.nan)):
        try:
            native.predict(bad, *inp[1:])
        except ValueError:
            continue
        raise AssertionError("input check")
    return summaries


if __name__ == "__main__":
    summary = run()
    print(json.dumps(summary, allow_nan=False, indent=2))
    if sys.argv[1:] == ["--record"]:
        with (HERE/"checks.json").open("x", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, allow_nan=False, indent=2)
            f.write("\n")
