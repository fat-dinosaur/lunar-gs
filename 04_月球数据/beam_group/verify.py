"""Reproducible E008 synthetic checks. No paths to observations or products."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from beam_group import BeamPlan, Grid
from laser_support.laser_kernels import stencil

SEED = 829057
CENTERS = [[1.31, -.14], [38.42, 3.15], [-5.12, 39.21], [-40.23, -4.127], [4.11, -37.46]]
DIAMETERS = [4., 5.175, 6., 7.33, 8.]
CONFIG = dict(translation_m=12., rotation_deg=4.5, independent_m=[.1, .73, .32, .45, .2],
              pivot_es_m=(.67, -.11))


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def synthetic(grid):
    e, s = grid.es()
    noise = np.random.default_rng(SEED).normal(size=e.shape)
    return 8.+.045*e-.019*s+.18*np.sin(.23*e+.03*s)+.36*np.cos(s/8.)+.014*noise


def polar(grid, h, p, diameter, gaussian):
    # Independent polar integration on the original chart. No E007 weights.
    nodes, w = np.polynomial.legendre.leggauss(160)
    unit = (1.+nodes)/2.
    radius = diameter*(.75 if gaussian else .5)
    theta = (np.arange(1536)+.5)*(2*np.pi/1536)
    x = grid.n//2+(p[0]+radius*unit[:, None]*np.cos(theta))/grid.step_m
    y = grid.n//2+(p[1]+radius*unit[:, None]*np.sin(theta))/grid.step_m
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    u, v = x-j, y-i
    a, b, c, d = h[i, j], h[i, j+1], h[i+1, j], h[i+1, j+1]
    z = np.where(u >= v, a+(b-a)*u+(d-b)*v, a+(d-c)*u+(c-a)*v)
    mass = unit*w
    if gaussian:
        mass *= np.exp(-4.5*unit**2)
    return float(np.average(z.mean(axis=1), weights=mass))


def check_means():
    results = []
    for n, step in ((97, 1.5), (129, 2.)):
        g = Grid(n, 359.999, 12., step)
        h = synthetic(g)
        e, s = g.es()
        valid = np.ones(h.shape, bool)
        for kernel in ("disc", "gaussian"):
            plan = BeamPlan(g, CENTERS, DIAMETERS, kernel=kernel, **CONFIG)
            o = plan.apply(h, valid)
            require(o["ok"], "unexpected support rejection")
            ref = [polar(g, h, p, d, kernel == "gaussian") for p, d in zip(CENTERS, DIAMETERS)]
            err = np.max(abs(o["value_m"]-ref))
            require(err < 1.e-5, "polar check")
            # Rotate a quadratic in the fixed chart. True means depend on its trace.
            worst = 0.
            for theta in np.radians([0., 11.71, 45., 73.69, 154.111]):
                def quad(x, y):
                    u = np.cos(theta)*x+np.sin(theta)*y
                    v = -np.sin(theta)*x+np.cos(theta)*y
                    return .003*u*u-.001*v*v
                d = np.array(DIAMETERS)
                correction = (.004*(d/2.)**2/8. if kernel == "disc" else
                              .002*(d/4.)**2*(1.-4.5/np.expm1(4.5)))
                truth = quad(*np.array(CENTERS).T)+correction
                pred = plan.apply(quad(e, s), valid)["value_m"]
                worst = max(worst, np.max(abs(pred-truth)))
            bound = .006*step**2/4.
            require(worst < bound+1.e-11, "smooth interpolation bound")
            results.append(dict(n=n, step_m=step, kernel=kernel, polar_max_diff_m=float(err),
                                smooth_max_error_m=float(worst), smooth_bound_m=bound,
                                mass_error=o["mass_error"]))
    return results


def counterexamples():
    grid = Grid(97, 0., 0., 1.5)
    e, s = grid.es()
    valid = np.ones_like(e, bool)
    periodic = np.sin(e*np.pi/6.)+.3*np.cos(s*np.pi/9.)
    results = []
    for name, h, pos, t in [
            ("tilt", .1*e, [[0., 0.], [36., 0.]], 10.),
            ("periodic", periodic, [[-18.213, .15], [17.787, .15]], 12.)]:
        p = BeamPlan(grid, pos, 6., translation_m=t)
        o = p.apply(h, valid)
        plain = BeamPlan(grid, pos, 6., translation_m=t, overlay=False).apply(h, valid)
        require(np.ptp(o["shared_m"]) < 1.e-7 and np.ptp(o["separate_m"]) > 3.,
                "common shift cancellation")
        results.append(dict(name=name, nominal_m=float(o["delta_m"][0]),
                            separate_m=o["separate_m"][0].tolist(),
                            without_overlay_m=plain["shared_m"][0].tolist(),
                            shared_m=o["shared_m"][0].tolist()))
    return results


def motion_check():
    g = Grid(97, 0., 0., 1.5)
    z = synthetic(g)
    valid = np.ones_like(z, bool)
    rng = np.random.default_rng(SEED)
    plan = BeamPlan(g, CENTERS, DIAMETERS, **CONFIG)
    out = plan.apply(z, valid)
    require(out["ok"] and out["in_band"].all(), "bad synthetic geometry")
    cases = []
    for prefix in ("translation_", ""):
        samples = [out["delta_m"]]
        joint, sep = out[prefix+"shared_m"], out[prefix+"separate_m"]
        require((sep[:, 0] <= joint[:, 0]).all() and (sep[:, 1] >= joint[:, 1]).all(), "interval ordering")
        for k in range(120):
            angle = rng.uniform(-np.pi, np.pi, 6)
            radii = np.ones(6) if k % 2 else np.sqrt(rng.random(6))
            xy = radii[:, None]*np.column_stack((np.cos(angle), np.sin(angle)))
            a = CONFIG["rotation_deg"]*rng.uniform(-1., 1.) if k % 3 else (-1.)**k*CONFIG["rotation_deg"]
            w = plan.pose(z, valid, shift_es_m=CONFIG["translation_m"]*xy[0],
                          angle_deg=0. if prefix else a,
                          errors_es_m=None if prefix else xy[1:]*plan.u[:, None])
            samples.append(w["delta_m"])
            bounds = out[prefix+"point_m"]
            require(((bounds[:, 0] <= w["value_m"]) & (bounds[:, 1] >= w["value_m"])).all(),
                    "point outside envelope")
        lo, hi = np.min(samples, axis=0), np.max(samples, axis=0)
        require((lo >= joint[:, 0]).all() and (hi <= joint[:, 1]).all(), "shared bound violated")
        cases.append(dict(mode=prefix+"shared", pairs=len(lo), poses=len(samples),
                          mean_separate_width_m=float(np.mean(np.ptp(sep, axis=1))),
                          mean_shared_width_m=float(np.mean(np.ptp(joint, axis=1))),
                          mean_witness_span_m=float(np.mean(hi-lo)),
                          pair_01=dict(separate_m=sep[0].tolist(), shared_m=joint[0].tolist(),
                                       witness_span_m=[float(lo[0]), float(hi[0])])))
    return cases


def timing():
    from threadpoolctl import threadpool_info
    pools = [(p["internal_api"], p["num_threads"]) for p in threadpool_info()]
    require(pools and all(k == 1 for _, k in pools), "require single thread")
    rows = []
    for n in (97, 129):
        for g in (1.5, 2.):
            grid = Grid(n, 0., 0., g)
            z = synthetic(grid)
            h = np.stack([z+i for i in range(16)])
            valid = np.ones(h.shape, bool)
            build, apply = [], []
            for _ in range(3):
                stencil.cache_clear()
                start = perf_counter()
                plan = BeamPlan(grid, CENTERS, DIAMETERS, **CONFIG)
                build.append(1.e3*(perf_counter()-start))
                start = perf_counter()
                result = plan.apply_many(h, valid)
                apply.append(1.e3*(perf_counter()-start)/len(h))
                require(all(o["ok"] for o in result), "timing rejected support")
            rows.append(dict(n=n, step_m=g, batch=len(h), build_ms=float(np.median(build)),
                             apply_ms_per_grid=float(np.median(apply))))
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pools=pools, median_of=3, rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    files = list(HERE.glob("*.py"))+[HERE.parent/"laser_support"/s for s in
                                     ("__init__.py", "laser_kernels.py", "laser_support.py")]
    hashes = {p.relative_to(HERE.parent).as_posix():
              hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sorted(files)}
    report = dict(synthetic_only=True, seed=SEED, centers_es_m=CENTERS, diameter_m=DIAMETERS,
                  config=CONFIG, integration=check_means(), cancellation=counterexamples(),
                  motion=motion_check(), sha256_lf=hashes)
    if args.timing:
        report["timing"] = timing()
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    if args.save:
        (HERE/"synthetic.json").write_text(payload, encoding="utf-8", newline="\n")
    print(payload)


if __name__ == "__main__":
    main()
