"""Recompute an all-synthetic audit, optionally against the pinned 01 operator."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from laser_kernels import stencil
from laser_support import Grid, Plan, eight_offsets, score_many

HERE = Path(__file__).resolve().parent
REF_SHA = "ec04012642124234d908f24d307adfb09706484de0eaf5a210126fc0455610d4"
SEED = 811333
ANGLES = [0., 11.773, 29.42, 45., 67.181, 90., 134.25, 211.132]


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def smooth_convergence(g):
    """Rotate the full smooth problem with the offset pattern in a FIXED grid."""
    grid = Grid(1+int(192/g), 359.999, 12., step_m=g)
    e, s = grid.es()
    measured, truth = [], []
    closure = 0.
    for angle in np.radians(ANGLES):
        def height(x, y):
            u = np.cos(angle)*x+np.sin(angle)*y
            v = -np.sin(angle)*x+np.cos(angle)*y
            return 5.+.01*u-.03*v+.5*(.006*u*u-.002*v*v)

        plan = Plan(grid, 37.314, offsets_es_m=eight_offsets(50., np.degrees(angle)))
        o = plan.apply(height(e, s), np.ones_like(e, bool))
        require(o["ok"].all(), "smooth surface unexpectedly rejected")
        center = height(*o["offsets_es_m"].T)
        corr_d = .004*(37.314/2.)**2/8.
        corr_g = .5*.004*(37.314/4.)**2*(1.-4.5/np.expm1(4.5))
        truth.append(np.array([center, center+corr_d, center+corr_g]))
        measured.append(np.array([o[k][0] for k in ("center_m", "disc_m", "gaussian_m")]))
        closure = max(closure, plan.max_mass_error)
    spread = np.ptp(measured, axis=0).max(axis=-1)
    error = np.max(np.abs(np.subtract(measured, truth)), axis=(0, 2))
    bound = .006*g*g/4
    require(np.max(np.ptp(truth, axis=0)) < 1.e-11, "inconsistent synthetic rotation")
    require(error.max() < bound+1.e-10, "smooth interpolation error exceeds analytic bound")
    return dict(step_m=g, n=grid.n, max_error_m=error.tolist(), rotation_span_m=spread.tolist(),
                p1_bound_m=bound, max_mass_error=closure)


def failures():
    grid = Grid(97, 0., 0.)
    e, s = grid.es()
    z = .004*e*e-.001*s*s
    rows = []
    for label, d, hole, expected in [
            ("clean", 40., None, True),
            ("between_spokes", 30., (64, 26), False),
            ("hole_tangent", 40., (82, 0), False),
            ("edge_tangent", (96.-50.)/.75, None, False),
            ("outside", 50., (90, 0), True)]:
        valid = np.ones_like(z, bool) if hole is None else (e != hole[0]) | (s != hole[1])
        result = Plan(grid, d).apply(z, valid)
        require(result["ok"][0] == expected, label)
        if not expected:
            require(np.isnan(result["disc_m"]).all(), "partial prediction on rejection")
        rows.append(dict(case=label, diameter_m=d, clearance_m=float(result["clearance_m"][0]),
                         all_sampled_full=bool(result["gaussian_full"].all()),
                         ok=bool(result["ok"][0]), reason=str(result["reason"][0])))
    return rows


def reference_audit(path):
    require(digest(path) == REF_SHA, "reference differs from pinned 01 footprint.py")
    spec = importlib.util.spec_from_file_location("footprint01", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    rng = np.random.default_rng(SEED)
    errors, extrema, verdicts = [], [], []
    for n, mode, d, angle, hole in [
            (97, "moment", 40., 0., None),
            (97, "moment", 30., 19.18, (90, 0)),
            (97, "moment", 50., 78.52, None),
            (129, "moment", 37.314, 131.472, None),
            (129, "fwhm", 48.92745, 4.923, None),
            (97, "moment", 30., 0., (64, 26)),
            (97, "moment", 40., 0., (82, 0)),
            (97, "moment", (96.-50.)/.75, 0., None),
            (97, "fwhm", 40., 0., None)]:
        grid = Grid(n, 0., 0.)
        e, s = grid.es()
        z = .0007*(e+s)**2 + .5*np.sin(.4*e-.01*s) + rng.normal(0., .4, size=e.shape)
        z[n//2+2, n//2-3] += 8.
        mask = np.ones_like(e, bool) if hole is None else (e != hole[0]) | (s != hole[1])
        offsets = eight_offsets(50., angle)
        o = Plan(grid, d, offsets_es_m=offsets, sigma_mode=mode).apply(z, mask)
        mesh = ref.FootprintGrid(z, anchor_xyz_m=(1737400., 0., 0.),
                                 origin_xy_m=(-grid.half_m, -grid.half_m),
                                 step_xy_m=(2., 2.), axes="ESU", valid=mask,
                                 height_kind="radial", datum_m=1737400., projection="ortho")
        q = ref.integrate(mesh, center_xy_m=(0., 0.), diameter_m=d, guard_m=50.,
                          offsets_xy_m=offsets, sigma_mode=mode)
        require(bool(o["ok"][0]) == q["ok"], ("support", n, d, q["reason"]))
        verdicts.append(bool(q["ok"]))
        if not q["ok"]:
            continue
        for j, item in enumerate([q]+q["offsets"]):
            errors.append([abs(o[key][0, j]-item[key]) for key in ("center_m", "disc_m", "gaussian_m")])
            # Independent circle calls also test non-lattice extrema off the nominal center.
            other = q if not j else ref.integrate(mesh, center_xy_m=offsets[j-1],
                                                  diameter_m=d, guard_m=0., sigma_mode=mode)
            require(other["ok"], "01 rejected a shifted subset")
            keys = ["disc", "gaussian"]
            if not j:
                keys += ["guarded_disc", "guarded_gaussian", "shifted_center"]
            for key in keys:
                pair = [o[key+t][0, j] if key in ("disc", "gaussian") else o[key+t][0]
                        for t in ("_min_m", "_max_m")]
                extrema.extend(abs(np.subtract(pair, other["bounds_m"][key])))
    require(max(extrema) <= 1.e-7 and np.max(errors) <= 1.e-9, "01 mismatch")
    return dict(sha256_lf=REF_SHA, seed=SEED, accepted_by_both=verdicts, positions=len(errors),
                max_abs_diff_m=np.max(errors, axis=0).tolist(), extrema_endpoints=len(extrema),
                max_extrema_diff_m=float(max(extrema)))


def timing():
    from threadpoolctl import threadpool_info
    pools = [(p["internal_api"], p["num_threads"]) for p in threadpool_info()]
    require(pools and all(size == 1 for _, size in pools), "set BLAS/OMP single thread")
    report = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  pools=pools, timings=[])
    for n in [97, 129]:
        grid = Grid(n, 0., 0.)
        x, y = grid.es()
        z = .01*x-.05*y+.03*np.sin(.5*x+.1*y)
        valid = np.ones_like(z, bool)
        stencil.cache_clear()
        start = perf_counter()
        plan = Plan(grid)
        build = (perf_counter()-start)*1000.
        count = 24
        groups = np.stack([z+i for i in range(count)])
        masks = np.broadcast_to(valid, groups.shape)
        dt = []
        for _ in range(5):
            start = perf_counter()
            rows = plan.apply_many(groups, masks)
            dt.append(1000.*(perf_counter()-start)/count)
            require(all(r["ok"].all() for r in rows), "timing invalid plan")
        unique = np.linspace(30.131, 49.737, count)
        per_item = []
        for offsets in ([], None):
            stencil.cache_clear()
            start = perf_counter()
            rows = score_many(grid, groups, masks, unique, offsets_es_m=offsets)
            per_item.append(1000.*(perf_counter()-start)/count)
            require(all(r["ok"].all() for r in rows), "timing rejected continuous diameter")
        report["timings"].append(dict(n=n, count=count, default_cold_ms=build,
                                      default_median_ms_per_grid=float(np.median(dt)),
                                      unique_nominal_ms_per_grid=per_item[0],
                                      unique_nine_ms_per_grid=per_item[1]))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, help="pinned footprint.py from 01")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.save and not args.reference:
        parser.error("--save requires --reference")
    report = dict(synthetic_only=True, order=["center", "disc", "gaussian"], angles_deg=ANGLES,
                  diameter_m=37.314, convergence=[smooth_convergence(g) for g in (4., 2., 1.)],
                  failures=failures(), sha256_lf={k: digest(HERE/k) for k in
                                                 ("laser_kernels.py", "laser_support.py",
                                                  "test_support.py", "verify.py", "__init__.py")})
    if args.reference:
        report["comparison_01"] = reference_audit(args.reference)
    if args.timing:
        report["timing"] = timing()
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    if args.save:
        (HERE/"synthetic.json").write_text(payload, encoding="utf-8", newline="\n")
    print(payload)


if __name__ == "__main__":
    main()
