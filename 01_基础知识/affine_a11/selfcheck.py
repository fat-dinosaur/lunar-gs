"""默认只依赖本目录和 NumPy。可选用逐行相机复核非网格位置。"""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import camera, diagnostics
else:
    import camera
    import diagnostics


def require(ok, label):
    if not ok:
        raise AssertionError(label)


def check():
    model = camera.load()
    report = json.loads(camera.DEFAULT.with_name("validation.json").read_text(encoding="utf-8"))
    axes = np.array(model["axes"])
    origin = np.array(model["origin_m"])
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-14)
    require(axes[2, 1] < 0 and np.linalg.det(axes) < 0, "south, left-handed ESU")
    require(np.cross(origin, axes[:, 0])[2] > 0, "east")
    np.testing.assert_allclose(axes[:, 2], origin/np.linalg.norm(origin))
    grid = diagnostics.test_grid()
    require(len(grid) == report["n_per_view"] == 19225, "check count")
    require(model["pairs"].keys() == report["pairs"].keys(), "pair keys")
    for year, pids in model["pairs"].items():
        pair = report["pairs"][year]
        require(pids == pair["pids"], "pair order")
        slopes = []
        for pid in pids:
            b, a = camera.params(pid)
            np.testing.assert_array_equal(b, camera.project(pid, [0, 0, 0]))
            np.testing.assert_allclose(camera.project(pid, np.eye(3))-b, a.T, atol=2e-11)
            slopes.append(-np.linalg.solve(a[:, :2], a[:, 2]))
            require(a[0, 0] > 0 and np.sign(a[1, 1]) == (-1 if year == "2011" else 1), pid)
            edges = [[23.5, -0.5], [5023, 52223], [5023.5, 0], [25, 52223.5], [23.49, 1]]
            np.testing.assert_array_equal(camera.inside(pid, edges), [True, True, False, False, False])
            require(report["views"][pid]["n_inside"] == len(grid), "science frame")
        np.testing.assert_allclose(np.linalg.norm(slopes[0]-slopes[1]), pair["effective_BH"])
        for radius in report["radii_m"]:
            key = str(radius)
            row = pair["checks"][key]
            sample = np.array([[0., 0., 0.], [radius, 0., 12.], [0., -radius, -12.]])
            require(row["n"] == np.sum(np.linalg.norm(grid[:, :2], axis=1) <= radius+1e-9), key)
            for method, fit in (("affine", None), ("quadratic", radius)):
                test = row[method]
                pixel_errors = [report["views"][p]["checks"][key][method]["max_px_by_z"]
                                for p in pids]
                require(np.shape(pixel_errors) == (2, 25), "height grid")
                require(np.max(pixel_errors) == test["max_px"], "pixel maximum")
                require(max(test["max_abs_dz_m_by_z"]) == test["max_abs_dz_m"], "height maximum")
                require(test["n_inside"] == row["n"], "joint science frame")
                uv = [camera.project(p, sample, quadratic_radius_m=fit) for p in pids]
                inv = diagnostics.invert_pair(np.hstack(uv), pids, model, fit)
                np.testing.assert_allclose(inv, sample, atol=1e-9, rtol=0)
        print(year, [camera.choose(year, r) for r in report["radii_m"]])
    require(camera.choose(2011, 32) == ("affine", 32), "affine case")
    require(camera.choose(2011, 60) == ("quadratic", 64), "round up")
    require(camera.choose(2013, 128) == ("exact", None), "z budget")
    require(camera.choose(2013, 128, max_dz_m=0.2) == ("quadratic", 128), "relax z")
    require(camera.choose(2011, 257) == ("exact", None), "radius limit")
    require(camera.choose(2011, 10, abs_z_m=12.1) == ("exact", None), "height limit")
    print("PASS: ESU, frame, per-height maxima, inverse, budgets")


def check_off_grid(orbit, cache):
    if __package__:
        from . import build
    else:
        import build
    model = camera.load()
    pb = build.get_orbit(orbit.resolve())
    rng = np.random.Generator(np.random.PCG64(260126))
    with pb.camera_set(cache=cache.resolve(), solution="grail") as cams:
        for year, pair in model["pairs"].items():
            for r in diagnostics.RADII:
                how, fit = camera.choose(year, r)
                if how == "exact":
                    continue
                if how == "affine":
                    fit = None
                az = rng.uniform(0, 2*np.pi, 128)
                rho = r * np.r_[np.ones(64), np.sqrt(rng.random(64))]
                z = rng.uniform(-12, 12, 128)
                pts = np.column_stack([rho*np.cos(az), rho*np.sin(az), z])
                uv = np.hstack([diagnostics.reference(cams[p], pts, model) for p in pair])
                pred = np.hstack([camera.project(p, pts, quadratic_radius_m=fit) for p in pair])
                delta = diagnostics.invert_pair(uv, pair, model, fit) - pts
                err = np.linalg.norm((pred-uv).reshape(-1, 2), axis=1).max()
                dz = np.max(np.abs(delta[:, 2]))
                print(year, r, how, "max_px", err, "max_abs_dz_m", dz)
                require(1.25*err <= 0.1 and 1.25*dz <= 0.1, "off-grid budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orbit", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if (args.orbit is None) != (args.cache is None):
        parser.error("provide both --orbit and --cache")
    check()
    if args.orbit:
        check_off_grid(args.orbit, args.cache)
