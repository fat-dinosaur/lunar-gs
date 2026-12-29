"""CPU only. Check the R324 microfixtures, without reading any observations."""

from math import exp
from pathlib import Path
import json
import sys

import numpy as np

from direct import Camera, direct, fixtures, probe, projection
from slow import estimate, rays, read

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "05_算法代码" / "terrain_splat" / "src"
sys.path.insert(0, str(SRC))
from terrain_splat import dual, surfel  # noqa: E402


def err(x, y, bound=1e-8):
    a, b = np.asarray(x), np.asarray(y)
    assert a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b))
    value = float(np.nanmax(abs(a - b)))
    assert value <= bound, (value, bound)
    return value


def angular_check():
    d, q, kernel, _ = probe()
    p, t = (4, 6), (5, 5)
    slope = [0.33, -0.21]
    S = np.array([[1.1, -0.4], [-0.4, 0.65]])
    args = p, t, 6.25, slope, S
    alt = direct(Camera(512., 611., -140., 76., 0.31), *args)[:3]
    err(alt, np.array([d, q, kernel]))
    no_ratio = exp(-0.5 * q * (d / 6.25)**2)
    swapped = projection(t, p, 6.25, slope, S)
    wrong_xy = projection(p, t, 6.25, slope, S * [[1, -1], [-1, 1]])
    assert min(abs(swapped[0] - d), abs(no_ratio - kernel), abs(wrong_xy[2] - kernel)) > 0.01
    # Normal displacements survive the pseudoinverse as a zero penalty.
    surface = surfel.lift(p, 6.25, slope, np.linalg.inv(S), **vars(Camera()))
    off = 0.1 * surface.normal
    fake_q = off @ np.linalg.pinv(surface.covariance, hermitian=True) @ off
    assert abs(fake_q) < 1e-8
    return dict(disparity_px=d, reverse_px=swapped[0], q=q, gaussian=kernel,
                no_ratio=no_ratio, flipped_cross_term=wrong_xy[2],
                shifted_100mm_pseudoinverse_q=abs(fake_q))


def check_field(f, planes):
    indices = list(planes)
    live = np.zeros(f.center.shape, bool)
    live[tuple(zip(*indices))] = True
    assert np.array_equal(np.isfinite(f.center), live)
    assert np.array_equal(f.moved[live], [p.moved for p in planes.values()])
    assert not f.moved[~live].any() and not f.reliability[~live].any()
    errors = {}
    for key in ["anchor", "center", "slope", "average", "weight", "moment"]:
        if key == "moment":
            actual = np.linalg.inv(f.precision[live])
        elif key == "weight":
            actual = f.reliability[live]
        else:
            actual = getattr(f, key)[live]
        errors[key] = err(actual, [getattr(p, key) for p in planes.values()])
    return errors


def check_cloud(f, planes):
    # Crop offsets should change the principal ray, never the local disparity slope.
    cam = Camera(421., 286., 33.25, 42.5, 0.11)
    uv, cloud = f.surface(dual.Camera(**vars(cam)), row=17, col=39)
    ids = [(j + 39, i + 17) for i, j in planes]
    assert np.array_equal(uv, ids)
    residual = []
    for k, ((u, v), plane) in enumerate(zip(ids, planes.values(), strict=True)):
        xyz, T, V, n = (getattr(cloud, key)[k] for key in ("xyz", "tangent", "covariance", "normal"))
        z = cam.k / plane.center
        J = np.array([[cam.fx, 0., cam.cx - u], [0., cam.fy, cam.cy - v]]) / z
        assert n @ xyz > 0
        eig = np.linalg.eigvalsh(V)
        assert abs(eig[0]) < 1e-12 * eig[2] < eig[1]
        residual.append([err(xyz, cam.ray(u, v) * z), err(J @ T, np.eye(2)),
                         err(J @ V @ J.T, plane.moment), err(n @ T, np.zeros(2)),
                         err(-T[2] * plane.center / z, plane.slope), err(n @ n, 1.0)])
    return dict(zip(["xyz_m", "JT", "JVJT_px2", "nT_m_per_px", "slope", "unit_normal"],
                    np.max(residual, axis=0), strict=True))


def check_rays(records, f):
    rows = []
    accepted = compact_zero = 0
    extrema = []
    for p, t, hit, pred, passed in records:
        delta = np.subtract(p[::-1], t[::-1])
        d, k = surfel.intersect(delta, f.center[t], f.slope[t], f.precision[t])
        source = f.center[t] + f.slope[t][0] * delta[0] + f.slope[t][1] * delta[1]
        for value in (d, source, pred[0]):
            gate = value > 0 and abs(value - f.anchor[p]) <= 1.5
            assert gate == passed, (p, t, d, hit, pred)
        if max(abs(delta)) == 1 and passed and hit[1] >= 4:
            compact_zero += 1
            extrema.append((float(hit[1]), p, t))
        accepted += int(passed)
        rows.append([*abs(hit[:3] - pred), hit[3], abs(hit[0] - d), abs(hit[2] - k)])
    top = np.max(rows, axis=0)
    assert max(top) < 1e-8 and top[3] < 1e-9
    worst = dict(zip(["d_px", "q", "kernel", "normal_m", "intersect_px", "intersect_kernel"],
                     top, strict=True))
    return dict(pairs_R2=len(rows), accepted_R2=accepted, dropped_P_R1=compact_zero,
                example_P=max(extrema, default=None), errors=worst)


def check_fixture(a, b):
    f = dual.fit(a, b)
    slow = estimate(a, b)
    field = check_field(f, slow)
    cloud = check_cloud(f, slow)
    records = list(rays(slow, a.shape, radius=2))
    physics = check_rays(records, f)
    expected = read(slow, a.shape, records)
    results = {}
    for mode, kernel in zip(("G", "P", "I", "U"), ("gaussian", "compact", "round", "equal"),
                            strict=True):
        results[mode] = err(dual.readout(f, kernel=kernel), expected[mode])
    results["G2"] = err(dual.readout(f, radius=2), expected["G2"])
    results["C"] = err(dual.readout(f, radius=0), f.center)
    results["G_vs_2D"] = err(dual.readout(f), expected["2D"])
    diff = abs(expected["fixed_ratio"] - expected["G"])
    in_plane = abs(expected["G"] - a)
    return dict(live=len(slow), moved=int(f.moved.sum()), field=field, cloud=cloud,
                geometry=physics, readout_max_px=results, no_ratio_gap_px=np.nanmax(diff),
                lamp_a_vs_G_px=np.nanmax(in_plane))


def edge_cases():
    # From the protocol-only review, add a constant offset of 90 px to the toy disparities.
    center = (4, 4)
    flat = np.full((9, 9), 100.0)
    spike = flat.copy()
    spike[center] = 106.0
    f = dual.fit(spike, flat)
    assert f.moved[center] and dual.readout(f)[center] == 100
    jump = []
    for d in [104., 104. + 1 / 16]:
        a = flat.copy()
        a[center] = d
        jump.append(dual.readout(dual.fit(a, a))[center])
    assert jump == [104., 100.]
    line = flat.copy()
    line[4, 3:6] = 106.
    f = dual.fit(line, line)
    kept = dual.readout(f)[4, 3:6]
    assert list(kept) == [100., 106., 100.] and list(f.moved[4, 3:6]) == [True, False, True]
    steep = flat + 3 * (np.arange(9)[None, :] - 4)
    f = dual.fit(steep, steep)
    assert np.all(f.slope[center] == 0) and dual.readout(f)[center] == 100
    missing = np.full_like(flat, np.nan)
    assert np.isnan(dual.readout(dual.fit(missing, missing))).all()
    hole = flat.copy()
    hole[center] = np.nan
    assert np.isnan(dual.readout(dual.fit(hole, hole))[center])
    singleton = missing.copy()
    singleton[0, 0] = 1.0
    err(dual.readout(dual.fit(singleton, missing), radius=2), singleton)
    return dict(mixed_spike_px=100., jump_px=jump, line_px=kept.tolist(),
                steep_slope_px_per_px=f.slope[center].tolist())


def attribution():
    _, plane, _ = next(fixtures())
    f = dual.fit(plane, plane)
    regularized = dual.readout(f)
    free = estimate(plane, plane, ridge=0.)
    clean = read(free, plane.shape, list(rays(free, plane.shape)))["G"]
    ridge = dict(slope_px_per_px=f.slope[5, 6].tolist(), max_bias_px=np.max(abs(regularized - plane)),
                 no_ridge_max_bias_px=err(clean, plane))
    assert ridge["max_bias_px"] > 0.01

    a = np.full((9, 9), 100.)
    a[:, 5:] = 101.
    a[4, 4] = 106.
    nominal = dual.fit(a, a)
    switched = dual.fit(a, a, confidence=False)
    assert np.argwhere(nominal.reliability != switched.reliability).tolist() == [[4, 4]]
    assert nominal.reliability[4, 4] == 0.25 and switched.reliability[4, 4] == 1
    check_field(nominal, estimate(a, a, lamps=False, discount=True))
    check_field(switched, estimate(a, a, lamps=False, discount=False))
    pair = [dual.readout(f)[4, 4] for f in (nominal, switched)]
    assert abs(pair[0] - pair[1]) > 0.01

    a = np.full((3, 3), np.nan)
    a[0, 2] = a[1, 1] = a[2, 0] = 100.
    a[2, 2] = 101.
    f = dual.fit(a, a)
    planes = estimate(a, a)
    records = list(rays(planes, a.shape))
    samples = [(t, hit) for p, t, hit, _, ok in records if ok and p == (2, 2)]
    assert [t for t, _ in samples] == [(1, 1), (2, 2)]
    d, q, g, _ = samples[0][1]
    assert q > 4 and g > 0
    expected = read(planes, a.shape, records)
    err(dual.readout(f), expected["G"])
    err(dual.readout(f, kernel="compact"), expected["P"])
    assert abs(f.center[2, 2] - expected["P"][2, 2]) < 1e-10
    compact = dict(d_px=d, q=q, kernel=g, G_px=expected["G"][2, 2], P_px=expected["P"][2, 2])
    return dict(ridge=ridge, G_noc_px=pair, compact=compact)


def threshold_case():
    """Post-registration search for a ray exactly at the inclusive 1.5 px gate."""
    a = np.array([[84.25, np.nan, 82.25, 79.5],
                  [np.nan, 83.25, 81.0, 79.5],
                  [84.25, np.nan, 82.25, 79.5]])
    f, planes = dual.fit(a, a), estimate(a, a)
    target, source = (1, 2), (1, 1)
    assert f.center[source] == 83.25 and tuple(f.slope[source]) == (-0.75, 0.0)
    rows = list(rays(planes, a.shape))
    selected = [(hit, uv, ok) for p, t, hit, uv, ok in rows if (p, t) == (target, source)]
    (hit, uv, accepted), = selected
    assert uv[0] - a[target] == 1.5
    outcomes = []
    # Both counterfactuals are reported even if another platform rounds differently.
    for keep in (False, True):
        edits = [(p, t, h, pred, keep if (p, t) == (target, source) else ok)
                 for p, t, h, pred, ok in rows]
        outcomes.append(read(planes, a.shape, edits)["G"][target])
    err(outcomes[1], dual.readout(f)[target])
    assert outcomes[1] - outcomes[0] > 0.15
    return dict(raw_gap_px=hit[0] - a[target], exact_gap_px=uv[0] - a[target],
                gate_3D=bool(accepted), reject_px=outcomes[0], accept_px=outcomes[1])


def strip_check():
    """Exercise only trial61.forward on synthetic inputs, with in-memory outputs."""
    from dataclasses import fields
    import runpy
    from types import ModuleType
    from unittest.mock import patch

    path = ROOT / "05_算法代码" / "paired_light" / "trial61.py"
    stub = ModuleType("trial60")
    # Prevent importing data loaders. The script constructs a list of paths at import.
    stub.HERE = path.parent
    stub.REC = stub.ROOT = stub.LIB = ROOT
    for name in ["TOPS", "STATIONS", "save", "load", "sha", "open_file", "classic", "load_images"]:
        setattr(stub, name, None)

    def need(cond, message):
        if not cond:
            raise AssertionError(message)

    stub.need = need
    with patch.dict(sys.modules, {"trial60": stub}), patch.object(sys, "path", sys.path.copy()):
        trial = runpy.run_path(str(path))
    a = np.full((96, 5), 100.)
    a[15] = a[80] = 101.
    cam = dual.Camera(**vars(Camera()))
    with patch.object(np, "savez") as sink:
        report = trial["forward"](a, a, cam, 9, "memory")
        assert sink.call_count == 2
        saved, cloud = [c.kwargs for c in sink.call_args_list]
    f = dual.fit(a, a)
    core = dual.Field(*(getattr(f, attr.name)[16:80] for attr in fields(f)))
    assert cloud["uv"][:, 1].min() == 25 and cloud["uv"][:, 1].max() == 88
    err(saved["T"], core.anchor)
    err(cloud["center"], core.center.ravel())
    report["core_replay"] = {}
    for k, r in [("G", 1), ("wider", 2)]:
        err(saved[k], dual.readout(f, radius=r)[16:80])
        # From raw inputs the largest vertical dependency is 1 + 3 + r.
        h = 4 + r
        padded = a[16-h:80+h]
        err(dual.readout(dual.fit(padded, padded), radius=r)[h:-h], saved[k])
        difference = abs(dual.readout(core, radius=r) - saved[k])
        rows = np.flatnonzero(np.any(difference > 1e-8, axis=1)).tolist()
        assert rows == [*range(r), *range(64 - r, 64)]
        report["core_replay"][k] = dict(rows=rows, max_px=difference.max())

    # All-hole fields work in dual. The strip verifier reduces an empty array.
    holes = np.full_like(a, np.nan)
    with patch.object(np, "savez"):
        try:
            trial["lift_and_verify"](dual.fit(holes, holes), cam, 9, "memory")
        except ValueError as exc:
            if "zero-size array" not in str(exc):
                raise
            report["all_missing_core"] = "empty reduction"
        else:
            raise AssertionError("empty-strip verifier behavior changed")
    return report


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    output = dict(angular=angular_check(),
                  fixtures={name: check_fixture(a, b) for name, a, b in fixtures()},
                  edge_cases=edge_cases(), attribution=attribution(),
                  threshold=threshold_case(), strip=strip_check())
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
