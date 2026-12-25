"""Offline check of StereoLunar oblique 00000..00005. Use --fetch once for the data."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from sample import CACHE, HERE, PLAN, ROOT, load
from stereo import sweep

METRICS = ROOT / "05_算法代码/src"
sys.path.insert(0, str(METRICS))
from lunargs.metrics import compare_surfaces


def cross_check(a, b, dep_a, dep_b):
    """Compare four depth conventions on the same source pixels."""
    uv = np.indices(dep_a.shape, dtype=float)[::-1].transpose(1, 2, 0)
    residue, cycle = {}, {}
    for offset in (0.0, 0.5):
        for los in (False, True):
            key = ("range" if los else "Z") + f"_{offset:.1f}"
            d = a.directions(uv, offset)
            if los:
                d /= np.linalg.norm(d, axis=-1, keepdims=True)
            xy, in_b = b.project(a.C + dep_a[..., None] * d, offset)
            sampled = map_coordinates(dep_b, xy[..., ::-1].transpose(2, 0, 1),
                                      order=1, mode="constant", cval=np.nan)
            wanted = np.linalg.norm(in_b, axis=-1) if los else in_b[..., 2]
            residue[key] = np.where(in_b[..., 2] > 0, np.abs(wanted - sampled), np.nan)
            back = b.directions(xy, offset)
            if los:
                back /= np.linalg.norm(back, axis=-1, keepdims=True)
            origin, in_a = a.project(b.C + sampled[..., None] * back, offset)
            cycle[key] = np.where(in_a[..., 2] > 0, np.linalg.norm(origin - uv, axis=-1),
                                  np.nan)
    common = np.logical_and.reduce([np.isfinite(x) for x in
                                    (*residue.values(), *cycle.values())])
    if not common.any():
        raise ValueError("no pixels common to depth convention checks")
    checks = {}
    for key, err in residue.items():
        checks[key] = dict(n_projected=np.isfinite(err).sum(),
                           median_m=np.median(err[common]), p95_m=np.quantile(err[common], .95),
                           roundtrip_median_px=np.median(cycle[key][common]))
    if any(checks["Z_0.5"]["median_m"] >= x["median_m"]
           for key, x in checks.items() if key != "Z_0.5"):
        raise ValueError("unexpected or ambiguous sample depth convention")
    return dict(n_source=dep_a.size, n_common=common.sum(), hypotheses=checks)


def geometry(cameras, views, refs):
    a, b = cameras
    radius = PLAN["radius_proxy_m"]
    summary = []
    for cam, images, depth in zip(cameras, views, refs):
        summary.append(dict(
            shape_hw=list(depth.shape), focal_xy_px=cam.K.diagonal()[:2],
            principal_xy_px=cam.K[:2, 2], rotation_det=np.linalg.det(cam.R),
            rotation_defect_fro=np.linalg.norm(cam.R @ cam.R.T - np.eye(3)),
            nominal_altitude_m=np.linalg.norm(cam.C) - radius,
            exr_positive_finite=np.isfinite(depth).sum(),
            exr_min_median_max_m=np.nanquantile(depth, [0, .5, 1]),
            exr_half_ulp_min_median_max_m=np.nanquantile(
                np.spacing(depth.astype(np.float16)).astype(float), [0, .5, 1]),
            mean_gray_ABC_dn=images.mean(axis=(0, 1))))
    return dict(exr_channel="Y HALF", pose_and_depth_bytes_repeat=True,
                cameras=summary, baseline_m=np.linalg.norm(a.C - b.C),
                left_to_right=cross_check(a, b, *refs),
                right_to_left=cross_check(b, a, *refs[::-1]))


def score(camera, uv, truth_z, predictions, contrasts, radius):
    """Evaluate matching on fixed camera rays, with project coverage semantics."""
    dirs = camera.directions(uv)
    reference = truth_z[uv[:, 1], uv[:, 0]]
    target = np.ones(len(uv), dtype=bool)

    def radial(z):
        return np.linalg.norm(camera.C + dirs * z[:, None], axis=1) - radius

    result = {}
    for group, keys in contrasts.items():
        z = {k: predictions[k] for k in keys}
        h = {k: radial(z[k]) for k in keys}
        comp = compare_surfaces(reference, z, target=target)
        radii = compare_surfaces(radial(reference), h, target=target)
        common = np.isfinite(reference) & np.logical_and.reduce(
            [np.isfinite(v) for v in z.values()])
        if comp.n_common != common.sum() or comp.n_common != radii.n_common:
            raise ValueError("support mismatch")
        bundle = asdict(comp)
        for key in keys:
            stats = bundle["methods"][key]
            delta = np.abs(z[key][common] - reference[common])
            stats["common_median_abs_z_m"] = np.median(delta) if delta.size else None
            stats["common_radial_m"] = asdict(radii.methods[key].common)
        result[group] = bundle
    return result


def footprints(a, b, uv, z, shape, patch_radius):
    """Four corners suffice while all projective denominators stay positive."""
    p = patch_radius
    xy = uv[:, None, :] + np.array([[-p, -p], [-p, p], [p, -p], [p, p]])
    points = a.C + np.asarray(z).reshape(-1, 1, 1) * a.directions(xy)
    right, cam = b.project(points)
    inside = (right >= 0) & (right <= np.array(shape[::-1]) - 1)
    return inside.all(axis=(1, 2)) & (cam[..., 2] > 0).all(axis=1)


def diagnose(cameras, uv, reference, predictions, bounds, contrasts):
    """Post-hoc footprint sensitivity. This cannot change the primary scores."""
    a, b = cameras
    z = reference[uv[:, 1], uv[:, 0]]
    p = PLAN["matcher"]["patch_radius_px"]
    # Shared image shape checked during ingestion. Only the oracle uses EXR values.
    oracle = footprints(a, b, uv, z, reference.shape, p)
    geometric = np.logical_and.reduce(
        [footprints(a, b, uv, depth, reference.shape, p) for depth in bounds])
    results = {}
    for name, domain in (("all", np.ones(len(z), bool)),
                         ("oracle_center_z", oracle), ("full_search_fov", geometric)):
        report = {"n_eligible": domain.sum()}
        for group, keys in contrasts.items():
            masked = {k: np.where(domain, predictions[k], np.nan) for k in keys}
            comp = compare_surfaces(z, masked, target=np.ones(len(z), bool))
            common = np.isfinite(z) & np.logical_and.reduce(
                [np.isfinite(v) for v in masked.values()])
            stats = dict(n_common=comp.n_common)
            for k, data in masked.items():
                absolute = np.abs(data - z)
                i = np.flatnonzero(common)
                worst = i[np.argmax(absolute[i])] if len(i) else None
                stats[k] = dict(n_valid=comp.methods[k].n_valid,
                                common_rmse_m=comp.methods[k].common.rmse,
                                common_over_10pct=int((absolute[i] > z[i] * 0.10).sum()),
                                worst_uv=uv[worst] if len(i) else None,
                                worst_abs_m=absolute[worst] if len(i) else None)
            report[group] = stats
        results[name] = report
    return results


def benchmark(fetch=False, save_arrays=False):
    cameras, photos, refs = load(fetch)
    diagnostics = geometry(cameras, photos, refs)
    contrasts = PLAN["contrasts"]
    keys = list(dict.fromkeys(k for group in contrasts.values() for k in group))
    radius = PLAN["radius_proxy_m"]
    uv, raw, retained, stages = sweep(cameras, photos, PLAN["matcher"], radius, keys)
    if save_arrays:
        # Explicit optional export for a local reviewer. Never commit these arrays.
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE / "diagnostics.npz", uv_px=uv,
                            reference_z_m=refs[0][uv[:, 1], uv[:, 0]],
                            **{f"raw_{k}_m": v for k, v in raw.items()},
                            **{f"screened_{k}_m": v for k, v in retained.items()})
    paths = [HERE / f for f in ("protocol.json", "benchmark.py", "sample.py", "stereo.py")]
    paths.append(METRICS / "lunargs/metrics.py")
    hashes = {p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in paths}
    return dict(role=PLAN["role"], sha256_lf=hashes, geometry=diagnostics,
                plane_sweep=stages,
                post_hoc=diagnose(cameras, uv, refs[0], retained, stages["bounds_z_m"],
                                  contrasts),
                raw_z_m=score(cameras[0], uv, refs[0], raw, contrasts, radius),
                screened_z_m=score(cameras[0], uv, refs[0], retained, contrasts, radius))


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 9) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="fetch only the two pinned ranges")
    parser.add_argument("--save-arrays", action="store_true", help="export in local/")
    parser.add_argument("--verify", action="store_true", help="compare with summary.json")
    args = parser.parse_args()
    result = clean(benchmark(args.fetch, args.save_arrays))
    if args.verify:
        from lunargs.records import close_tree
        expected = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
        close_tree(result, expected, atol=1e-6, ref="StereoLunar")
        print("StereoLunar verified")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
