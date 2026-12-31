"""独立验收：物方、双眼边际、透射和冻结读出。无照片或几何评价输入。"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import build
import numpy as np
from numpy.testing import assert_array_equal
import replay as r


def stats(a):
    if not a.size:
        return None
    return dict(zip(("min", "p50", "p99", "max"),
                    np.percentile(a, [0, 50, 99, 100]).tolist(), strict=True))


def norm(m):
    return np.linalg.norm(m, axis=(-2, -1))


def spectrum_check(scene, cov, cam):
    """从物方直接二分测试最小、最大特征值，不读构造器的 Schur 区间。"""
    rho, _, _, a, b = r.parameters(scene, cov, cam)
    x = scene["xyz"].astype(float)
    z = x[:, 2]
    ray_l = x/z[:, None]
    ray_r = (x-[cam["base"], 0, 0])/z[:, None]
    # J_L r_R = (-d/Z,0), J_R r_L = (d/Z,0)
    H = ray_l[:, :, None]*ray_r[:, None, :]
    H = -(H+H.transpose(0, 2, 1))*(np.sqrt(a*b)*(z*z/(cam["fx"]*cam["base"]))**2)[:, None, None]
    def test(candidate):
        eig = np.linalg.eigvalsh(cov+(candidate-rho)[:, None, None]*H)
        return ((eig[:, 0] >= float(np.float32(np.exp(-11)))**2-1e-16) &
                (eig[:, 2] <= float(np.float32(np.exp(-1.5)))**2+1e-16))
    limits = []
    for end in (-1., 1.):
        good, bad = rho.copy(), np.full_like(rho, end)
        for _ in range(38):
            mid = (good+bad)/2
            valid = test(mid)
            good, bad = np.where(valid, mid, good), np.where(valid, bad, mid)
        limits.append(good)
    limits_xy = np.array([.65*cam["width"]/cam["fx"], .65*cam["height"]/cam["fy"]])
    clamp = np.any(np.maximum(abs(ray_l[:, :2]), abs(ray_r[:, :2])) > limits_xy, axis=1)
    return (*limits, test(-rho), clamp)


def right_conditional(scene, cov, cam):
    xyz = scene["xyz"].astype(float)
    z = xyz[:, 2]
    ray = (xyz-[cam["base"], 0, 0])/z[:, None]
    precision = (ray*np.linalg.solve(cov, ray[:, :, None])[:, :, 0]).sum(1)
    return (cam["fx"]*cam["base"]/z**2)**2/precision


def physical(src, ref, state, cov, cam, meta, name, bounds):
    for k in ("xyz", "alpha", "gray", "id", "parent", "born"):
        assert_array_equal(src[k], state[k])
    for k in src:
        if src[k].dtype != state[k].dtype:
            raise ValueError("dtype")
    assert_array_equal(src["id"], meta["id"])
    same = ~meta["applied"]
    for k in ("quat", "scale"):
        assert_array_equal(src[k][same], state[k][same])
    eig = np.linalg.eigvalsh(cov)
    rho, g, t, a, b = r.parameters(state, cov, cam)
    old_rho, old_g, old_t, old_a, old_b = r.parameters(src, ref, cam)
    why, cnt = np.unique(meta["reason"], return_counts=True)
    q_error = abs(np.linalg.norm(state["quat"].astype(float), axis=1)-1)
    changed = norm(cov-ref)/norm(ref) > 1.e-6
    applied = meta["applied"]
    lo, hi, flip_ok, clipped = bounds
    assert_array_equal(clipped, meta["clipped"])
    interval_error = float(max(abs(lo-meta["lo"]).max(), abs(hi-meta["hi"]).max()))
    ordered_lo = np.maximum(lo, 0.)
    neutral = np.where(lo > 0, lo+1e-6*(hi-lo), np.where(hi < 0, hi-1e-6*(hi-lo), 0))
    choices = dict(trained=old_rho, flip=-old_rho, ordered=(ordered_lo+hi)/2,
                   thin=.001*ordered_lo+.999*hi, neutral=neutral)
    eligible = (hi-lo > 1e-10) & ~clipped
    if name == "flip":
        eligible &= flip_ok
    if name in ("ordered", "thin"):
        eligible &= (hi-ordered_lo > 1e-10)
    if name == "trained":
        eligible[:] = False
        for k in src:
            assert_array_equal(state[k], src[k])
    target = np.where(applied, choices[name], old_rho)
    target_error = abs(rho-target)
    # 独立核对两条精确像素条件方差。左余量/b 与右余量/a 应相同。
    t_error = abs(t/b-old_t/old_b)
    rt = right_conditional(state, cov, cam)
    rt0 = right_conditional(src, ref, cam)
    rt_error = abs(rt/a-rt0/old_a)
    p = r.screen(state, cov, cam, 0, False)[1]
    q = r.screen(state, cov, cam, 1, False)[1]
    pg, qg = p[:, 0, 1]/p[:, 1, 1], q[:, 0, 1]/q[:, 1, 1]
    identity = abs(pg*g[:, 0]+g[:, 1]-(pg-qg))
    scales = state["scale"]
    trained_disp = cam["fx"]*cam["base"]/state["xyz"][:, 2].astype(float)
    ok = (interval_error <= 1e-7 and np.array_equal(eligible, applied)
          and np.all(scales >= build.orbit.S_MIN) and np.all(scales <= build.orbit.S_MAX)
          and np.all((trained_disp >= 48) & (trained_disp <= 396))
          and eig.min() > 0 and q_error.max() <= 2e-6
          and target_error.max() <= 1e-4 and np.all(abs(rho) < 1)
          and np.all(t > 0) and identity.max() < 1e-7)
    if name == "flip":
        ok &= (max(t_error.max(), rt_error.max()) <= 2e-4 and np.mean(changed) >= .5
               and np.all(np.abs(rho[applied]+old_rho[applied]) <= 1e-4))
    if name in ("thin", "ordered"):
        ok &= np.mean(applied) >= .95 and np.all(rho[applied] > 0)
    return dict(passed=bool(ok), reason={k: int(n) for k, n in zip(why, cnt)},
                interval_check_max=interval_error, decision_mismatches=int((eligible != applied).sum()),
                right_normalized_thickness_delta=stats(rt_error),
                right_absolute_thickness_delta_px2=stats(abs(rt-rt0)),
                changed=int(changed.sum()), frustum=int(meta["clipped"].sum()),
                positive_lower=int((meta["lo"] > 0).sum()),
                upper_below_one=int((meta["hi"] < 1).sum()),
                rho_interval_width=stats(meta["hi"]-meta["lo"]),
                min_variance_m2=float(eig.min()), scale_m=[float(scales.min()), float(scales.max())],
                max_norm_error=float(q_error.max()), rho=stats(rho),
                max_rho_error=float(target_error.max()),
                positive=int((rho > 0).sum()), horizontal_collapse=int((abs(rho) < 1e-5).sum()),
                max_invariant_direction_error=float(identity.max()),
                normalized_thickness_delta=stats(t_error),
                absolute_thickness_delta_px2=stats(abs(t-old_t)),
                conditional_thickness_px2=stats(t),
                kernel_gradient_delta=stats(np.linalg.norm(g-old_g, axis=1)))


def compare_eye(src, ref, screen, state, cov, cam, eye):
    result = {}
    passed = True
    for clipped in (False, True):
        mu0, marginal0 = r.screen(src, ref, cam, eye, clipped)
        mu, marginal = r.screen(state, cov, cam, eye, clipped)
        assert_array_equal(mu, mu0)
        diff = norm(marginal-marginal0)
        relative = diff/np.maximum(norm(marginal0), 1.)
        passed &= relative.max() <= 1.e-4
        result["clipped" if clipped else "pinhole"] = {
            "max_mu_error_px": float(abs(mu-mu0).max()),
            "max_frobenius_px2": float(diff.max()), "scaled_error": stats(relative)}
    other = r.raster(state, cov, cam, eye)
    old, new = screen[1] >= .2, other[1] >= .2
    err = abs(screen-other)
    shared = err[2][old & new]
    p999 = float(np.percentile(shared, 99.9)) if len(shared) else None
    changed = int((old ^ new).sum())
    result["one_side_pixels"] = changed
    result["common_pixels"] = len(shared)
    result["p999_common_z_m"] = p999
    for k, page in zip(("brightness", "alpha", "center_z_m"), err, strict=True):
        result[k] = {"mae": float(page.mean()), "max": float(page.max())}
    passed &= (np.all(err.mean(axis=(1, 2)) <= [1.e-4, 1.e-4, 1.e-3])
               and changed <= 16 and p999 is not None and p999 <= 1.e-3)
    result["passed"] = bool(passed)
    return result


def curves(folder, candidate, cam):
    with np.load(folder/"lift.npz", allow_pickle=False) as z:
        if set(z) != {"volume", "ablation"}:
            raise AssertionError("maps")
        maps = {k: z[k] for k in z.files}
    use = np.isfinite(maps["volume"][..., 0])
    for k, x in maps.items():
        if (x.shape != (cam["height"], cam["width"], 2) or x.dtype != np.float32 or
                not np.isfinite(x[use]).all() or not np.isnan(x[~use]).all()):
            raise AssertionError("invalid map")
    if candidate is not None:
        for key in maps:
            assert_array_equal(maps[key], candidate[key])
    return maps, use


def contrasts(data):
    common = np.logical_and.reduce([d[1] for d in data.values()])
    out = {"all_valid": int(common.sum()), "total": int(common.size)}
    out["pairwise_valid"] = {a+"_"+b: int((data[a][1] & data[b][1]).sum())
                             for a, b in combinations(data, 2)}
    orig, valid = data["trained"]
    for arm, (maps, mask) in data.items():
        joint = valid & mask
        row = dict(valid=int(mask.sum()), shared=int(joint.sum()),
                   lost=int((valid & ~mask).sum()), gained=int((~valid & mask).sum()))
        for key, m in maps.items():
            delta = 3*np.linalg.norm(m.astype(float)-orig[key], axis=2)
            row[key] = {"displacement_px": stats(delta[joint]),
                        "shared_ge_0.1": int((delta[joint] >= .1).sum()),
                        "all_ge_0.1": int((delta[common] >= .1).sum())}
            if arm in ("flip", "ordered"):
                row[key]["active"] = bool(joint.any() and (delta[joint] >= .1).mean() >= .05)
        out[arm] = row
    return out


def audit(zer, folder, repeat=True):
    src, cam = build.read_input(zer)
    ref = r.decode(src)
    bounds = spectrum_check(src, ref, cam)
    frames = [r.raster(src, ref, cam, eye) for eye in (0, 1)]
    report = dict(source=build.digest(zer/"adaptive/final.npz"),
                  settings=build.digest(zer/"settings.json"),
                  lift_source=build.digest(Path(build.lift74.__file__)),
                  count=len(ref), arms={}, lift_repeated=repeat)
    maps, correlations = {}, {}
    for arm in build.orbit.ARMS:
        sub = folder/arm
        data = build.field.read(sub/"final.npz")
        with np.load(sub/"actions.npz", allow_pickle=False) as z:
            meta = dict(z.items())
        cov = r.decode(data)
        correlations[arm] = r.parameters(data, cov, cam)[0]
        row = {"field_sha256": build.digest(sub/"final.npz"),
               "maps_sha256": build.digest(sub/"lift.npz"),
               "physical": physical(src, ref, data, cov, cam, meta, arm, bounds)}
        for eye, side in enumerate(("left", "right")):
            row[side] = compare_eye(src, ref, frames[eye], data, cov, cam, eye)
        row["passed"] = all(row[k]["passed"] for k in ("physical", "left", "right"))
        report["arms"][arm] = row
        repeated = build.lift74.lift(sub/"final.npz", cam) if repeat else None
        maps[arm] = curves(sub, repeated, cam)
    report["lift"] = contrasts(maps)
    report["thin_minus_ordered_rho"] = stats(correlations["thin"]-correlations["ordered"])
    report["same_image_checks"] = all(row["passed"] for row in report["arms"].values())
    report["lift_activity_checks"] = all(report["lift"][arm][key]["active"]
                                         for arm in ("flip", "ordered")
                                         for key in ("volume", "ablation"))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zer", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.zer, a.folder), indent=2, allow_nan=False, sort_keys=True))
