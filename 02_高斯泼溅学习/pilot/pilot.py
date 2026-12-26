"""02-P1，生成解析推扫观测、冻结的三维高斯场和轻量核验记录。"""
import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from layers import C, compose, extract, geometry, lift, single_view

SEED = 20261226
R, H, SCALE = 1737400.0, 50000.0, 2.0  # m, m, px/m，教学设定
STEP, SIDE = 4.0, 21
GAP = 2.4
VIEWS = ((0, .40), (.40, -.34), (-.30, .29), (.70, -.26))
MODES = ("geometry", "unweighted", "nominal", "no_gate", "full")
HERE = Path(__file__).resolve().parent


def scene():
    rng = np.random.default_rng(SEED)
    axis = (np.arange(SIDE) - SIDE // 2) * STEP
    x, y = np.array(np.meshgrid(axis, axis)).reshape(2, -1)
    xy = np.column_stack((x, y))
    z = .01*x - .015*y - 4*np.maximum(0, 1 - (x*x + y*y)/24**2)**2
    n = len(z)
    upper = z + GAP + rng.uniform(-.14, .14, n)
    ground = z + rng.uniform(-.14, .14, n)
    levels = np.column_stack((upper + .06, upper - .06, ground + .06, ground - .06, z - GAP))
    alpha = 1 - np.sqrt(1 - rng.uniform(.03, .89, n))
    opacity = np.column_stack((alpha, alpha, np.tile([.66, .60, .42], (n, 1))))
    field = np.column_stack((np.repeat(xy, levels.shape[1], axis=0),
                             levels.ravel(), opacity.ravel()))
    field.setflags(write=False)
    # 误差在像面生成，各条件共用。别名方向随机，位移量刻意与层距相同。
    noise = rng.uniform(-.11, .11, (n, len(VIEWS), 2))
    alias = rng.permutation(np.repeat([0, -1, 1], n // 3))
    bad = rng.integers(len(VIEWS), size=n)
    return xy, z, field, noise, alias, bad


def camera(angle, k):
    co, si = np.cos(angle), np.sin(angle)
    return SCALE*np.array([[co, -si], [si, co]]), np.array([0., -SCALE*k])


def exact(xy, z, B, c):
    """匀速理想推扫，跨轨透视、沿轨线性。支持批量点。"""
    pixel = xy @ B.T + np.asarray(z)[..., None]*c
    pixel[..., 0] /= 1 - z/H
    return pixel


def render(a, field):
    """冻结场，参考相机局部仿射正下视。对角高斯沿线峰值，水平截断 4σ。"""
    sigma_xy = .42
    r2 = np.sum(((field[:, :2] - a)/sigma_xy)**2, axis=1)
    keep = r2 <= 16.
    alpha = field[keep, 3] * np.exp(-.5*r2[keep])
    return compose(field[keep, 2], alpha)


def observations(scene_id, xy, z, noise, alias, bad, a, t):
    """模拟器看真值，估计器仅接收去掉预测截距后的匹配候选集与梯度。"""
    gs, ys = [], []
    for j, (angle, k) in enumerate(VIEWS):
        B, c = camera(angle, k*(.08 if scene_id == "weak" else 1))
        g = B @ t + c
        y = exact(xy, z, B, c) + noise[j] - B @ a
        peaks = [y]
        if scene_id == "mixed":
            if j == bad:
                peaks = [y + 4*g]
            elif alias:
                peaks.append(y + alias*GAP*g)
        if scene_id == "bias":
            peaks = [y + GAP*g]
        gs.append(g)
        ys.append(peaks)
    return np.array(gs), ys


def radial(xy, z):
    return np.hypot(np.linalg.norm(xy, axis=-1), R + z) - R


def solve(scene_id, data):
    xy, z, field, noise, aliases, bad = data
    B0, c0 = camera(0, 0)
    estimates, diagnostic, failures = [], Counter(), []
    for i, target in enumerate(xy):
        pixel = exact(target, z[i], B0, c0)
        a, t = lift(pixel, B0, c0, np.zeros(2))
        levels, w = render(a, field)
        g, matches = observations(scene_id, target, z[i], noise[i], aliases[i], bad[i], a, t)
        feasible, strong = geometry(g, matches)
        predictions = single_view(levels, w)
        fused = {m: extract(levels, w, feasible, strong, mode=m) for m in MODES}
        predictions.update({m: result[0] for m, result in fused.items()})

        # 以下仅用于评估。
        value, status, radius = fused["full"]
        dropped = not np.isfinite(value)
        diagnostic[status] += 1
        has_match = any(l <= z[i] <= u for l, u in feasible)
        possible_mass = w[np.abs(levels - z[i]) <= C.radius + C.shift].sum() / w.sum()
        has_layer = possible_mass >= C.mass - C.variation
        diagnostic["truth_outside_geometry"] += int(not has_match)
        diagnostic["truth_below_outer_mass"] += int(not has_layer)
        if not dropped:
            miss = abs(value - z[i]) > radius + 1e-9
            diagnostic["outside_reported_radius"] += int(miss)
            diagnostic["miss_when_assumptions_hold"] += int(miss and has_match and has_layer)
        row = {k: radial(a + t*v, v) for k, v in predictions.items()}
        estimates.append(row)
        error = row["full"] - radial(target, z[i])
        if scene_id == "mixed" and abs(error) > C.budget:
            failures.append(dict(xy_m=target.tolist(), error_m=round(float(error), 6),
                                 radius_m=round(float(radius), 6),
                                 outer_mass_at_truth=round(float(possible_mass), 6),
                                 truth_in_geometry=bool(has_match)))
    audit = dict(diagnostic)
    if scene_id == "mixed":
        audit["false_accepts"] = failures
    return {k: np.array([r[k] for r in estimates]) for k in estimates[0]}, audit


def alternative_world(data, estimates):
    """事后反证。保持场和像面候选原封不动，交换重复匹配的真伪。"""
    xy, z, _, noise, aliases, bad = data
    B0, c0 = camera(0, 0)
    anchors = exact(xy, z, B0, c0) / SCALE
    other_z = z + aliases*GAP
    other_xy = anchors.copy()
    other_xy[:, 0] *= 1 - other_z/H
    # 仅评价另一组点，不要求它们是平滑地形。
    anchor_error = np.linalg.norm(exact(other_xy, other_z, B0, c0) - SCALE*anchors, axis=1)
    worst, distinct = 0., 0
    for i, a in enumerate(anchors):
        _, observations_i = observations("mixed", xy[i], z[i], noise[i], aliases[i],
                                          bad[i], a, np.zeros(2))
        residuals = []
        for params, peaks in zip(VIEWS, observations_i):
            B, c = camera(*params)
            alt = exact(other_xy[i], other_z[i], B, c) - B @ a
            residuals.append(min(np.linalg.norm(y - alt) for y in peaks))
        worst = max(worst, sorted(residuals)[len(VIEWS) - C.bad - 1])
        distinct += int(abs(other_z[i] - z[i]) > 2*C.budget)
    alt_h = radial(other_xy, other_z)
    return dict(changed=distinct, max_reference_px=round(float(anchor_error.max()), 10),
                worst_third_px=round(float(worst), 8),
                good={k: int((abs(estimates[k] - alt_h) <= C.budget).sum())
                      for k in ("geometry", "full", "nominal")})


def errors(diff):
    if not diff.size:
        return [""]*3
    return [np.mean(abs(diff)), np.sqrt(np.mean(diff**2)), np.mean(diff)]


def shape_metrics(height, truth):
    def slope(h):
        h = h.reshape(SIDE, SIDE)
        dx = h[1:-1, 2:] - h[1:-1, :-2]
        dy = h[2:, 1:-1] - h[:-2, 1:-1]
        valid = np.isfinite(h[1:-1, 1:-1]) & np.isfinite(dx) & np.isfinite(dy)
        return np.where(valid, np.degrees(np.arctan(np.hypot(dx, dy)/(2*STEP))), np.nan)

    def depth(h):
        row = h.reshape(SIDE, SIDE)[SIDE//2]
        return (row[4] + row[16])/2 - row[10]

    delta = abs(slope(height) - slope(truth))
    n = np.isfinite(delta).sum()
    d = abs(depth(height) - depth(truth))
    return [n, np.nanmean(delta) if n else "", d if np.isfinite(d) else ""]


def metrics(scene_id, estimates, truth):
    common = np.logical_and.reduce([np.isfinite(v) for v in estimates.values()])
    for method, result in estimates.items():
        mask = np.isfinite(result)
        diff = result - truth
        n = mask.sum()
        good = (abs(diff) <= C.budget).sum()
        yield [scene_id, method, len(mask), n, n - good, 100*n/len(mask), 100*good/len(mask),
               *errors(diff[mask]), common.sum(), *errors(diff[common]),
               *shape_metrics(result, truth)]


def evaluate():
    data = scene()
    xy, z, _, _, aliases, _ = data
    truth = radial(xy, z)
    table = io.StringIO()
    out = csv.writer(table, lineterminator="\n")
    out.writerow(["scene", "method", "n", "valid", "bad", "coverage_pct", "good_pct",
                  "mae_m", "rmse_m", "bias_m", "common_n", "common_mae_m", "common_rmse_m",
                  "common_bias_m", "slope_n", "slope_mae_deg", "pit_abs_m"])
    record = {"seed": SEED}
    for name in ("clean", "mixed", "weak", "bias"):
        result, record[name] = solve(name, data)
        for row in metrics(name, result, truth):
            out.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in row])
        if name == "mixed":
            record["alternative"] = alternative_world(data, result)
            record["mixed_by_alias"] = {}
            for alias in (0, -1, 1):
                d = result["full"][aliases == alias] - truth[aliases == alias]
                record["mixed_by_alias"][str(alias)] = dict(
                    n=len(d), valid=int(np.isfinite(d).sum()), bad=int((abs(d) > C.budget).sum()))
            mask = np.isfinite(result["full"]) & np.isfinite(result["mean"]) & np.isfinite(result["median"])
            err = {k: abs(v - truth) for k, v in result.items()}
            n = int(mask.sum())
            gain = 100*((err["full"] <= C.budget).mean() - (err["geometry"] <= C.budget).mean())
            bad_count = int((err["full"] > C.budget).sum())
            mae = {k: round(float(err[k][mask].mean()), 6) if n else None
                   for k in ("full", "mean", "median")}
            primary = (gain >= 15 and n >= .45*len(z) and bad_count <= .02*n
                       and mae["full"] < min(mae["mean"], mae["median"]))
            record["criteria"] = dict(gain_pp=round(float(gain), 6), n_three=n,
                                      mae_three_m=mae, primary=bool(primary),
                                      fewer_bad=bool(bad_count < (err["nominal"] > C.budget).sum()))
    return {"metrics.csv": table.getvalue(),
            "audit.json": json.dumps(record, indent=2, sort_keys=True) + "\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="更新两份轻量结果，默认只校验")
    args = parser.parse_args()
    start = perf_counter()
    for filename, content in evaluate().items():
        path = HERE / filename
        if args.write:
            path.write_text(content, encoding="utf-8", newline="\n")
        elif path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"mismatch: {filename}")
        print("wrote" if args.write else "verified", filename)
    print(f"{perf_counter() - start:.3f} s")
