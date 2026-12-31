"""R373 · 多核联合轴深更新。左眼高差护栏按前缀透射和中心轴深定义。"""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import numpy as np

if __package__:
    from . import field, recenter76 as r76
    from .coupled77_linear import system
    from .coupled77_solver import solve
else:
    import field
    import recenter76 as r76
    from coupled77_linear import system
    from coupled77_solver import solve

MODES = ("hold", "independent", "smooth", "global", "order", "envelope", "sheet", "replay")
GUARDED = ("global", "order", "envelope", "sheet")
EPS = 1.e-8


@dataclass
class Update:
    state: dict
    delta_m: np.ndarray
    proposed_m: np.ndarray
    delta_px: np.ndarray
    eligible: np.ndarray
    before: tuple
    after: tuple
    report: dict


def from_disparity(rig, state, delta_px):
    """从给定的视差改变量（右移为负）转换到米；非有限或非正目标拒绝。"""
    z = state["xyz"][:, 2].astype(float)
    step = np.asarray(delta_px, float)
    if step.shape != z.shape:
        raise ValueError("one proposal per centre required")
    fb = rig.fx*rig.base
    d = fb/z+step
    ok = np.isfinite(d) & (d > 0)
    return np.divide(-z*step, d, where=ok, out=np.full_like(z, np.nan))


def _reload(state, file=None):
    if file is None:
        buffer = BytesIO()
        np.savez(buffer, **state)
        buffer.seek(0)
        return field.read(buffer)
    path = Path(file)
    if path.suffix != ".npz":
        raise ValueError("expected .npz")
    if not path.exists():
        with path.open("xb") as dest:
            np.savez(dest, **state)
    saved = field.read(path)
    for key, value in state.items():
        if saved[key].dtype != value.dtype or not np.array_equal(saved[key], value):
            raise ValueError("output path used for another state")
    return saved


def _visible(pair):
    return np.minimum(pair[0]["visibility"], pair[1]["visibility"]) >= .5


def _finite(frames):
    return all(np.isfinite(a).all() for view in frames for a in view.values())


def _maxabs(x):
    return float(np.max(np.abs(x), initial=0.))


def _differences(vector, pairs):
    p, q = pairs.T
    return vector[p]-vector[q]


def _hessian_max(domain, vector):
    arr = vector.reshape(domain.shape)
    worst = 0.
    for axis in (0, 1):
        valid, x = (np.moveaxis(t, axis, 0) for t in (domain, arr))
        use = valid[2:] & valid[1:-1] & valid[:-2]
        worst = max(worst, _maxabs(np.diff(x, n=2, axis=0)[use]))
    return worst


def _evaluate(rig, original, model, before, moved, planned, mode, tau, cap):
    """以重载态独立渲染，坏情形交上层缩步，不从旧权合成新结果。"""
    after = r76.views(rig, moved)
    if not _finite(after):
        return {}, ["nonfinite_render"], after
    now = system(rig, moved)
    init, G = r76.project(rig, original)
    final, G1 = r76.project(rig, moved)
    norm = lambda v: np.linalg.norm(v, axis=(1, 2))
    drift = float(np.max(norm(G1-G)/norm(G)))
    xy = _maxabs(final[:, :2]-init[:, :2])
    x = now.z-model.z
    pix = model.domain.ravel()
    pairs = model.edges
    p, q = pairs.T
    old_z = before[0]["z"].ravel()
    new_z = after[0]["z"].ravel()
    linear = model.A @ x
    change = new_z-old_z
    observed = _maxabs(_differences(change, pairs))
    second = _hessian_max(model.domain, change)
    # 用重载后的实际深度重排冻结的左足迹。再分离量化和支持跳变。
    current = model.active_order(x)
    upper = model.bounds(x, current)
    predicted = current @ now.z-model.A @ model.z
    residual = change-predicted
    drift_rows = now.A-current
    tv = .5*np.asarray(abs(drift_rows).sum(axis=1)).ravel()
    error = tv*np.ptp(now.z)
    midpoint = .5*(now.z.max()+now.z.min())
    error += abs(midpoint)*abs(np.asarray(drift_rows.sum(axis=1)).ravel())
    error = np.maximum(error, abs(drift_rows @ now.z))
    # 补上两次实际光栅与稀疏矩阵累加的数值差。
    error += abs(new_z-now.A @ now.z)+abs(old_z-model.A @ model.z)
    margin = error[p]+error[q]
    certified = float((upper+np.r_[margin, margin]).max(initial=0.))
    # 精确恒等式适用于固定身份和共享支撑，且不要求保持顺序。
    identity = change-linear-(now.A-model.A) @ now.z
    i, j = model.overlap.T
    reversed_order = ((now.z[i] > now.z[j]) |
                      ((now.z[i] == now.z[j]) & (now.ids[i] > now.ids[j])))
    perm = lambda f: np.lexsort((f.ids, f.z))
    lost = pix & (~now.domain.ravel() | (after[0]["alpha"].ravel() < .2))
    old_vis, new_vis = _visible(before), _visible(after)
    vis_failed = (abs(planned) > 0) & ~new_vis
    report = dict(
        moment_drift=drift, left_center_residual_px=xy,
        left_image_max=_maxabs(after[0]["image"]-before[0]["image"]),
        left_alpha_max=_maxabs(after[0]["alpha"]-before[0]["alpha"]),
        lost_pixels=int(lost.sum()), overlap_inversions=int(reversed_order.sum()),
        global_order_changed=not np.array_equal(perm(now), perm(model)),
        left_edges=len(pairs), protected=int(pix.sum()), overlap_pairs=len(i),
        max_edge_m=observed, max_second_m=second,
        envelope_m=float(upper.max(initial=0.)), certified_m=certified,
        frozen_linear_error_m=_maxabs((change-linear)[pix]),
        resort_error_m=_maxabs(residual[pix]), identity_error_m=_maxabs(identity[pix]),
        movement_error_m=_maxabs(x-planned), max_weight_tv=_maxabs(tv[pix]),
        moved_lost_visibility=int(vis_failed.sum()), lost_visibility=int((old_vis & ~new_vis).sum()))
    failure = []
    if lost.any():
        failure.append("coverage")
    if vis_failed.any():
        failure.append("visibility")
    if (xy > EPS or drift > EPS or _maxabs(x-planned) > EPS or _maxabs(x) > cap+EPS
            or not np.isfinite(list(report.values())).all()):
        failure.append("geometry")
    if np.any((moved["scale"] < np.float32(np.exp(-11))) |
              (moved["scale"] > np.float32(np.exp(-1.5)))):
        failure.append("scale")
    if mode in ("global", "order") and (reversed_order.any() or
            (mode == "global" and report["global_order_changed"])):
        failure.append("order")
    if mode == "replay" and (observed > tau+EPS or second > 2*tau+EPS):
        failure.append("measured_budget")
    if mode in GUARDED:
        if max(observed, certified) > tau+EPS or second > 2*tau+EPS:
            failure.append("budget")
        if (observed > certified+EPS or report["identity_error_m"] > EPS
                or report["resort_error_m"] > EPS
                or (not reversed_order.any() and report["frozen_linear_error_m"] > EPS)):
            failure.append("readout")
    return report, failure, after


def update(rig, state, proposal_m, confidence, *, mode="envelope", cap=.12,
           tau=.004, output=None):
    """传入逐核候选轴深改变量（m）和非负置信度，顺序与 state 一致。

    NaN/Inf、零置信、无可见支撑及非正目标均冻结。返回新场和逐次验算。
    output 可指定新的 NPZ，已有同名文件仅核对，不覆盖不同结果。
    """
    n = field.validate(state)
    if mode not in MODES or not np.isfinite([cap, tau]).all() or cap <= 0 or tau < 0:
        raise ValueError("invalid mode or budget")
    h, w = (np.asarray(v, dtype=float) for v in (proposal_m, confidence))
    if h.shape != (n,) or w.shape != (n,) or np.any(w < 0):
        raise ValueError("invalid per-kernel vectors")
    if any(state[k].dtype.kind != "f" for k in field.KEYS[:5]):
        raise ValueError("floating-point field required")
    model = system(rig, state, mode == "sheet")
    before = r76.views(rig, state)
    if not _finite(before) or not np.array_equal(before[0]["alpha"] >= .2, model.domain):
        raise ValueError("nonfinite frame or inconsistent source coverage")
    valid = (np.isfinite(h) & np.isfinite(w) & (w > 0) & (h > -model.z)
             & _visible(before))
    step, cost = solve(model, h, np.where(valid, w, 0.),
                       "independent" if mode == "replay" else mode, cap, tau)
    fb = rig.fx*rig.base
    trials = []
    for fraction in [2.**(-i) for i in range(9)]+[0.]:
        x = step*fraction if fraction else np.zeros_like(step)
        if not np.isfinite(x).all() or (model.z+x <= 0).any():
            trials.append({"fraction": fraction, "failure": ["invalid_step"]})
            continue
        delta = -fb*x/(model.z*(model.z+x))
        try:
            moved = _reload(r76.transport(rig, state, delta))
        except (ValueError, np.linalg.LinAlgError) as exc:
            trials.append({"fraction": fraction, "failure": [str(exc)]})
            continue
        report, failure, after = _evaluate(rig, state, model, before, moved, x, mode, tau, cap)
        trials.append(dict(fraction=fraction, failure=failure, max_edge_m=report.get("max_edge_m"),
                           certified_m=report.get("certified_m")))
        if failure:
            continue
        if output is not None:
            moved = _reload(moved, output)
            report, failure, after = _evaluate(rig, state, model, before, moved, x, mode, tau, cap)
            if failure:
                raise ArithmeticError("file replay failed")
        actual = moved["xyz"][:, 2].astype(float)-model.z
        report.update(mode=mode, solver=cost, trials=trials, fraction=fraction,
                      eligible=int(valid.sum()), frozen=int((~valid).sum()),
                      moved=int((abs(actual) > 1.e-10).sum()), cap_m=cap, tau_m=tau)
        return Update(moved, actual, h.copy(), delta, valid, before, after, report)
    raise ArithmeticError("unchanged source does not meet input or replay conditions")
