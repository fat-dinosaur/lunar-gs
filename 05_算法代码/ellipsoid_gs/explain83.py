"""R400: certify rejection or exhibit a labelled field in a finite insertion menu."""
from collections import deque
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

if __package__:
    from .explain83_bounds import Problem, Scene, check
else:
    from explain83_bounds import Problem, Scene, check


def _lp(images, eps, matrix, offset, box, constraints=None):
    # Last variable: maximum signed excess over the per-pixel error allowance.
    m, n = matrix.shape
    A = np.column_stack([np.vstack((matrix, -matrix)), -np.ones(2*m)])
    b = np.r_[images-offset+eps, offset-images+eps]
    if constraints is not None:
        extra, rhs = constraints
        A = np.vstack((A, np.column_stack((extra, np.zeros(len(rhs))))))
        b = np.r_[b, rhs]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*threads", category=OptimizeWarning)
        result = linprog(np.r_[np.zeros(n), 1.], A_ub=A, b_ub=b,
                         bounds=list(box)+[(None, None)], method="highs-ds",
                         options=dict(threads=1, primal_feasibility_tolerance=1e-9,
                                      dual_feasibility_tolerance=1e-9))
    if result.x is None or not np.isfinite(result.x).all():
        return None, None
    y = result.ineqlin.marginals
    dual = None if y is None else y[:m]-y[m:2*m]
    return result.x[:-1], dual


def _hull(prob, l, u):
    f, eps = np.array(prob.scene.case["image"]), prob.scene.case["eps"]
    a, d = prob.floats(l)
    if l == u:
        x, dual = _lp(f, eps, a, d, prob.bounds)
        return dual, l, x
    b, e = prob.floats(u)
    k = len(prob.bounds)
    lo, hi = np.asarray(prob.bounds).T
    # z0=(1-t)color0, z1=t color1, 0<=t<=1
    z = np.zeros((k, k))
    eye = np.eye(k)
    extra = np.block([[eye, z, hi[:, None]], [-eye, z, -lo[:, None]],
                      [z, eye, -hi[:, None]], [z, -eye, lo[:, None]]])
    x, dual = _lp(f, eps, np.column_stack((a, b, e-d)), d, [(0., 1.)]*(2*k+1),
                  (extra, np.r_[hi, -lo, np.zeros(2*k)]))
    if x is None:
        return dual, (u+l)/2, None
    t = float(np.clip(x[-1], 0., 1.))
    peak = min(u, max(l, l+(u-l)*t))
    colors = x[:k]+x[k:2*k]
    if peak > 0:
        for j in range(prob.n-1, k, prob.n):
            colors[j] = (l*x[j]+u*x[k+j])/peak
    return dual, peak, colors


def _cert(prob, l, u, dual):
    if dual is None or not np.isfinite(dual).all() or not np.any(dual):
        return None
    weights = [int(round(x*(1 << 44))) for x in dual/np.max(np.abs(dual))]
    if prob.margin(l, u, weights) > 0:
        return weights
    return None


def _primal(prob, a, x):
    if x is not None:
        colors = np.clip(x, *np.asarray(prob.bounds).T).tolist()
        if prob.witness(a, colors):
            return dict(status="feasible", a=a, x=colors)
    return None


def solve(prob, *, old_vector=None, max_nodes=63, max_depth=10):
    """One closed interval. Unknown on resource exhaustion. Always recheck raw data."""
    check(max_nodes > 0 and max_depth >= 0, "budget")
    cover, pending = [], deque([(*prob.interval, 0)])
    nodes = 0
    while pending and nodes < max_nodes:
        l, u, depth = pending.popleft()
        nodes += 1
        if old_vector is not None and prob.margin(l, u, old_vector) > 0:
            cover.append([l, u, old_vector])
            continue
        dual, peak, x = _hull(prob, l, u)
        w = _cert(prob, l, u, dual)
        if w:
            cover.append([l, u, w])
            continue
        result = _primal(prob, peak, x)
        if result:
            return dict(result, nodes=nodes)
        if l != u:
            # Refit all colours at the same alpha. Endpoints may be the sole witnesses.
            for a in dict.fromkeys((peak, (l+u)/2, l, u)):
                _, _, y = _hull(prob, a, a)
                result = _primal(prob, a, y)
                if result:
                    return dict(result, nodes=nodes)
        mid = (l+u)/2
        if depth >= max_depth or not l < mid < u:
            return dict(status="unknown", nodes=nodes)
        pending.extend(((l, mid, depth+1), (mid, u, depth+1)))
    if pending:
        return dict(status="unknown", nodes=nodes)
    return dict(status="excluded", cover=sorted(cover), nodes=nodes)


MODES = ("joint", "fixed", "single", "separate", "narrow")


def boxes(case, index, mode):
    check(mode in MODES, "mode")
    n = len(case["old"])
    for k in range(n if mode == "single" else 1):
        box = []
        for j, row in enumerate(case["old"]):
            x = row["gray"]
            if mode == "fixed" or (mode == "single" and j != k):
                box.append([x, x])
            elif mode == "narrow":
                box.append([max(0., x-.05), min(1., x+.05)])
            else:
                box.append([0., 1.])
        if index != -1:
            box.append([0., 1.])
        if mode == "separate":
            box = box*2
        yield box


def statuses(results):
    labels = {r["status"] for r in results}
    if "feasible" in labels:
        return "feasible"
    return "excluded" if labels == {"excluded"} else "unknown"


def decide(items):
    names = [statuses(row) for row in items]
    valid = [j-1 for j, s in enumerate(names) if s == "feasible"]
    if names[0] == "feasible":
        return "keep", -1
    if len(valid) > 1:
        return "ambiguous", None
    if "unknown" in names:
        return "unknown", None
    if not valid:
        return "inconsistent", None
    return "insert", valid[0]


def classify(scene, mode="joint", **limits):
    """Return complete evidence for all actions, even after an admissible keep."""
    scene.unchanged()
    members = []
    for i in range(-1, len(scene.case["options"])):
        group = []
        for j, box in enumerate(boxes(scene.case, i, mode)):
            p = Problem(scene, i, box, mode == "separate")
            ref = members[0][j] if i >= 0 else None
            hint = ref["cover"][0][2] if ref and ref["status"] == "excluded" else None
            result = solve(p, old_vector=hint, **limits)
            p.verify(result)
            group.append(result)
        members.append(group)
    label, index = decide(members)
    return dict(mode=mode, label=label, index=index, members=members)


def validate_report(scene, report, external=None):
    """Revalidate every certificate without making any optimisation call."""
    scene.unchanged()
    mode = report["mode"]
    members = report["members"]
    check(len(members) == len(scene.case["options"])+1, "incomplete menu")
    for k, results in enumerate(members):
        for box, result in zip(boxes(scene.case, k-1, mode), results, strict=True):
            Problem(scene, k-1, box, mode == "separate").verify(result)
            if external is not None:
                external(scene.case, k-1, box, mode == "separate", result)
    check(decide(members) == (report["label"], report["index"]), "bad decision")


def field(scene, report):
    """Build a field.py compatible initializer only for decisive full joint reports."""
    check(report["mode"] == "joint" and report["index"] is not None, "no joint write")
    scene = Scene(scene.unchanged())
    validate_report(scene, report)
    c, k = scene.case, report["index"]
    rows = list(c["old"])
    choice = next(t for t in report["members"][k+1] if t["status"] == "feasible")
    if k >= 0:
        rows.append(dict(c["options"][k], alpha=choice["a"]))
    data = {key: np.asarray([r[key] for r in rows], dtype=np.float64)
            for key in ("xyz", "scale", "quat", "alpha")}
    n = len(rows)
    check(np.max(abs(np.linalg.norm(data["quat"], axis=1)-1)) < 2e-6, "field needs unit quaternions")
    data.update(gray=np.asarray(choice["x"], dtype=np.float64), id=np.arange(n, dtype=np.int64),
                born=np.asarray([0]*len(c["old"])+[1]*(k >= 0), dtype=np.int64),
                parent=np.full(n, -1, dtype=np.int64))
    return data
