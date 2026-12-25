"""Generate rational AB01 proof candidates. Floating LP decisions are never trusted."""
from fractions import Fraction as Q
import warnings

from model import Expr, Model, verify


def _optimize(model, rows, direction, phase=False):
    import numpy as np
    from scipy.optimize import linprog, OptimizeWarning

    n = len(model.box)+int(phase)
    a, c = np.zeros((len(rows), n)), np.zeros(n)
    for i, row in enumerate(rows):
        for j, value in row.a.items():
            a[i, j] = float(value)
    b = [-float(row.c) for row in rows]
    for i, value in direction.a.items():
        c[i] = float(value)
    limits = [(float(l), float(h)) for l, h in model.box]
    if phase:
        c[-1] = 1.
        a[:, -1] = -1.
        limits.append((0., None))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options", category=OptimizeWarning)
        return linprog(c, A_ub=a, b_ub=b, bounds=limits, method="highs-ds",
                       options={"threads": 1})


def _multipliers(result, limit=10**6):
    out = {}
    for i, value in enumerate(-result.ineqlin.marginals):
        ratio = Q(float(value)).limit_denominator(limit)
        if ratio > 0:
            out[str(i)] = str(ratio)
    return out


def _attempt(model, rows, direction):
    try:
        result = _optimize(model, rows, direction)
        if result.status == 2:
            phase = _optimize(model, rows, Expr(), True)
            if phase.success:
                v = _multipliers(phase)
                if model.dual(rows, Expr(), v) > 0:
                    return "empty", v, None
        if result.success:
            weights = _multipliers(result)
            for limit in (10**5, 10**8):
                point = [Q(float(x)).limit_denominator(limit) for x in result.x]
                if model.admissible(point, rows):
                    return "ok", weights, point
            return "bound", weights, None
    except (OverflowError, FloatingPointError, ValueError):
        pass
    return "unknown", {}, None


def certify(spec, max_nodes=127):
    """Return (verified summary, serializable proof). Each limit preserves the outer bound."""
    if type(max_nodes) is not int or not 1 <= max_nodes <= 100000:
        raise ValueError("invalid node budget")
    model = Model(spec)
    hits = {}
    visited = 0

    def search(rows, budget, depth):
        nonlocal visited
        visited += 1
        node, conflicts = {}, []
        for key, expr in (("lo", model.objective), ("hi", -model.objective)):
            status, weights, point = _attempt(model, rows, expr)
            if status == "empty":
                return dict(empty=weights)
            node[key] = weights
            if point is None:
                continue
            order = model.conflict(point)
            if order is not None:
                conflicts.append(order)
            else:
                hits[model.objective.at(point)] = list(map(str, point))
        if conflicts and budget >= 3 and depth < 200:
            i, j = conflicts[0]
            node["split"] = [i, j]
            at = visited
            node["left"] = search(rows+model.order(i, j), budget-2, depth+1)
            node["right"] = search(rows+model.order(j, i), budget-1-(visited-at), depth+1)
        return node

    tree = search(model.rows, max_nodes, 0)
    extremes = sorted({min(hits), max(hits)}) if hits else []
    proof = dict(tree=tree, witnesses=[hits[k] for k in extremes])
    report = verify(spec, proof)
    if visited != report["nodes"] or visited > max_nodes:
        raise ArithmeticError("invalid branch accounting")
    return report, proof
