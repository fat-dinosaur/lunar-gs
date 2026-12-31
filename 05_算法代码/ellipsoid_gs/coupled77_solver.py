"""R373 · 有界加权投影与重排后的分离约束。"""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize

ROUNDS, CUTS, INNER = 24, 64, 80
SOLVER_TOL = 1.e-9


def _project(h, w, lower, upper, C, b, dual):
    """对角原目标配箱约束。对偶可行迭代给下界，停止后还要检查全部边。"""
    def evaluate(lam):
        x = np.clip(h-(C.T @ lam)/w, lower, upper)
        slack = b-C@x
        return lam@slack-.5*(w@(x-h)**2), slack
    sol = minimize(evaluate, dual, jac=True, method="L-BFGS-B",
                   bounds=[(0., None)]*len(dual),
                   options=dict(maxiter=INNER, ftol=1.e-15, gtol=1.e-11, maxls=40))
    return (np.clip(h-(C.T @ sol.x)/w, lower, upper), sol.x, -sol.fun,
            int(sol.nit), bool(sol.success))


def _cuts(model, x, mode, tau):
    """返回当前最坏的重排切面或固定排序差分约束，以及保序约束。"""
    z, A = model.z, model.A
    p, q = model.edges.T
    T = model.active_order(x) if mode in ("envelope", "sheet") else A
    bounds = model.bounds(x, T)
    violation = bounds-tau
    if mode == "global":
        seq = np.lexsort((model.ids, z))
        i, j = seq[:-1], seq[1:]
    elif mode == "order":
        i, j = model.overlap.T
    else:
        i = j = np.empty(0, dtype=int)
    # 正深差留一小比例间隔。等深时允许沿原 ID 次序分开。
    room = (z[j]-z[i])*(1-1e-6)
    amount = np.r_[violation, x[i]-x[j]-room]
    ids = np.flatnonzero(amount > SOLVER_TOL)
    peak = float(amount.max(initial=0.))
    if len(ids) > CUTS:
        ids = ids[np.argsort(-amount[ids], kind="stable")[:CUTS]]
    a = ids[ids < len(violation)]
    d = ids[ids >= len(violation)]-len(violation)
    rows, rhs = [], []
    if len(a):
        u, v = np.r_[p, q][a], np.r_[q, p][a]
        rows.append(A[u]-T[v])
        rhs.append(tau+(T[v]-A[v])@z)
    if len(d):
        k = np.arange(len(d))
        rows.append(sparse.csr_matrix((np.r_[np.ones(len(d)), -np.ones(len(d))],
                                      (np.r_[k, k], np.r_[i[d], j[d]])), shape=(len(d), len(z))))
        rhs.append(room[d])
    if not rows:
        return None, None, peak
    return sparse.vstack(rows, format="csr"), np.concatenate(rhs), peak


def solve(model, candidate, weight, mode, cap, tau):
    """求解核轴深改变量。零权或零候选严格静止。"""
    h = np.where(weight > 0, candidate, 0.)
    w = np.where(weight > 0, weight, 1.)
    lower = np.clip(h, -cap, 0.)
    upper = np.clip(h, 0., cap)
    x = lower+upper
    log = dict(rounds=0, iterations=0, cuts=0, inner_stops=0,
               max_violation_m=None, dual_gap=None, feasible=None)
    if mode == "hold":
        return np.zeros_like(x), log
    if mode == "independent" or not x.any():
        return x, log
    if mode == "smooth":
        p, q = model.edges.T
        reg = 16*len(h)/max(1, len(p))
        def objective(v):
            change = model.A @ v
            g = change[p]-change[q]
            adj = (np.bincount(p, weights=g, minlength=len(change))
                   - np.bincount(q, weights=g, minlength=len(change)))
            cost = .5*(w@(v-h)**2+reg*(g@g))
            return cost, w*(v-h)+reg*(model.A.T @ adj)
        opt = minimize(objective, x, jac=True, method="L-BFGS-B",
                       bounds=list(zip(lower, upper)), options=dict(
                           maxiter=INNER*ROUNDS, ftol=1.e-15, gtol=1.e-11))
        log.update(iterations=int(opt.nit), inner_stops=int(not opt.success))
        return opt.x, log

    C = sparse.csr_matrix((0, len(h)))
    rhs = lam = np.empty(0)
    bound = 0.
    for _ in range(ROUNDS):
        new, values, _ = _cuts(model, x, mode, tau)
        if new is None:
            break
        C = sparse.vstack((C, new), format="csr")
        rhs = np.r_[rhs, values]
        lam = np.r_[lam, np.zeros(len(values))]
        x, lam, bound, iterations, success = _project(h, w, lower, upper, C, rhs, lam)
        log["iterations"] += iterations
        log["inner_stops"] += int(not success)
        log["rounds"] += 1
    _, _, violation = _cuts(model, x, mode, tau)
    log.update(cuts=len(rhs), max_violation_m=violation, feasible=violation <= SOLVER_TOL)
    if log["rounds"] and log["feasible"]:
        log["dual_gap"] = float(.5*(w@(x-h)**2)-bound)
    return x, log
