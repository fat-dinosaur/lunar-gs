"""Generate sparse dual suggestions and order splits. All scientific decisions use check.py."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from fractions import Fraction as F
from itertools import islice
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csc_matrix

from model import dot, valid_point
from check import dual, tree, union


def sparse(rows, n, phase):
    ri, ci, a, b = [], [], [], []
    for k, (coeff, rhs) in enumerate(rows):
        b.append(float(rhs))
        for j, value in coeff.items():
            ri.append(k)
            ci.append(j)
            a.append(float(value))
        if phase:
            ri.append(k)
            ci.append(n)
            a.append(-1.)
    return csc_matrix((a, (ri, ci)), shape=(len(b), n+int(phase))), b


def suggest(rows, box, obj, phase=False):
    n = len(box)
    A, b = sparse(rows, n, phase)
    c = ([0.]*n+[1.]) if phase else list(map(float, obj))
    bounds = [(float(x), float(y)) for x, y in box]+([(0., None)] if phase else [])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
        return linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs-ds",
                       options={"threads": 1, "parallel": False, "time_limit": 10.,
                                "primal_feasibility_tolerance": 1.e-9,
                                "dual_feasibility_tolerance": 1.e-9})


def rationals(array, limit):
    return tuple(F(float(x)).limit_denominator(limit) for x in array)


class Search:
    def __init__(self, model, initial=None):
        self.m = model
        self.points = {} if initial is None else {dot(model.objective(), initial): initial}
        self.box = model.bounds
        self.cache = {}
        self.count = dict(lp=0, phase=0, fallback=0, restricted=0, nodes=0, cuts=0, max_rows=0)
        self.times = {}
        self.frac = np.array(model.channels)
        self.idx = list(model.band)
        self.pos = np.array([i for i, j in self.idx], int)
        self.neg = np.array([j for i, j in self.idx], int)
        w = []
        for k in self.idx:
            group = model.band[k]
            w.append([([float(a/u) for a in q], [float(a/v) for a in q])
                      for q, u, v in list(group)+[group[0]]*(3-len(group))])
        self.w = np.array(w, float)

    def record(self, x):
        if x is None:
            return
        for size in (100000, 10000000):
            q = rationals(x, size)
            if valid_point(self.m, q):
                self.points.setdefault(dot(self.m.objective(), q), q)
                return

    def candidates(self, x):
        if not self.idx or x is None:
            return [], []
        z = x[self.frac]
        d = z[self.neg]-z[self.pos]
        plus = np.maximum(d, 0.)
        minus = np.maximum(-d, 0.)
        a = (self.w[:, :, 0, :]*plus[:, None, :]).sum(axis=2)
        b = (self.w[:, :, 1, :]*minus[:, None, :]).sum(axis=2)
        violation = a.max(axis=1)+b.max(axis=1)-1.
        cuts = []
        for h in np.argsort(-violation)[:64]:
            if violation[h] <= 1.e-8:
                break
            mask = int((d[h] > 0).astype(int) @ [1, 2, 4, 8])
            cuts.append((*self.idx[h], int(a[h].argmax()), int(b[h].argmax()), mask))
        conflict = np.minimum(plus.sum(axis=1), minus.sum(axis=1))
        mixed = [self.idx[h] for h in np.argsort(-conflict) if conflict[h] > 1.e-8]
        return cuts, mixed

    def solve(self, obj, rows):
        self.count["max_rows"] = max(self.count["max_rows"], len(rows))
        self.count["lp"] += 1
        phase = False
        res = suggest(rows, self.box, obj)
        if res.status == 2:
            self.count["phase"] += 1
            self.count["lp"] += 1
            phase = True
            res = suggest(rows, self.box, obj, True)
        if res.success:
            y = res.ineqlin.marginals
            indices = np.flatnonzero(y < -1.e-12)
            pairs = [(int(i), str(F(float(y[i])).limit_denominator(10**7))) for i in indices]
            if not phase:
                return dict(dual=pairs), res.x, dual(rows, self.box, obj, pairs)
            if dual(rows, self.box, [F()]*len(obj), pairs) > 0:
                return dict(empty=True, dual=pairs), None, None
        # An unverified infeasible, timeout or numerical status cannot delete this node.
        self.count["fallback"] += 1
        return dict(dual=[]), None, dual(rows, self.box, obj, [])

    def root(self, sign, hull):
        key = sign, hull
        if key not in self.cache:
            self.cache[key] = self.relax(sign, (), (), 6) if hull else self.relax(sign, (), (), 0)
        return self.cache[key]

    def improve_witness(self, obj, x):
        if x is None:
            return
        # One sorted guess supplies only a primal point. Its objective is never an outer bound.
        self.count["restricted"] += 1
        self.count["lp"] += 1
        order = np.argsort(x[self.frac].sum(axis=1), kind="stable")
        res = suggest(self.m.rows(order=order), self.box, obj)
        if res.success:
            self.record(res.x)

    def relax(self, sign, splits, inherited, rounds):
        obj = tuple(v*sign for v in self.m.objective())
        cuts = list(inherited)
        best, bound, best_x, mixed = None, None, None, []
        for k in range(rounds+1):
            if not splits and k == 0 and rounds:
                cert, x, val, _ = self.root(sign, False)
                cert = dict(cert)
            else:
                rows = self.m.rows(splits, cuts)
                cert, x, val = self.solve(obj, rows)
            cert["cuts"] = list(cuts)
            if val is None:
                return cert, None, None, []
            add, mix = self.candidates(x)
            if best is None or val >= bound:
                best, bound, best_x, mixed = cert, val, x, mix
            new = [c for c in add if c not in cuts]
            if not new or k == rounds:
                break
            self.count["cuts"] += len(new)
            cuts.extend(new)
        if not mixed:
            self.record(best_x)
        return best, best_x, bound, mixed

    def branch(self, sign, budget):
        def visit(splits, inherited):
            nonlocal budget
            budget -= 1
            self.count["nodes"] += 1
            cert, x, value, mix = (self.relax(sign, splits, inherited, 2) if splits
                                   else self.root(sign, True))
            node = dict(cert)
            if value is None or x is None or not mix:
                return node
            if not splits:
                self.improve_witness(tuple(v*sign for v in self.m.objective()), x)
            if self.points and min(sign*h for h in self.points) <= value:
                return node
            fork = next((pair for pair in mix if pair not in splits and pair[::-1] not in splits), None)
            if fork is None or budget < 2:
                return node
            node["fork"] = fork
            budget -= 1  # reserve the sibling before descending
            node["plus"] = visit(splits+(fork,), cert["cuts"])
            budget += 1
            node["minus"] = visit(splits+(fork[::-1],), cert["cuts"])
            return node
        return visit((), ())

    def exhaustive(self):
        plus, minus = [], []
        for order in islice(self.m.orders(), 5001):
            if len(plus) >= 5000:
                return None
            rows = self.m.rows(order=order)
            for sign, seq in ((1, plus), (-1, minus)):
                obj = tuple(v*sign for v in self.m.objective())
                cert, x, bound = self.solve(obj, rows)
                seq.append(cert)
                self.record(x)
                if bound is None and sign == 1:
                    minus.append(cert)
                    break
        return [{"orders": plus}, {"orders": minus}]

    def generate(self, small):
        proof = {}
        for method in ("core", "hull", "branch", "enum"):
            t = perf_counter()
            if method in ("core", "hull"):
                proof[method] = [self.root(sign, method == "hull")[0] for sign in (1, -1)]
            elif method == "branch":
                proof[method] = [self.branch(sign, 127 if small else 15) for sign in (1, -1)]
            elif small:
                exact = self.exhaustive()
                if exact:
                    proof["enum"] = exact
            self.times[method] = round(perf_counter()-t, 6)
        keep = sorted(self.points)
        if len(keep) > 2:
            keep = [keep[0], keep[-1]]
        return dict(proof=proof, witnesses=[list(map(str, self.points[h])) for h in keep])
