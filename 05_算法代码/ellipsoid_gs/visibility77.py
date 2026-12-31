"""R380. 每核至多一个固定视差步，联合选择通过 R370 双眼门的移动子集。"""
from dataclasses import dataclass
import heapq

import numpy as np
from scipy import sparse

if __package__:
    from . import recenter76 as rc
    from .field import KEYS, read, validate
else:
    import recenter76 as rc
    from field import KEYS, read, validate

GATE = .5
EPS = 1.e-10
BUDGET = 4096


def shares(pair):
    return np.column_stack([v["visibility"] for v in pair])


def _footprints(k, state, eye):
    """与 R370 相同的二维离散支撑。只按需展开一颗核。"""
    q, g = rc.project(k, state)
    P = np.array([[1., 0., -1.], [0., 1., 0.]])
    uv = q @ P.T if eye else q[:, :2]
    s = (P @ g @ P.T if eye else g[:, :2, :2]) + .3*np.eye(2)
    inv = np.linalg.inv(s)
    empty = np.empty(0, np.int32), np.empty(0)

    def one(i):
        a = state["alpha"][i]
        if a < 1/255:
            return empty
        u, v = uv[i]
        rx, ry = np.sqrt(np.diag(s[i])*2*np.log(255*a))
        l, r = max(0, int(np.ceil(u-rx))), min(k.width, int(np.floor(u+rx))+1)
        t, b = max(0, int(np.ceil(v-ry))), min(k.height, int(np.floor(v+ry))+1)
        if l >= r or t >= b:
            return empty
        x, y = np.arange(l, r)-u, np.arange(t, b)[:, None]-v
        m = inv[i]
        a = np.minimum(.99, a*np.exp(-.5*(x*x*m[0, 0]+2*x*y*m[0, 1]+y*y*m[1, 1])))
        iy, ix = np.where(a >= 1/255)
        return ((iy+t)*k.width+ix+l).astype(np.int32), a[iy, ix]

    return one


@dataclass
class Row:
    """固定目标已动，存其像素权、旧态前缀对数与切换各源时的对数差。"""
    weight: np.ndarray
    base: np.ndarray
    pixel: np.ndarray
    source: np.ndarray
    diff: np.ndarray

    def value(self, active, bound=0):
        # bound=±1 时 active 表示尚可自由取值的动作，其余已被固定为留。
        v = self.diff
        if bound:
            v = np.maximum(v, 0) if bound > 0 else np.minimum(v, 0)
        inc = np.bincount(self.pixel, v*active[self.source], minlength=len(self.base))
        return float(self.weight @ np.exp(self.base+inc))


def _eye(k, src, dst, idx, eye):
    """固定核只合成一次。可动核的新旧足迹分别倒排，避免 N×像素稠密矩阵。"""
    n = len(idx)
    area = k.height*k.width
    maps = [_footprints(k, s, eye) for s in (src, dst)]
    fixed = np.ones(len(src["id"]), bool)
    fixed[idx] = False
    z = src["xyz"][:, 2]
    static = np.flatnonzero(fixed)
    static = static[np.lexsort((src["id"][static], z[static]))]
    depths = [s["xyz"][idx, 2].astype(float) for s in (src, dst)]
    # idx 已按 ID 排序，深度相同用局部序号裁决可动核之间的前后。
    alpha = []
    for footprint in maps:
        points, values = zip(*(footprint(i) for i in idx))
        indptr = np.cumsum([0]+[len(p) for p in points])
        alpha.append(sparse.csc_matrix((np.concatenate(values), np.concatenate(points),
                                        indptr), shape=(area, n)))
    by_pixel = [a.tocsr() for a in alpha]
    prefix = np.zeros(area)
    rows = [None]*n
    ptr = 0
    for i in np.argsort(depths[1], kind="stable"):
        depth = depths[1][i]
        while ptr < len(static):
            j = static[ptr]
            if (z[j], src["id"][j]) >= (depth, src["id"][idx[i]]):
                break
            p, a = maps[0](j)
            prefix[p] += np.log1p(-a)
            ptr += 1
        col = alpha[1].getcol(i)
        p, w = col.indices, col.data
        if len(w):
            w = w/w.sum()
        base = prefix[p]
        terms = []
        for mode in (0, 1):
            coo = by_pixel[mode][p].tocoo()
            j = coo.col
            front = (j != i) & ((depths[mode][j] < depth) |
                                ((depths[mode][j] == depth) & (j < i)))
            r, c = coo.row[front], j[front]
            v = np.log1p(-coo.data[front])
            if mode == 0:
                base += np.bincount(r, v, minlength=len(p))
            terms.append(sparse.csr_matrix((v, (r, c)), shape=(len(p), n)))
        difference = terms[1]-terms[0]
        difference.eliminate_zeros()
        d = difference.tocoo()
        rows[i] = Row(w, base, d.row, d.col, d.data)
    return rows


def _groups(pool, incoming, safe):
    """弱连通分量。必过约束免查入边，其作为他人遮挡者的出边仍有效。"""
    links = {int(i): set() for i in np.flatnonzero(pool)}
    for i in links:
        if not safe[i]:
            for j in incoming[i]:
                if pool[j]:
                    links[i].add(j)
                    links[j].add(i)
    todo = set(links)
    for root in links:
        if root not in todo:
            continue
        group, stack = [], [root]
        todo.remove(root)
        while stack:
            i = stack.pop()
            group.append(i)
            fresh = links[i] & todo
            stack.extend(fresh)
            todo -= fresh
        yield np.array(sorted(group), dtype=int)


class Selector:
    """step 是逐核冻结步长 (px)，零即不可动。所有内部掩膜按候选 ID 升序。"""

    def __init__(self, rig, source, step):
        n = validate(source)
        self.step = np.asarray(step, float).copy()
        if self.step.shape != (n,) or not np.isfinite(self.step).all():
            raise ValueError("step")
        self.rig, self.source = rig, source
        idx = np.flatnonzero(self.step)
        self.idx = idx[np.argsort(source["id"][idx])]
        self.size = len(idx)
        self.fallbacks = 0
        self.rows = []
        if self.size:
            dst = rc.transport(rig, source, self.step)
            self.rows = list(zip(*(_eye(rig, source, dst, self.idx, e)
                                   for e in (0, 1)), strict=True))
        self.incoming = [set().union(*(r.source.tolist() for r in pair)) for pair in self.rows]
        self.harm = [[set(r.source[r.diff < 0].tolist()) for r in pair] for pair in self.rows]

    def delta(self, mask):
        if np.shape(mask) != (self.size,) or np.asarray(mask).dtype.kind != "b":
            raise ValueError("candidate mask")
        out = np.zeros_like(self.step)
        hit = self.idx[mask]
        out[hit] = self.step[hit]
        return out

    def values(self, mask, targets=None, bound=0):
        """以目标已动为条件。只在实际选择的目标上与整场读出比较。"""
        targets = np.flatnonzero(mask) if targets is None else np.asarray(targets, int)
        out = np.array([[r.value(mask, bound) for r in self.rows[i]]
                        for i in targets], float).reshape(-1, 2)
        if not bound:
            near = (np.abs(out-GATE) <= EPS).any(1)
            # 临界项由原始双眼渲染器裁决，不移动阈值。
            for row in np.flatnonzero(near):
                m = mask.copy()
                m[targets[row]] = True
                ref = rc.views(self.rig, rc.transport(self.rig, self.source, self.delta(m)))
                out[row] = shares(ref)[self.idx[targets[row]]]
                self.fallbacks += 1
        return out

    def withdrawal(self):
        """同步撤到稳定，第三轮快照同时派生原整场与局部整块回退。"""
        active = np.ones(self.size, bool)
        raw = list(_groups(active, self.incoming, ~active))
        history = []
        while active.any():
            failed = self.values(active) < GATE
            bad = np.zeros_like(active)
            bad[active] = failed.any(1)
            history.append((active.copy(), bad, failed))
            if not bad.any():
                break
            active &= ~bad
        legacy, local = active.copy(), active.copy()
        if len(history) >= 3 and history[2][1].any():
            prior, bad, _ = history[2]
            legacy[:] = False
            local = prior & ~bad
            for group in raw:
                if bad[group].any():
                    local[group] = False
        return dict(legacy=legacy, local3=local, stable=active), history, raw

    def reduce(self):
        pool = np.ones(self.size, bool)
        waves = []
        while pool.any():
            fail = (self.values(pool, bound=1) < GATE-EPS).any(1)
            if not fail.any():
                break
            pool[np.flatnonzero(pool)[fail]] = False
            waves.append(int(fail.sum()))
        safe = np.zeros_like(pool)
        safe[pool] = (self.values(pool, bound=-1) >= GATE+EPS).all(1)
        groups = list(_groups(pool, self.incoming, safe))
        return pool, safe, waves, groups

    def _search(self, group, safe, seed, budget):
        """先查大集合。失败时仅分支删除目标或在失败眼可能有害的已选源。"""
        count = len(group)
        best = seed[group].copy()
        lower = int(best.sum())
        bits = {i: 1 << k for k, i in enumerate(group)}
        whole = (1 << count)-1
        queue, seen = [(-count, whole)], {whole}
        nodes = 0
        mask = np.zeros(self.size, bool)
        while queue and -queue[0][0] > lower and nodes < budget:
            size, packed = heapq.heappop(queue)
            nodes += 1
            mask[group] = [bool(packed & bits[i]) for i in group]
            targets = group[mask[group] & ~safe[group]]
            failures = np.argwhere(self.values(mask, targets) < GATE)
            if not len(failures):
                best, lower = mask[group], -size
                break
            if -size-1 <= lower:
                continue
            def clause(row_eye):
                row, eye = row_eye
                i = targets[row]
                return sorted({i} | {j for j in self.harm[i][eye] if mask[j]})
            conflict = min(map(clause, failures), key=lambda v: (len(v), v))
            for j in conflict:
                child = packed ^ bits[j]
                if child not in seen:
                    if len(seen) >= 4*budget+1:
                        return best, nodes, -size
                    heapq.heappush(queue, (size+1, child))
                    seen.add(child)
        upper = max(lower, -queue[0][0] if queue else 0)
        return best, nodes, upper

    def solve(self, budget=BUDGET):
        if not isinstance(budget, int) or budget < 0:
            raise ValueError("node budget")
        masks, history, raw = self.withdrawal()
        pool, safe, waves, groups = self.reduce()
        seed = masks["stable"]
        if (seed & ~pool).any():
            raise ArithmeticError("inconsistent elimination")
        out = np.zeros_like(pool)
        search = []
        for group in groups:
            best, nodes, upper = self._search(group, safe, seed, budget)
            out[group] = best
            search.append((len(group), nodes, int(best.sum()), upper))
        masks["joint"] = out
        for m in masks.values():
            if (self.values(m) < GATE).any():
                raise ArithmeticError("infeasible combined solution")
        stats = dict(candidates=self.size, edges=sum(map(len, self.incoming)),
                     raw_sizes=sorted([len(g) for g in raw], reverse=True),
                     bound_waves=waves, guaranteed=int(safe.sum()), search=search,
                     upper=sum(x[3] for x in search), fallbacks=self.fallbacks,
                     nonzeros=sum(len(r.diff) for pair in self.rows for r in pair))
        return masks, history, stats

    def export(self, mask, path):
        """新建完整场，核对重载后双眼实际份额。调用方另作训练界检查。"""
        dst = rc.transport(self.rig, self.source, self.delta(mask))
        with open(path, "xb") as stream:
            np.savez(stream, **dst)
        actual = read(path)
        if any(not np.array_equal(actual[key], dst[key]) for key in KEYS):
            raise ArithmeticError("state round trip")
        pair = rc.views(self.rig, actual)
        chosen = shares(pair)[self.idx[mask]]
        error = float(np.max(np.abs(self.values(mask)-chosen), initial=0.))
        if (chosen < GATE).any() or not error <= EPS:
            raise ArithmeticError("full renderer disagrees")
        return actual, pair, error
