"""Exact additive certificates for the *stored binary64 individual losses*."""
from heapq import merge
from math import lcm
import hashlib

import numpy as np

from source import SITES, LIGHTS, require
from stress import hard_limits


UNIT = 1 << 54  # ticks per metre. Verify representability rather than round.
MAX_K = 20_000


def ticks(x):
    w = x*UNIT
    require(np.all(np.isfinite(w) & (w >= 0) & (w < 2**62)), "tick range")
    y = w.astype(np.int64)
    require(np.array_equal(y, w), "inexact tick conversion")
    return y


def isum(x):
    """Exact Python integer sum without accumulating a large int64 total."""
    require(x.dtype == np.int64 and x.size < 2**22, "sum range")
    return (int((x >> 30).sum()) << 30) + int((x & ((1 << 30)-1)).sum())


def prefix(order, gain):
    v = [0]
    for i in order:
        v.append(v[-1]+gain(i))
    return v


class Frontier:
    """For frozen nonnegative fine gains and bad-row reductions 0,1,2."""

    def __init__(self, orders, gain, cap):
        self.order = orders
        self.pref = [prefix(o, gain) for o in orders]
        self.cap = cap
        # Among tied fine gains take a larger bad-count benefit first.
        self.mix = [0]
        i = j = 0
        a, b = orders[:2]
        for _ in range(min(cap, len(a)+len(b))):
            if i == len(a) or (j < len(b) and gain(b[j]) >= gain(a[i])):
                j += 1
            else:
                i += 1
            self.mix.append(j)

    def point(self, budget, need):
        """Return (max gain, achieved bad reduction, prefix counts) or None."""
        require(0 <= budget <= self.cap and need >= 0, "queries")
        best = None
        a, b, c = self.pref
        for k2 in range(min(budget, len(c)-1)+1):
            other = min(budget-k2, len(self.mix)-1)
            k1 = max(need-2*k2, self.mix[other])
            if k1 > min(other, len(b)-1):
                continue
            k0 = other-k1
            value = (a[k0]+b[k1]+c[k2], k1+2*k2, (k0, k1, k2))
            if best is None or best < value:
                best = value
        return best


class Budget:
    def __init__(self, data, summary):
        self.a = data
        self.m0 = ticks(data["M"])
        self.n = len(self.m0)
        self.old = summary["TT", "own_D"]["old_gt1"]
        self.pc = [ticks(data["P0"]), ticks(data["P1"])]
        self.pair = [(data["site"] == s) & data["f"+str(t)]
                     for s in range(3) for t in range(2)]
        self.nfine = [int(g.sum()) for g in self.pair]
        self.common = lcm(*self.nfine)
        self.weights = [self.common//n for n in self.nfine]
        self.den = 6*UNIT*self.common
        self.offset = [isum(self.m0[g]-self.pc[j % 2][g]) for j, g in enumerate(self.pair)]
        self.pc_gap = sum(v*w for v, w in zip(self.offset, self.weights))
        self.required = 10_000*self.pc_gap-self.den  # 0.1 mm = 1/10000 m
        self.codes = data["site"]*4 + data["f0"] + 2*data["f1"]
        self.weights_by_code = []
        for j in range(3):
            x, y = self.weights[2*j:2*j+2]
            self.weights_by_code.extend([0, x, y, x+y])
        self.isfine = data["f0"] | data["f1"]
        self.original_bad = self.m0 > UNIT
        self.m_bad = int(self.original_bad.sum())
        self.mult = data["mult"]
        self.m_rep = int(self.mult[self.original_bad].sum())
        self.limits = {}
        for label in ("pool", *SITES):
            j = (np.ones(self.n, bool) if label == "pool"
                 else data["site"] == SITES.index(label))
            f, h = ticks(data["F"][j]), ticks(data["H"][j])
            self.limits[label] = (j, int(self.original_bad[j].sum()),
                                  min(int((f > UNIT).sum()), int((h > UNIT).sum())),
                                  min(isum(f), isum(h)), isum(self.m0[j]))
        self.six = summary["TT", "M"]["fine_mean_mm"]
        self.base = summary["TT", "own_P"]["fine_mean_mm"]
        require(abs(self.pc_gap*1000/self.den - (self.six-self.base)) < 1e-10, "integer M-PC")

    def setup(self, menu):
        self.menu = menu
        alt = ticks(self.a[menu]) if menu != "free" else np.zeros(self.n, dtype=np.int64)
        self.saving = np.maximum(self.m0-alt, 0)
        self.fix = self.original_bad & (alt <= UNIT)
        self.value = self.fix*self.mult
        self.useful = self.saving > 0

    def gain(self, i):
        return int(self.saving[i])*self.weights_by_code[self.codes[i]]

    def order(self, mask, cap=MAX_K):
        """Merge sorted homogeneous groups, exact order, deterministic ties."""
        def part(weight, ix):
            for i in ix:
                y = int(self.saving[i])
                yield (-weight*y, -int(self.value[i]), -y, int(i))
        sets = []
        for code, weight in enumerate(self.weights_by_code):
            idx = np.flatnonzero(mask & (self.codes == code))
            if not len(idx):
                continue
            # Within a group the nonzero weight is constant. A zero-weight group
            # is sorted by bad reduction first, then reduction in union loss.
            y, v = -self.saving[idx], -self.value[idx]
            order = np.lexsort((v, y) if weight else (y, v))
            sets.append(part(weight, idx[order[:cap]]))
        out = []
        for *_, i in merge(*sets):
            out.append(i)
            if len(out) == cap:
                break
        return out

    def equal_cut(self):
        if self.required <= 0:
            return [], 0, 0
        v, picked = 0, []
        for i in self.order(self.useful & self.isfine):
            last = v
            v += self.gain(i)
            picked.append(i)
            if 10000*v >= self.required:
                return picked, last, v
        raise ValueError("increase proof prefix or declare unresolved")

    def certify_cut(self, picked, gain_less, gain_at, out):
        # Verify both extremal sums without reusing the heap or the order.
        # For t equal to the kth gain, sum of largest j <= j*t + sum (g-t)_+.
        k = len(picked)
        t = gain_at-gain_less
        require(k > 0 and t > 0, "positive fine cut")
        above = ties = excess = 0
        for s in range(3):
            for mask in (1, 2, 3):
                j = self.a["site"] == s
                w = 0
                for h in range(2):
                    fine = self.a["f"+str(h)]
                    if mask & (1 << h):
                        j &= fine
                        w += self.weights[2*s+h]
                    else:
                        j &= ~fine
                cut, rest = divmod(t, w)
                if cut > int(self.saving.max()):
                    continue
                gt = j & (self.saving > cut)
                n = int(gt.sum())
                above += n
                if rest == 0:
                    ties += int((j & (self.saving == cut)).sum())
                excess += isum(self.saving[gt])*w - n*t
        require(above < k <= above+ties and k*t+excess == gain_at and
                10000*gain_less < self.required <= 10000*gain_at, "dual cut")
        out["dual"].append(dict(menu=self.menu, k=k, strictly_above=above,
                                equal=ties, cut=t, excess=excess))

    def witness(self, how, picked, gain_less, gain_at, out):
        stationwise = how == "per_site"
        labels = SITES if stationwise else ("pool",)
        picked = np.array(picked, dtype=np.int64)
        selected = np.zeros(self.n, dtype=bool)
        selected[picked] = True
        extra_lb, reachable = 0, True
        for tag in labels:
            j, before, upper, _, _ = self.limits[tag]
            b = max(0, before-upper)
            overlap = int((self.fix & self.isfine & j).sum())
            extra_lb += max(0, b-overlap)
            count = max(0, b-int((selected & self.fix & j).sum()))
            ix = np.flatnonzero(j & self.fix & ~self.isfine)
            selected[ix[np.argsort(-self.saving[ix], kind="stable")[:count]]] = True
        lower = len(picked)+extra_lb
        single_fail = 0
        delta = self.saving*selected
        residual = self.m0-delta
        diff = [self.offset[k]-isum(delta[g]) for k, g in enumerate(self.pair)]
        mean_gap = sum(c*w for c, w in zip(diff, self.weights))
        bad = residual > UNIT
        gross = int(self.mult[bad].sum())
        per_pair_ok = all(v*1000 <= n*UNIT for v, n in zip(diff, self.nfine))
        eligible = True
        for site in ("pool", *SITES):
            j, before, upper, cap, raw = self.limits[site]
            after = int(bad[j].sum())
            e = isum(residual[j])
            ok = (after <= upper and e <= cap)
            if site in labels:
                eligible &= ok
            if site != "pool" and not ok:
                single_fail += 1
            impossible = int(before-(j & self.fix).sum()) > upper or raw-isum(self.saving[j]) > cap
            out["witness"].append(dict(
                menu=self.menu, scope=how, check=site, addresses=int(j.sum()),
                changed=int(selected[j].sum()), fine_changed=int((j & self.isfine & selected).sum()),
                union_gt1_old=before, union_gt1_cap=upper, union_gt1_new=after,
                repair_fine_max=int((j & self.fix & self.isfine).sum()),
                union_mm_cap=1000*cap/UNIT/int(j.sum()), union_mm_new=1000*e/UNIT/int(j.sum()),
                union_ok=int(ok), impossible_any_k=int(impossible)))
            if impossible and site in labels:
                reachable = False
        passes = eligible and 10000*mean_gap <= self.den and per_pair_ok and 10*gross <= 3*self.old
        full = "impossible" if not reachable else ("exact" if passes and selected.sum() == lower
                                                  else "bounded" if passes else "unresolved")
        require(not passes or (reachable and selected.sum() >= lower), "witness contradiction")
        ids = np.flatnonzero(selected).astype("<i8")
        r = dict(menu=self.menu, scope=how, status=full, k_fine=len(picked),
                 fine_margin_before_mm=(10000*gain_less-self.required)/(10*self.den),
                 fine_margin_after_mm=(10000*gain_at-self.required)/(10*self.den),
                 outside_floor=extra_lb, joint_floor=lower, tried=len(ids),
                 k_if_proved=lower if full == "exact" else "",
                 six_mm=self.base+1000*mean_gap/self.den,
                 worst_delta_PC_mm=max(v*1000/(n*UNIT) for v, n in zip(diff, self.nfine)),
                 rep_gt1=gross, union_gt1=int(bad.sum()),
                 union_mm=1000*isum(residual)/UNIT/self.n, sites_failed=single_fail,
                 trial_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
        for k, (v, n) in enumerate(zip(diff, self.nfine)):
            r[SITES[k//2]+LIGHTS[k % 2]+"_delta_mm"] = 1000*v/(n*UNIT)
        out["budget"].append(r)
        # Exact integers define the two sides of the critical strict inequality.
        if not stationwise:
            out["proof"].append(dict(menu=self.menu, k=len(picked), before=10000*gain_less,
                                     target=self.required, after=10000*gain_at, scale_mm=10*self.den,
                                     sum_weights_lcm=self.common, ticks_m=UNIT))
        return lower

    def trace(self, out, k0):
        orders = [self.order(self.useful & (self.value == j)) for j in range(3)]
        frontier = Frontier(orders, self.gain, MAX_K)
        n1, n2 = len(orders[1]), len(orders[2])
        require(n1+n2 == self.fix.sum(), "short prefix")
        for budget in sorted(set([0, 100, 500, 1000, 2000, 3000, k0-1, k0, 4000, 8000,
                                  self.n//100, 2*self.n//100])):
            max_r = 2*min(n2, budget)+min(n1, max(0, budget-n2))
            for need in sorted(set([0, max_r//4, max_r//2, 3*max_r//4, max_r])):
                value, benefit, counts = frontier.point(budget, need)
                chosen = np.array([i for order, k in zip(orders, counts) for i in order[:k]],
                                  dtype=np.int64)
                require(int(self.value[chosen].sum()) == benefit and benefit >= need and
                        len(chosen) <= budget, "Pareto witness")
                r = dict(menu=self.menu, cap=budget, need_rep_reduction=need, n0=counts[0],
                         n1=counts[1], n2=counts[2], rep_gt1=self.m_rep-benefit,
                         fine_best_mm=self.base+1000*(self.pc_gap-value)/self.den,
                         witness_union_gt1=self.m_bad-counts[1]-counts[2],
                         witness_union_mm=1000*(int(self.limits["pool"][-1]) -
                                                isum(self.saving[chosen]))/UNIT/self.n)
                out["frontier"].append(r)


def run_budget(buffers, summary, out):
    data = {k: np.concatenate([b[k] for b in buffers]) for k in buffers[0]}
    buffers.clear()
    work = Budget(data, summary)
    hard_limits(work, out, UNIT)
    for menu in ("DP", "DPH", "DPHF", "free"):
        work.setup(menu)
        picked, before, after = work.equal_cut()
        work.certify_cut(picked, before, after, out)
        k = work.witness("pool", picked, before, after, out)
        work.witness("per_site", picked, before, after, out)
        if menu in ("DPH", "DPHF"):
            work.trace(out, k)
