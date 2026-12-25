"""Exact checking of a small two-view box-average strip LP, with synthetic inputs only.

The numerical solver merely proposes primal/dual vectors. All acceptance checks
and the independent box renderer use fractions. Coordinates are in metres.
"""
from dataclasses import dataclass, replace
from fractions import Fraction as F


def rat(x):
    return F(str(x))


@dataclass(frozen=True)
class Pixel:
    view: int
    left: F
    right: F
    bottom: F
    top: F
    low: F
    high: F

    def __post_init__(self):
        for attr in ("left", "right", "bottom", "top", "low", "high"):
            object.__setattr__(self, attr, rat(getattr(self, attr)))
        if type(self.view) is not int or self.view not in (0, 1):
            raise ValueError("two view indices 0 and 1")
        if not (self.left < self.right and self.bottom < self.top and 0 <= self.low <= self.high <= 1):
            raise ValueError("invalid rectangle or intensity interval")

    @property
    def area(self):
        return (self.right-self.left)*(self.top-self.bottom)


@dataclass(frozen=True)
class Scene:
    s: tuple
    L: F
    q: F
    cap: tuple
    target: tuple
    pixels: tuple
    dx: tuple = (0, 0)
    dy: tuple = (0, 0)

    def __post_init__(self):
        for attr in ("L", "q"):
            object.__setattr__(self, attr, rat(getattr(self, attr)))
        for attr in ("s", "cap", "target", "dx", "dy"):
            v = tuple(map(rat, getattr(self, attr)))
            if len(v) != 2:
                raise ValueError("expected pair")
            object.__setattr__(self, attr, v)
        object.__setattr__(self, "pixels", tuple(self.pixels))
        if self.L < 0 or any(abs(s)*self.L >= 1 for s in self.s):
            raise ValueError("no-fold hypothesis violated")
        if self.cap[0] > self.cap[1] or self.target[0] >= self.target[1]:
            raise ValueError("bad height cap or target")
        if not all(isinstance(p, Pixel) for p in self.pixels):
            raise ValueError("invalid pixel")

    def canonical(self):
        rows = []
        for p in self.pixels:
            u, v = self.dx[p.view], self.dy[p.view]
            rows.append(replace(p, left=p.left-u, right=p.right-u, bottom=p.bottom-v, top=p.top-v))
        return replace(self, pixels=tuple(rows), dx=(0, 0), dy=(0, 0))


def outer_cell(scene, ex, ey, varying_size=False):
    """Outer cover about ONE common calibration. ex, ey bound edge drift per view."""
    x, y = tuple(map(rat, ex)), tuple(map(rat, ey))
    if len(x) != 2 or len(y) != 2 or min(x+y) < 0:
        raise ValueError("expected nonnegative per-view calibration radii")
    pixels = []
    for p in scene.pixels:
        a, b = x[p.view], y[p.view]
        w, t = p.right-p.left, p.top-p.bottom
        if varying_size:
            overlap = max(0, w-2*a)*max(0, t-2*b)/((w+2*a)*(t+2*b))
        else:
            overlap = max(0, w-a)*max(0, t-b)/(w*t)
        loss = 1-overlap
        pixels.append(replace(p, low=max(0, p.low-loss), high=min(1, p.high+loss)))
    return replace(scene, pixels=tuple(pixels))


def point_bound(interval, target, y0, K, cap=None):
    """Necessary point interval from a mean and a vertical Lipschitz constant."""
    a, b = map(rat, target)
    lo, hi = map(rat, interval)
    y0, K = rat(y0), rat(K)
    if a >= b or K < 0 or lo > hi:
        raise ValueError("invalid interval or vertical constant")
    r = K*((b-y0)*abs(b-y0)-(a-y0)*abs(a-y0))/(2*(b-a))
    if cap is None:
        return lo-r, hi+r
    l, h = map(rat, cap)
    if l > h or max(l, lo-r) > min(h, hi+r):
        raise ValueError("empty point interval")
    return max(l, lo-r), min(h, hi+r)


def orders(groups, bounds=None, left=None):
    """All shuffles of ordered per-view boundaries and the query, ties allowed."""
    if not any(groups):
        yield ()
        return
    for i, items in enumerate(groups):
        if items:
            next_left = left
            if bounds is not None:
                a, b = bounds[items[0]]
                next_left = a if left is None else max(a, left)
                if next_left > b:
                    continue
            tail = groups[:i]+(items[1:],)+groups[i+1:]
            if bounds is not None and any(g and bounds[g[0]][1] < next_left for g in tail):
                continue
            for seq in orders(tail, bounds, next_left):
                yield (items[0],)+seq


def positions(scene, e):
    """Outer interval for the inverse boundary x. Only strict inversions are pruned."""
    if e is None:
        return scene.q, scene.q
    view, b = e
    s = scene.s[view]
    vals = [scene.q+(b-scene.q+s*h)/(1-s*t)
            for h in scene.cap for t in (-scene.L, scene.L)]
    return min(vals), max(vals)


def admissible(scene, events):
    support = {e: positions(scene, e) for g in events for e in g}
    yield from orders(events, support)


@dataclass(frozen=True)
class Block:
    y0: F
    y1: F
    order: tuple
    mass: tuple          # one nonnegative variable per distinct endpoint of the cap
    gaps: tuple          # each gap has (column, binary material, slope) rays


class Model:
    """Standard form Ax=b, x>=0. c dot x is the mean height on the ground target."""

    def row(self, rhs):
        self.b.append(rhs)
        return len(self.b)-1

    def column(self, terms, obj=F(0)):
        self.A.append({k: v for k, v in terms.items() if v})
        self.c.append(obj)
        return len(self.c)-1

    def __init__(self, scene, max_blocks=4000):
        g = self.scene = scene.canonical()
        self.A, self.b, self.c, self.blocks = [], [], [], []
        self.caps = tuple(sorted(set(g.cap)))
        self.slopes = tuple(sorted({-g.L, g.L}))
        a, b = g.target
        cuts = sorted({a, b} | {y for p in g.pixels for y in (p.bottom, p.top)})
        obs = []
        for p in g.pixels:
            low = self.row(p.low*p.area)
            if p.low == p.high:
                obs.append([low])
            else:
                high = self.row(p.high*p.area)
                self.column({low: -1})
                self.column({high: 1})
                obs.append([low, high])
        for y, z in zip(cuts, cuts[1:]):
            active = {i: p for i, p in enumerate(g.pixels) if p.bottom <= y and z <= p.top}
            target = a <= y and z <= b
            if not active and not target:
                continue
            mass_row = self.row(z-y)
            groups = tuple(tuple((v, x) for x in sorted({x for p in active.values()
                           if p.view == v for x in (p.left, p.right)})) for v in (0, 1))
            for seq in admissible(g, groups+((None,),)):
                if len(self.blocks) >= max_blocks:
                    raise ValueError("small problems only, order budget exceeded")
                root = seq.index(None)
                eq = {k: self.row(F(0)) for k, event in enumerate(seq) if event is not None}
                mass = []
                for h in self.caps:
                    col = {mass_row: 1}
                    for k, r in eq.items():
                        v, x = seq[k]
                        col[r] = g.q-x-g.s[v]*h
                    mass.append(self.column(col, h/(b-a) if target else F(0)))
                gaps = []
                for j in range(len(seq)-1):
                    rays = []
                    for t in self.slopes:
                        col = {}
                        for k, r in eq.items():
                            if min(root, k) <= j < max(root, k):
                                col[r] = (1 if k > root else -1)*(1-g.s[seq[k][0]]*t)
                        rays.append((self.column(col), 0, t))
                        white = col.copy()
                        for i, p in active.items():
                            if seq.index((p.view, p.left)) <= j < seq.index((p.view, p.right)):
                                for row in obs[i]:
                                    white[row] = 1-g.s[p.view]*t
                        rays.append((self.column(white), 1, t))
                    gaps.append(tuple(rays))
                self.blocks.append(Block(y, z, seq, tuple(mass), tuple(gaps)))

    def check(self, proof):
        """Exact certificate. Fail closed on any nonzero violation, including the gap."""
        side = proof["side"]
        if side not in ("min", "max", "empty"):
            raise ValueError("invalid side")
        y = unpack(proof["dual"], len(self.b))
        val = sum(a*b for a, b in zip(self.b, y))
        sign = {"min": 1, "max": -1, "empty": 0}[side]
        for col, c in zip(self.A, self.c):
            if sum(v*y[i] for i, v in col.items()) > sign*c:
                raise ValueError("dual inequality failed")
        if not sign:
            if val <= 0:
                raise ValueError("no contradiction")
            return None
        x = unpack(proof["primal"], len(self.c))
        lhs = [F(0)]*len(self.b)
        for u, col in zip(x, self.A):
            if u < 0:
                raise ValueError("negative primal")
            if u:
                for k, v in col.items():
                    lhs[k] += u*v
        if lhs != self.b or val != sign*sum(u*v for u, v in zip(x, self.c)):
            raise ValueError("primal equation or gap failed")
        value = sign*val
        if render(self.scene, self.strips(x)) != value:
            raise ValueError("independent rendering failed")
        return value

    def strips(self, x):
        """Turn positive blocks into literal finite-width y strips, with true PWL terrain."""
        out = []
        cursor = {}
        for blk in self.blocks:
            mass = sum(x[j] for j in blk.mass)
            if not mass:
                continue
            h = sum(x[j]*c for j, c in zip(blk.mass, self.caps))/mass
            y = cursor.get(blk.y0, blk.y0)
            cursor[blk.y0] = y+mass
            pieces = [(x[j]/mass, color, slope) for rays in blk.gaps
                      for j, color, slope in rays if x[j]]
            left = blk.gaps[:blk.order.index(None)]
            x0 = self.scene.q-sum(x[j] for rays in left for j, _, _ in rays)/mass
            h0 = h-sum(x[j]*t for rays in left for j, _, t in rays)/mass
            out.append((y, y+mass, x0, h0, pieces))
        return out


def unpack(sparse, size):
    values = [F(0)]*size
    for key, val in sparse.items():
        i = int(key)
        if str(i) != key or not 0 <= i < size:
            raise ValueError("invalid column")
        values[i] = rat(val)
    return values


def overlap(x, y, a, b):
    return max(F(0), min(y, b)-max(x, a))


def render(scene, strips):
    """Verify disjoint layers, clip actual projected segments and re-integrate all pixels."""
    g = scene.canonical()
    a, b = g.target
    height = area = F(0)
    obs = [F(0)]*len(g.pixels)
    prev = None
    for y, z, start, h0, pieces in strips:
        if y >= z or (prev is not None and y < prev):
            raise ValueError("overlapping strips")
        prev = z
        x, h, hq = start, h0, h0
        for width, white, t in pieces:
            if width <= 0 or white not in (0, 1) or abs(t) > g.L:
                raise ValueError("invalid terrain piece")
            end, hh = x+width, h+t*width
            hq += t*max(F(0), min(width, g.q-x))
            if white:
                for j, p in enumerate(g.pixels):
                    s = g.s[p.view]
                    obs[j] += overlap(y, z, p.bottom, p.top)*overlap(x-s*h, end-s*hh, p.left, p.right)
            x, h = end, hh
        if not g.cap[0] <= hq <= g.cap[1]:
            raise ValueError("physical height cap")
        dy = overlap(y, z, a, b)
        height += dy*hq
        area += dy
    if area != b-a:
        raise ValueError("missing target support")
    for p, value in zip(g.pixels, obs):
        if sum(overlap(y, z, p.bottom, p.top) for y, z, *_ in strips) != p.top-p.bottom:
            raise ValueError("missing pixel support")
        if not p.low*p.area <= value <= p.high*p.area:
            raise ValueError("box integral mismatch")
    return height/(b-a)


def propose(model, side):
    """Use one-thread HiGHS only as a hint. A missed rational reconstruction raises."""
    import warnings
    import numpy as np
    from scipy.optimize import linprog, OptimizeWarning
    from scipy.sparse import csc_matrix, eye, hstack
    from threadpoolctl import threadpool_info

    if any(p["num_threads"] != 1 for p in threadpool_info()):
        raise RuntimeError("set all CPU thread limits to 1")
    entries = [(r, k, float(v)) for k, col in enumerate(model.A) for r, v in col.items()]
    rows, cols, data = zip(*entries)
    m, n = len(model.b), len(model.A)
    A = csc_matrix((data, (rows, cols)), shape=(m, n))
    c = np.array(model.c, dtype=float)*(1 if side == "min" else -1)
    if side == "empty":
        A = hstack([A, eye(m), -eye(m)], format="csc")
        c = np.r_[np.zeros(n), np.ones(2*m)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads.*",
                                category=OptimizeWarning)
        ans = linprog(c, A_eq=A, b_eq=np.array(model.b, float), method="highs-ds",
                      options={"threads": 1, "primal_feasibility_tolerance": 1.e-9,
                               "dual_feasibility_tolerance": 1.e-9})
    if ans.status == 2 and side == "min":
        return propose(model, "empty")
    if not ans.success:
        raise ArithmeticError(ans.message)

    def encode(vec):
        result = {}
        for i in np.flatnonzero(vec):
            v = F(float(vec[i])).limit_denominator(10**6)
            if v:
                result[str(i)] = str(v)
        return result

    proof = {"side": side, "dual": encode(ans.eqlin.marginals)}
    if side != "empty":
        proof["primal"] = encode(ans.x)
    model.check(proof)
    return proof


def verify(model, proofs):
    """Return the sharp exact endpoints or None for certified infeasibility."""
    sides = [p["side"] for p in proofs]
    if sides == ["empty"]:
        model.check(proofs[0])
        return None
    if sides != ["min", "max"]:
        raise ValueError("incomplete certificate")
    return tuple(model.check(p) for p in proofs)


def solve(scene):
    model = Model(scene)
    proofs = [propose(model, "min")]
    if proofs[0]["side"] != "empty":
        proofs.append(propose(model, "max"))
    return verify(model, proofs), proofs
