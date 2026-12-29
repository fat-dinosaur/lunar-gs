"""R231. Outward base-2 fixed-point intervals for the R230 synthetic problem.

No code imports from other reviews. Binary floating point only proposes
trial heights. All acceptance checks and saved bounds use integers.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
from fractions import Fraction as Q
from math import factorial, isqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BITS = 28
S = 2**BITS                  # one tick is 1/S
SEG = 32
MATS = ("plain", "plus", "minus")
FACES = dict(true=0, flat=None, up4=4, down4=-4, up8=8)
SAMPLES = dict(a=slice(49), b=slice(49, None), j=slice(None))
RANGE = 2**63


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def source(filename, sha):
    content = (HERE.parent / filename).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(content).hexdigest() == sha, filename)
    return content.decode("utf-8")


def floor(x):
    return x.numerator // x.denominator


def ceil(x):
    return -floor(-x)


def small(n):
    require(0 <= n < RANGE, "int64 guard")


class Box:
    """Bounds are ticks, with an unbounded Python integer for overflow checks."""
    def __init__(self, lo, hi):
        self.lo, self.hi = np.int64(lo), np.int64(hi)
        require(np.all(self.lo <= self.hi), "empty interval")
        self.peak = max(abs(int(np.min(self.lo))), abs(int(np.max(self.hi))))
        small(self.peak)

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __add__(self, b):
        small(self.peak + b.peak)
        return Box(self.lo + b.lo, self.hi + b.hi)

    def __sub__(self, b):
        return self + (-b)

    def __mul__(self, b):
        small(self.peak * b.peak)
        x, y = self.lo * b.lo, self.lo * b.hi
        z, w = self.hi * b.lo, self.hi * b.hi
        low = np.minimum(np.minimum(x, y), np.minimum(z, w))
        high = np.maximum(np.maximum(x, y), np.maximum(z, w))
        return Box(low >> BITS, -((-high) >> BITS))

    def __truediv__(self, b):
        small(self.peak * S)
        require(np.min(b.lo) > 0, "nonpositive denominator")
        low = self.lo * S // np.where(self.lo < 0, b.lo, b.hi)
        high = -((-self.hi * S) // np.where(self.hi > 0, b.lo, b.hi))
        return Box(low, high)

    def scale(self, n):
        # Only exact, small integers go through here.
        n = np.int64(n)
        small(self.peak * max(abs(int(np.min(n))), abs(int(np.max(n)))))
        x, y = self.lo * n, self.hi * n
        return Box(np.minimum(x, y), np.maximum(x, y))

    def div(self, n):
        require(0 < n < 10**6, "bad integer divisor")
        return Box(self.lo // n, -((-self.hi) // n))

    def sum_last(self):
        small(self.peak * self.lo.shape[-1])
        return Box(self.lo.sum(axis=-1), self.hi.sum(axis=-1))

    def pad(self, n):
        small(self.peak + n)
        return Box(self.lo - n, self.hi + n)

    def sqrt(self):
        require(0 <= self.lo <= self.hi, "scalar sqrt")
        return Box(isqrt(int(self.lo) * S), isqrt(int(self.hi) * S) + 1)

    def view(self, key):
        return Box(self.lo[key], self.hi[key])

    def trial(self):
        return (self.lo.astype(float) + self.hi.astype(float)) / (2 * S)


def num(x):
    v = Q(x) * S
    return Box(floor(v), ceil(v))


def stack(xs):
    return Box(np.stack([x.lo for x in xs]), np.stack([x.hi for x in xs]))


def choose(cond, a, b):
    return Box(np.where(cond, a.lo, b.lo), np.where(cond, a.hi, b.hi))


def atan_pair(d):
    # Two successive partial sums of atan(1/d).
    x = sum(Q((-1)**i, (2*i + 1) * d**(2*i + 1)) for i in range(18))
    return x, x + Q(1, 37 * d**37)


L5, H5 = atan_pair(5)
L239, H239 = atan_pair(239)
PI = Box(floor((16*L5 - 4*H239) * S), ceil((16*H5 - 4*L239) * S))
ONE, K = num(1), PI.div(18)
M0 = num(Q(16, 100)) / num(10).sqrt()
M = (M0, M0.scale(3))
ALBEDO = num(Q(12, 100))


def sincos(x):
    small(x.peak + int(PI.lo))
    turns = (x.lo + PI.lo // 4) // (PI.lo // 2)
    u = x - PI.scale(turns).div(2)
    require(u.peak * 5 <= 4 * S, "trig reduction")
    y = u * u
    s = c = ONE
    for j in range(10, 0, -2):
        s = ONE - (y * s).div(j * (j + 1))
    for j in range(12, 0, -2):
        c = ONE - (y * c).div(j * (j - 1))
    s, c = (s * u).pad(1), c.pad(1)
    a, b = choose(turns % 2 == 0, s, c), choose(turns % 2 == 0, c, -s)
    return choose(turns % 4 < 2, a, -a), choose(turns % 4 < 2, b, -b)


def log_box(x):
    require(np.min(x.lo) > 0, "log domain")
    t = (x - ONE) / (x + ONE)
    require(t.peak * 3 <= S, "log reduction")
    y = t * t
    w = ONE.div(17)
    for i in range(15, 0, -2):
        w = ONE.div(i) + y * w
    return (w * t).scale(2).pad(1)


def gl(order):
    if order == 3:
        a = num(Q(3, 5)).sqrt().div(2)
        b = num(Q(5, 18))
        points = [-a, num(0), a]
        weights = [b, num(Q(4, 9)), b]
    else:
        require(order == 5, "order")
        y = num(Q(10, 7)).sqrt().scale(2)
        a, b = (num(5) + y).sqrt().div(6), (num(5) - y).sqrt().div(6)
        c = num(70).sqrt().scale(13)
        l, h = (num(322) - c).div(1800), (num(322) + c).div(1800)
        points = [-a, -b, num(0), b, a]
        weights = [l, h, num(Q(64, 225)), h, l]
    dx, dy = zip(*itertools.product(points, repeat=2))
    w = stack([a*b for a, b in itertools.product(weights, repeat=2)])
    require(np.min(w.lo) > 0 and w.lo.sum() <= S <= w.hi.sum(), "weights")
    return stack(dx), stack(dy), w


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


def squared(a):
    return dot(a, a)


def constants():
    data = json.loads(source("R201/directions.json",
        "7c13f774fa377949a6ff151190dbb5567026d971a14b49c2eca7fd33aaa65753"),
        parse_float=Q)
    R = data["basis"]
    require(squared(R[0]) == squared(R[1]) < Q("1.001")**2 and dot(*R) == 0, "basis")
    a = data["view_shear"]
    parallax = [x-y for x, y in zip(*a)]
    norm = num(squared(parallax)).sqrt()
    e = [num(x)/norm for x in parallax]
    cameras = []
    for i, (s, v) in enumerate(zip(data["solar"], data["views"])):
        u = [x/s[2] for x in s[:2]]
        # In R221 the emergence term uses view_shear, not rounded view XY.
        b = [(s[k] + v[2]*a[i][k])/(s[2]+v[2]) for k in range(2)]
        alt = [(s[k] + v[k])/(s[2]+v[2]) for k in range(2)]
        for row in R:
            x, y = num(dot(row, b)), num(dot(row, alt))
            require((x.lo, x.hi) == (y.lo, y.hi), "first-pass decimal convention")
        for vec, lim in [(u, "1.51"), (b, "0.71"), (a[i], "0.41")]:
            require(squared(vec) < Q(lim)**2, "curvature constants")
        cameras.append([[num(dot(row, vec)) for row in R] for vec in (u, b, a[i])])
    return [[num(x) for x in row] for row in R], cameras, e


R, CAM, E = constants()
SHIFT = [dot(row, E) for row in R]
D = stack([num(Q(4*(2*i-SEG), 5*SEG) - Q(8, 5)) for i in range(SEG+1)])
D = D.view((slice(None), None, None))
ANCHORS = np.array([p for grid in ((-64, -44, -20, 0, 20, 44, 64),
                                    (-54, -32, -10, 10, 32, 54))
                    for p in itertools.product(grid, repeat=2)], dtype=np.int64)


def verify_constants():
    """Rational checks for the analytic inequalities in PROOF.md."""
    require(0 < int(PI.lo) and Q(int(PI.hi), 18*S) < Q(".175"), "pi")
    require(Q(4, 5)**13 * S < factorial(13) and
            Q(4, 5)**14 * S < factorial(14), "Taylor tails")
    require(2*Q(1, 3)**19 * S < 19*(1-Q(1, 9)), "atanh tail")
    # Direction, gradient, Hessian, third derivative and ray contraction.
    a, b, k, m = map(Q, ("0.41", "1.001", ".175", ".16"))
    g, h, t = map(Q, (".161", ".029", ".005"))
    require(m*b < g and m*b*b*k < h and m*b**3*k*k < t, "terrain")
    delta = 1-a*g
    speed, accel = Q("1.072"), Q(".015")
    require(delta > 0 and 1/delta < speed and a*h/delta**3 < accel, "projection")
    require(k*b*a/delta < Q(".08"), "cosine via residual")
    dp, ddp = Q(".032"), Q(".0063")
    dt, ddt = Q(".188"), Q(".0027")
    require(h*speed < dp and t*speed**2+h*accel < ddp, "slope")
    require(k*b*speed < dt and k*b*accel < ddt, "angles")
    u, v, rho = Q(2), Q(".81"), Q(12, 88)
    for size, bound in [(Q("1.51"), u), (Q(".71"), v)]:
        require(1-size*g > 0 and size/(1-size*g) < bound, "LS")
    L1 = (u+v)*dp + rho*dt
    L2 = (u+v)*ddp + (u*u+v*v)*dp*dp + rho*(dt*dt+ddt) + (rho*dt)**2
    require(L1 < Q(".116") and L2 < Q(".029") and L2+L1*L1 < Q(".05"), "curvature")
    require(S < 10**9 and PENALTY == 4195, "tie and interpolation ticks")


def terrain(s):
    return dot(M, s) / K


def trial_height(t, ka):
    x, y = (a.trial() for a in t)
    u, v = (a.trial() for a in ka)
    m, n = (a.trial() for a in M)
    k = K.trial()
    z = 0
    for _ in range(4):
        r, s = x + u*z, y + v*z
        z = z - (k*z - m*np.sin(r) - n*np.sin(s)) / (
            k - m*u*np.cos(r) - n*v*np.cos(s))
    ticks = np.rint(z * S)
    require(np.all(np.abs(ticks) <= 2*S), "trial height")
    return Box(ticks, ticks)


def render(i, t, w):
    """Input t contains both phases at a projected image point before inversion."""
    u, b, a = CAM[i]
    ka = [K*x for x in a]
    z = trial_height(t, ka)
    s, c = zip(*(sincos(x + k*z) for x, k in zip(t, ka)))
    err = (terrain(s) - z).peak
    pad = ceil(Q(8, 100)*err)
    c = [x.pad(pad) for x in c]
    g = [x*y for x, y in zip(M, c)]
    response = (ONE - dot(u, g)) / (ONE - dot(b, g))
    plain = (response * w).sum_last()
    texture = (response * c[0] * w).sum_last() * ALBEDO
    return log_box(stack([plain, plain + texture, plain - texture])), err


def shifted(t, i, h):
    return [x - (K*y)*h for x, y in zip(t, CAM[i][2])]


def differences(order, j):
    """Matrices [material, d node, anchor], one per candidate."""
    x, y, w = gl(order)
    phase = [PI.scale(2*((5*j+1) % 13)).div(13),
             PI.scale(2*((7*j*j+3*j+2) % 17)).div(17)]
    t = [p + K*(row[0].scale(ANCHORS[:, 0, None]) + row[1].scale(ANCHORS[:, 1, None]))
         for p, row in zip(phase, R)]
    h = terrain([sincos(p)[0] for p in t])
    base = [p + K*dot(row, [x, y]) for p, row in zip(t, R)]
    ref1, r1 = render(0, shifted(base, 0, h), w)
    ref2, r2 = render(1, shifted(base, 1, h), w)
    unit = ref2.view(0) - ref1.view(0)
    for face, dh in FACES.items():
        if dh is None:
            p1, p2 = base, base
            correct = num(0)
        else:
            z = h + num(dh)
            p1, p2 = [shifted(base, i, z) for i in (0, 1)]
            correct = unit
        f, r3 = render(0, p1, w)
        g, r4 = render(1, [p + (K*axis)*D for p, axis in zip(p2, SHIFT)], w)
        yield face, (f + correct).view((slice(None), None, slice(None))) - g, max(r1, r2, r3, r4)


# The next part uses unbounded Python integers. For any vector of tick values
# v of size n, gram(v,v)/n**2 is its squared centered RMS in ticks.
def gram(u, v):
    return len(u)*sum(x*y for x, y in zip(u, v)) - sum(u)*sum(v)


PENALTY = ceil(Q(1, 20) * Q(8, 5*SEG)**2 / 8 * S)


def enclose(box):
    small(box.peak * 2)
    z = (box.lo + box.hi) // 2
    r = int(np.max(box.hi - z))
    u = z.tolist()
    require(len(u) == SEG+1 and len(u[0]) in (36, 49, 85), "grid")
    n = len(u[0])
    norms = [gram(p, p) for p in u]
    best = min(norms)
    upper = isqrt(best)//n + 1 + r
    for i, (p, q) in enumerate(zip(u, u[1:])):
        v = [y-x for x, y in zip(p, q)]
        b, c = gram(p, v), gram(v, v)
        if -c < b < 0:
            best = min(best, (norms[i]*c - b*b)//c)
    lower = isqrt(best)//n - r - PENALTY
    require(0 < lower <= upper, "RMS bound")
    return lower, upper, r


def stress_chord():
    # Endpoint norms alone cannot rule out a zero in the interior.
    u = np.array([1, -1]*18, dtype=np.int64)*S
    path = np.stack([u] + [-u]*SEG)
    try:
        enclose(Box(path, path))
    except ValueError as exc:
        require(str(exc) == "RMS bound", "wrong refusal")
    else:
        raise ValueError("ignored interior cancellation")
    # The midpoint has norm sqrt(8), smaller than either endpoint.
    p = np.array([3, -3, 4, -4]*9, dtype=np.int64)*S
    q = np.array([-3, 3, 4, -4]*9, dtype=np.int64)*S
    path = np.stack([p]+[q]*SEG)
    lo, hi, r = enclose(Box(path, path))
    require(lo == isqrt(8*S*S)-PENALTY and hi == isqrt(25*S*S//2)+1 and r == 0, "chord")
    # Separate exposures can fit two different constants, a common one cannot.
    x, y = [1]*49, [-1]*36
    require(gram(x, x) == gram(y, y) == 0 < gram(x+y, x+y), "exposure")


def decimal(x, places=9):
    # Print an exact, scaled integer, independent of float formatting.
    return f"{x // (10**places)}.{x % (10**places):0{places}d}"


def cases():
    raw = source("R229/pairs.csv",
        "b00865c36dc605d22ba2c4a12bff3ded374e52393a037c03fda0b6c55254dd37")
    for run in ("locked", "dense"):
        chosen = [(int(r["j"]), r["material"]) for r in csv.DictReader(io.StringIO(raw))
                  if r["run"] == run and r["choice"] not in ("reject", "true")]
        require(sorted(chosen) == sorted(itertools.product(range(12), MATS)), "cases")


def batch(order, j):
    data, residual = {}, 0
    for face, vals, err in differences(order, j):
        residual = max(residual, err)
        for k, mat in enumerate(MATS):
            for ph, sl in SAMPLES.items():
                data[mat, ph, face] = enclose(vals.view((k, slice(None), sl)))
    for mat in MATS:
        out = dict(order=order, j=j, material=mat, ray_residual=residual)
        ratios, gap12, gap23 = [], [], []
        for ph in SAMPLES:
            bounds = {f: data[mat, ph, f] for f in FACES}
            # No order information is needed for this bound. Each RMS is at
            # least the smallest lower bound. The runner-up cannot exceed the
            # second smallest feasible upper bound plus the tie tolerance.
            num_lo = min(b[0] for b in bounds.values())
            den_hi = sorted(b[1] for b in bounds.values())[1] + 1
            if ph != "j":
                # Post hoc strengthening. Even if a face is forced first,
                # the best remaining competitor has an upper bound <= den_hi.
                for forced in FACES:
                    rival = min(bounds[f][1] for f in FACES if f != forced)
                    require(rival + 1 <= den_hi, "alternative competitor")
                    require(2*bounds[forced][0] > den_hi, "single-phase refusal")
                ratios.append(10**9 * num_lo // den_hi)
                out[ph+"_ratio"] = decimal(ratios[-1])
            gap12.append(bounds["up4"][0] - bounds["true"][1])
            gap23.append(min(bounds[f][0] for f in ("down4", "up8", "flat")) - bounds["up4"][1])
            for f, (lo, hi, _) in bounds.items():
                out[ph+"_"+f+"_lo"] = lo
                out[ph+"_"+f+"_hi"] = hi
        out["node_radius"] = max(data[mat, ph, f][2] for ph in SAMPLES for f in FACES)
        out["gap12"] = min(gap12)
        out["gap23"] = min(gap23)
        out["max_ratio_lo"] = decimal(max(ratios))
        yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="create absent table once")
    args = parser.parse_args()
    verify_constants()
    stress_chord()
    cases()
    table = []
    for order in (3, 5):
        rows = [r for j in range(12) for r in batch(order, j)]
        for key in ("a_ratio", "b_ratio", "max_ratio_lo"):
            worst = min(rows, key=lambda r: Q(r[key]))
            print(order, key, worst[key], "j", worst["j"], worst["material"])
            target = Q("0.520470") if key == "max_ratio_lo" else Q(1, 2)
            require(Q(worst[key]) > target, "ratio")
        print(order, "cases", len(rows),
              "gaps", *(min(r[k] for r in rows) for k in ("gap12", "gap23")),
              "max ticks", *(max(r[k] for r in rows) for k in ("node_radius", "ray_residual")),
              "interp", PENALTY, flush=True)
        require(len(rows) == 36, "denominator")
        require(min(min(r["gap12"], r["gap23"]) for r in rows) > 2, "rank")
        table.extend(rows)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=table[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    stored = HERE / "integer_bounds.csv"
    if not args.create:
        require(buf.getvalue() == stored.read_text(encoding="utf-8"), "file mismatch")
        print("integer_bounds.csv matches")
    else:
        with stored.open("x", encoding="utf-8", newline="") as fp:
            fp.write(buf.getvalue())


if __name__ == "__main__":
    main()
