"""Enclose the R098 *decisions*, without reproducing its rounded products."""
from functools import cache
from hashlib import sha256
from math import isqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import S, Box, box, check, log, moments, point, record, up  # noqa: E402

T = 10**16
V = 10**24
CUT = 88817795
UNIT = 10**8


def atan_inv(q):
    # Alternating remainder for atan(1/q). Include both adjacent partial sums.
    a = box(0)
    for j in range(71):
        b = a + box((-1)**j, (2*j+1)*q**(2*j+1))
        if j == 70:
            return Box(min(a.lo, b.lo), max(a.hi, b.hi))
        a = b


PI = 16*atan_inv(5) - 4*atan_inv(239)


def cosine(theta):
    check(0 <= theta.lo <= theta.hi < 4*S, "Taylor domain")
    term = total = box(1)
    for j in range(1, 55):
        term = -term*theta*theta/((2*j)*(2*j-1))
        total += term
    # Taylor polynomial through degree 109, next bound |theta|^110/110!
    err = (term*theta*theta/(110*109)).hi
    return total + Box(-err, err)


def independent_nodes():
    data = []
    for j in range(64):
        x = cosine(PI*(2*j+1)/128)
        s = (1-x)/2
        raw = s.lo*V//S
        check(raw > 0 and s.hi*V < (raw+1)*S, "s precision")
        # Bound amplification of the author's possible rounding errors, using
        # exact-angle doubles only. Initial cos(pi/2) has no error.
        doubles = [x]
        for _ in range(6):
            doubles.append(2*doubles[-1]*doubles[-1]-1)
        check(doubles[-1].lo <= 0 <= doubles[-1].hi, "angle check")
        err = 0
        for x2 in reversed(doubles[:-1]):
            min_abs = max(x2.lo, -x2.hi)
            check(min_abs > 0, "G has no zero branches")
            err = 1 + up(err*S, 2*min_abs)
        data.append((raw, up(err+1, 2)))
    check(all(x < y for (x, _), (y, _) in zip(data, data[1:])), "node order")
    return data


@cache
def endpoint(h):
    # Each row is at a lower surrogate s0, with *unrounded* h.
    p2 = h*h*V*V//(T*T-h*h)
    p = isqrt(p2)
    return p, tuple(isqrt(p2+s*V) for s, _ in NODES)


def estimate(left, right, lam):
    """Return enclosure of R098's product scaled to denominator V**128."""
    pl, xl = endpoint(left)
    pr, xr = endpoint(right)
    low = high = 1
    for (s, es), rl, rr in zip(NODES, xl, xr):
        m = max(abs(pl-lam*rl//T), abs(pr-lam*rr//T))
        low *= s*V+max(0, m-3)**2
        high *= s*V+(m+3)**2+2*V+(2*es+9)*(V*V//T)
    return low, high


def tree():
    rhs = (V*UNIT)**128
    scale = (2*CUT)**128
    check(9*UNIT**2 > 11*CUT**2 and 4*UNIT**2 > 5*CUT**2, "tail check")
    # Breadth-first enumeration. Any inconclusive split interrupts the audit.
    queue = [(T//10, 3*T//5)]
    leaves, hist = [], []
    margins = {}
    depth = 0
    while queue:
        check(depth <= 45, "depth limit")
        after = []
        for l, u in queue:
            mid = (l+u)//2
            lam = min(T, 85112*(T//10**6) + (41*mid)//20)
            check(0 <= lam <= T, "trial lambda")
            a, b = estimate(l, u, lam)
            if b*scale < rhs:
                kind, margin = "accept", rhs-b*scale
                leaves.append((l, u, lam, depth))
            elif a*scale >= rhs:
                kind, margin = "split", a*scale-rhs
                check(l < mid < u, "indivisible cell")
                after.extend(((l, mid), (mid, u)))
            else:
                raise ValueError(("rounding undecided", l, u, depth))
            row = (margin*10**18//rhs, l, u, depth)
            margins[kind] = min(margins.get(kind, row), row)
        hist.append([depth, len(queue), len(queue)-len(after)//2])
        depth += 1
        queue = after
    prev, digest = T//10, sha256()
    for l, u, trial, level in sorted(leaves):
        check(l == prev < u, "leaf cover")
        digest.update(f"{l},{u},{trial},{level}\n".encode("ascii"))
        prev = u
    total = sum(row[1] for row in hist)
    check(prev == 3*T//5 and total == 2*len(leaves)-1, "partition")
    check(len(leaves) == 10772 and depth-1 == 24, "published counts")
    return {"leaves": len(leaves), "visits": total, "depth": depth-1,
            "depth_visited_accepted": hist, "leaf_sha256": digest.hexdigest(),
            "min_relative_margin_1e18_left_right_depth": margins,
            "worst_s_error_units": max(e for _, e in NODES)}


def three_points():
    h = box(318963, 10**6)
    ms = moments(h)
    rows = []
    scale = 10**13
    for lam, low, high in [(738976, 8881779602538, 8881779602541),
                           (738986, 8881779602913, 8881779602916),
                           (738996, 8881779602628, 8881779602631)]:
        x = box(lam, 10**6)
        f, _ = point(h, (1-x*x)/(1+x*x), ms)
        check(2*log(box(low, scale)).hi < f.lo and f.hi < 2*log(box(high, scale)).lo,
              "published point interval violated")
        rows.append({"lambda_micro": lam, "lower": low, "upper": high,
                     "twice_log_Q": f.digits(30)})
    e = min(rows[0]["lower"], rows[2]["lower"])
    c = rows[1]["upper"]
    check(rows[1]["lower"] > max(rows[0]["upper"], rows[2]["upper"]), "peak")
    check(2*e > c and c*e*UNIT < 88817797*(2*e-c)*scale, "secant direction")
    return {"points_1e13": rows, "secant_ceiling_1e15": up(c*e*100, 2*e-c)}


if __name__ == "__main__":
    NODES = independent_nodes()
    result = {**three_points(), **tree()}
    record("replay.json", result)
    print(result["leaves"], "accepted,", result["visits"], "decisions enclosed")
