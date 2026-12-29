"""Exact two-truth worst errors conditioned on a fixed artificial right scanline."""
from fractions import Fraction as Q
from itertools import combinations, product
from audit import demand, record, vec
from bounds import cut, scanline


def sign(v):
    return int(v > 0)-int(v < 0)


def compare(x, y):
    """Compare r - sqrt(s) with t - sqrt(v) exactly, for rational s,v >= 0."""
    r, s = x
    t, v = y
    if r < t:
        return -compare(y, x)
    d = r-t
    # sign of (d+sqrt(v)) - sqrt(s), by squaring nonnegative quantities.
    h = s-v-d*d
    return 1 if h < 0 else sign(4*d*d*v-h*h)


def consider(best, name, candidate, witness):
    if name not in best or compare(candidate, best[name]["value"]) > 0:
        best[name] = {"value": candidate, "witness": witness}


def lines(right, a_lo, a_hi, el, er, k):
    n = len(right)-2
    demand(n > 2*k >= 0 and 0 < a_lo <= a_hi and min(el, er) >= 0)
    b = right[1:-1]
    g = {s: [s*(right[i+1+s]-b[i]) for i in range(n)] for s in (-1, 1)}
    for rows in combinations(range(n), n-2*k):
        for s, t in product((-1, 1), repeat=2):
            # x=d, p=q*d'. Represent inequalities f*x + h*p <= r + w*q.
            planes = [(1, 0, max(s, 0), 0), (-1, 0, -min(s, 0), 0),
                      (0, 1, 0, max(t, 0)), (0, -1, 0, -min(t, 0))]
            for i, j in product(rows, repeat=2):
                if i != j:
                    planes.append((g[s][i]-g[s][j], g[t][j]-g[t][i],
                                   4*el/a_lo+2*er-b[i]+b[j], 2*er+b[i]-b[j]))
            for (f, h, r, w), (F, H, R, W) in combinations(planes, 2):
                z = f*H-F*h
                if not z:
                    continue
                A, B = Q(r*H-R*h, z), Q(w*H-W*h, z)
                C, D = Q(f*R-F*r, z), Q(f*W-F*w, z)
                span = (Q(1), Q(a_hi, a_lo))
                for i, j, r, w in planes:
                    span = cut(span, i*B+j*D-w, r-i*A-j*C)
                    if span is None:
                        break
                if span is not None:
                    yield rows, s, t, span, A, B, C, D


def design(right, a_lo, a_hi, el, er, k):
    best = {}
    segments = interior = 0
    for rows, s, t, span, A, B, C, D in lines(right, a_lo, a_hi, el, er, k):
        segments += 1
        for sign_gap in [-1, 1]:
            e = Q(sign_gap)
            for name, u, v in [("free", e/2, -e/2), ("keep_d", e-s, -e),
                               ("keep_other", e, -e-t)]:
                a, b, c = u*A+v*D, u*B, v*C
                labels = ["free", "safe"] if name == "free" else ["safe"]
                for q in sorted(set(span)):
                    for label in labels:
                        value = (a+b*q+c/q, Q(0))
                        witness = {"rows0": rows, "q": q, "d": A+B*q, "other": D+C/q}
                        consider(best, label, value, witness)
                        consider(best, label+"_vertices", value, witness)
                if b < 0 and c < 0 and span[0]**2 < c/b < span[1]**2:
                    interior += 1
                    for label in labels:
                        witness = {"rows0": rows, "q2": c/b, "d_A_B": [A, B],
                                   "other_D_C": [D, C], "span": span}
                        consider(best, label, (a, 4*b*c), witness)
    demand(segments > 0 and compare(best["safe"]["value"], best["free"]["value"]) >= 0)
    demand(compare(best["free"]["value"], (1, 0)) <= 0)
    demand(compare(best["safe"]["value"], (1, 0)) <= 0)
    for item in best.values():
        w = item["witness"]
        if "q" in w:
            d, other, q = w["d"], w["other"], w["q"]
            w["left"] = common(left_rows=w["rows0"], right=right, d=d, other=other,
                               a_lo=a_lo, a_hi=a_hi, q=q, el=el, er=er, k=k)
    return {"segments": segments, "interior": interior, **best}


def common(left_rows, right, d, other, a_lo, a_hi, q, el, er, k):
    """Construct a single left scanline, then verify against the one-observation solver."""
    def signal(a, x):
        s = 1 if x >= 0 else -1
        return [a*(b+abs(x)*(right[i+1+s]-b)) for i, b in enumerate(right[1:-1])]
    f, g = signal(a_lo, d), signal(a_lo*q, other)
    r, t = el+a_lo*er, el+a_lo*q*er
    diff = [f[i]-g[i] for i in left_rows]
    shift = (min(diff)+max(diff))/2
    remaining = sorted(set(range(len(f)))-set(left_rows))
    left = []
    for i, (p, u) in enumerate(zip(f, g, strict=True)):
        z = u+shift
        if i in left_rows:
            lo, hi = max(p-r, z-t), min(p+r, z+t)
            demand(lo <= hi)
            left.append((lo+hi)/2)
        else:
            left.append(p if i in remaining[:k] else z)
    intervals = scanline(left, right, a_lo, a_hi, el, er, k)
    for x in (d, other):
        demand(any(lo <= x <= hi for lo, hi in intervals), x, intervals)
    return left


if __name__ == "__main__":
    data = {}
    for k in range(2):
        data[f"bounded_k{k}"] = design(vec(2, 6, 3, 8, 4, 7, 1), 1, 3, Q(1, 8), Q(1, 16), k)
    data["ambiguous"] = design(vec(1, 2, 4, 8, 16, 32, 64), 1, 2, Q(0), Q(0), 0)
    # First strict interior optimum in the lexicographic scan (0, *product(range(4),repeat=4)).
    edge = data["interior_example"] = design(vec(0, 0, 1, 1, 0), 1, 3, Q(1, 8), Q(1, 16), 0)
    demand(edge["free"]["value"] == (Q(13, 16), Q(3, 16)))
    demand(edge["safe"]["value"] == (Q(3, 4), Q(0)))
    demand(edge["free_vertices"]["value"] == (Q(3, 8), Q(0)))
    demand(compare(edge["free"]["value"], edge["free_vertices"]["value"]) > 0)
    q = Q(7, 6)
    d, other = (-9+3*q)/8, (q-1)/(2*q)
    demand((other-d)/2 > Q(3, 8))
    edge["rational_interior"] = {
        "q": q, "d": d, "other": other,
        "left": common((0, 1, 2), vec(0, 0, 1, 1, 0), d, other, 1, 3, q, Q(1, 8), Q(1, 16), 0)}
    record("design.json", data)
