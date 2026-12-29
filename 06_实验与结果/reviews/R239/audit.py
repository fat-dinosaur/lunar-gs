"""R239: exact, deterministic audit.  All matrices of observations are lists of columns."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import sys


def vec(*a):
    return tuple(map(Q, a))


def dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), Q(0))


def scale(k, a):
    return tuple(k*x for x in a)


def add(a, b):
    return tuple(x+y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return add(a, scale(-1, b))


def unit(n, i):
    return vec(*(int(j == i) for j in range(n)))


def combine(weights, cols, n):
    a = (Q(0),)*n
    for w, v in zip(weights, cols, strict=True):
        a = add(a, scale(w, v))
    return a


def read(w, cols):
    return tuple(dot(w, v) for v in cols)


def orthogonal(cols):
    out = []
    for v in cols:
        v = sub(v, project(v, out))
        if any(v):
            out.append(v)
    return out


def project(v, basis):
    return combine([dot(v, b)/dot(b, b) for b in basis], basis, len(v))


def rank(cols):
    return len(orthogonal(cols))


def demand(condition, *case):
    if not condition:
        raise ArithmeticError(case)


def joint(j, s, targets):
    """Primal: row-reduce [A' A | A'] once, applying every basis input simultaneously.

    Cancel pivot coefficients of the readout using the same reduced equations.
    Any remaining coefficient on a free variable makes that target non-unique.
    """
    a = [*j, *s]
    m, n = len(a), len(a[0])
    rows = [read(col, a)+col for col in a]
    pivots = []
    for i in range(m):
        k = len(pivots)
        p = next((t for t in range(k, m) if rows[t][i]), None)
        if p is None:
            continue
        rows[k], rows[p] = rows[p], rows[k]
        rows[k] = scale(1/rows[k][i], rows[k])
        for t in range(m):
            if k != t and rows[t][i]:
                rows[t] = sub(rows[t], scale(rows[t][i], rows[k]))
        pivots.append(i)
    out = []
    for c in targets:
        v = c+(Q(0),)*(len(s)+n)
        for k, i in enumerate(pivots):
            v = sub(v, scale(v[i], rows[k]))
        out.append(None if any(v[:m]) else scale(-1, v[m:]))
    return out


def dual(j, s, c):
    """Independent geometric construction by successive orthogonal corrections."""
    w = (Q(0),)*len(j[0])
    basis = []
    for col, value in zip([*j, *s], c+(Q(0),)*len(s), strict=True):
        q = sub(col, project(col, basis))
        diff = value-dot(w, col)
        if any(q):
            basis.append(q)
            w = add(w, scale(diff/dot(q, q), q))
        elif diff:
            return None
    return w


def lift(j, u, wanted):
    """Build paired bases v in M_H U and g in U with M_H g = v."""
    basis, original = [], []
    h = orthogonal(j)
    for g in u:
        q = sub(g, project(g, h))
        for v, t in zip(basis, original, strict=True):
            factor = dot(v, q)/dot(v, v)
            q, g = sub(q, scale(factor, v)), sub(g, scale(factor, t))
        if any(q):
            basis.append(q)
            original.append(g)
    result = []
    for v in orthogonal(wanted):
        demand(v == project(v, basis), j, u, v)
        result.append(combine([dot(v, t)/dot(t, t) for t in basis], original, len(v)))
    return result


def exercise(j, u, targets, spaces, count):
    """Compare all estimable targets together and separately, retaining failures."""
    w0 = joint(j, [], targets)
    w1 = joint(j, u, targets)
    h = orthogonal(j)
    selected = [i for i, w in enumerate(w1) if w is not None]
    count["designs"] += 1
    count[f"rank_J_{len(h)}"] += 1
    count["individual_targets"] += len(targets)
    count["unique_locked"] += sum(w is not None for w in w0)
    count["unique_full"] += len(selected)
    count["first_two_unique_full"] += int(0 in selected and 1 in selected)
    for s in spaces:
        ws = joint(j, s, targets)
        d = orthogonal([sub(g, project(g, h)) for g in s])
        for i, target in enumerate(targets):
            count["joint_vs_dual"] += 1
            demand(ws[i] == dual(j, s, target), "dual", j, s, target)
            if i not in selected:
                continue
            ell = sub(w1[i], w0[i])
            inc = project(ell, d)
            demand(ws[i] == add(w0[i], inc), "weight", j, s, target)
            demand(dot(inc, sub(ell, inc)) == 0, "orthogonality", j, s, target)
            demand((w0[i] == ws[i]) == (not any(read(w0[i], s))), "lock", j, s, target)
            count["projection_identities"] += 1
        for i, k in product(selected, repeat=2):
            demand(dot(sub(ws[i], w0[i]), sub(w1[k], ws[k])) == 0, "cross", j, s)
            count["ordered_cross_checks"] += 1
    groups = [[i] for i in selected]
    if len(selected) > 1:
        groups.append(selected)
    for group in groups:
        cc = [targets[i] for i in group]
        full = [w1[i] for i in group]
        differences = [sub(w1[i], w0[i]) for i in group]
        r = rank(differences)
        s = lift(j, u, differences)
        demand(rank([read(w0[i], u) for i in group]) == r == rank(s), "r", j, group)
        demand(joint(j, s, cc) == full, "lift", j, group)
        for s0 in spaces:
            if rank(s0) < r:
                demand(joint(j, s0, cc) != full, "lower bound", j, group, s0)
        count[f"minimal_lift_rank_{r}"] += 1


def exhaustive():
    counts = Counter()
    a, b = vec(1, 1, 0), vec(0, 1, 1)
    spaces = [[], [a], [b], [add(a, b)], [sub(a, b)], [a, b]]
    cc = [vec(1, 0), vec(0, 1), vec(1, 1), vec(1, -1)]
    for p in product((-1, 0, 1), repeat=6):
        exercise([vec(*p[:3]), vec(*p[3:])], [a, b], cc, spaces, counts)
    demand(counts["designs"] == 729 and counts["joint_vs_dual"] == 729*6*4)
    return dict(counts)


def examples():
    a, b, x, y, z = [unit(5, i) for i in range(5)]
    j, cc = [a, b], [vec(1, 0), vec(0, 1)]
    u = [sub(x, a), sub(y, b), z]
    rays = [combine(vec(*p), u, 5) for p in product(range(-2, 3), repeat=3)
            if any(p) and next(t for t in p if t) > 0]
    spaces = [[]]+[[r] for r in rays]+[[r, z] for r in rays]+[u]
    counts = Counter()
    exercise(j, u, cc, spaces, counts)
    demand(joint(j, u, cc) == [add(a, x), add(b, y)])
    v = scale(Q(1, 2), add(x, y))
    demand(joint(j, [u[0]], cc)[0] == add(a, x))
    demand(joint(j, [add(u[0], u[1])], cc)[1] == add(b, v))
    demand(dot(x, sub(y, v)) == Q(-1, 2))
    # g = z, E = span(x, y, z). All attained displacements lie on the sphere.
    for s in spaces:
        ws = joint(j, s, cc)
        image = sub(z, project(z, orthogonal([*j, *s])))
        gain = 1-dot(image, image)
        shifts = read(z, ws)
        demand(dot(shifts, shifts) == gain*(1-gain), "sphere", s)
    # When full release is not estimable, the same image fit can have unbounded variance.
    singular = [a, sub(x, b)]
    demand(joint(j, singular, cc) == [None, add(b, x)])
    for t in (-100, -1, 0, 1, 100):
        s = [sub(sub(x, b), scale(t, a))]
        demand(joint(j, s, cc) == [add(a, scale(t, x)), add(b, x)])
        demand(project(x, orthogonal([*j, *s])) == x)
    return dict(counts, gain_sphere=len(spaces), singular_lifts=5)


def noise():
    # Four independent signs. The fifth observation may be given another independent sign.
    signs = list(product((-1, 1), repeat=4))
    cov = {}
    for mode in ("lock", "full", "gls_lock"):
        pairs = []
        for p, q, r, s in signs:
            first = 2*p-2*r
            pairs.append({"lock": (first, q), "full": (first+r, q+s),
                          "gls_lock": (first+2*r, q)}[mode])
        demand(sum(p for p, q in pairs) == sum(q for p, q in pairs) == 0)
        cov[mode] = [Q(sum(a[i]*a[k] for a in pairs), len(signs))
                     for i, k in [(0, 0), (1, 1), (0, 1)]]
    demand(cov == {"lock": [8, 1, 0], "full": [5, 2, 0], "gls_lock": [4, 1, 0]})
    adaptive = [0 if p == -r else p for p, q, r, s in signs]
    demand(sum(adaptive) == 0 and sum(a*a for a in adaptive) == 8)
    # Residual b3 = -(p+r) is chosen after seeing the noise.
    demand(all(p+r-(p+r) == 0 for p, q, r, s in signs))
    return {"colored_var1_var2_cov12": cov, "selected_white_var1": Q(1, 2),
            "white_full_var1_if_b_tracks_noise": 0}


def fixed_bias():
    """Five-row geometry, scalar first coordinate, white sign noise."""
    a, b, x, y, z = [unit(5, i) for i in range(5)]
    j, u, c = [a, b], [sub(x, a), sub(y, b), z], [vec(1, 0)]
    w0, w1 = joint(j, [], c)[0], joint(j, u, c)[0]
    truth = vec(2, -1)
    result = {}
    for brightness in [scale(t, u[0]) for t in (0, 1, 2)]+[scale(2, x)]:
        readings = []
        for signs in product((-1, 1), repeat=5):
            observed = add(add(combine(truth, j, 5), brightness), vec(*signs))
            readings.append((dot(w0, observed), dot(w1, observed)))
        risks = []
        for alpha in vec(0, Q(1, 2), 1):
            errors = [(1-alpha)*h+alpha*t-truth[0] for h, t in readings]
            mse = sum(e*e for e in errors)/len(errors)
            bias = dot(w0, brightness)+alpha*dot(sub(w1, w0), brightness)
            demand(mse == bias**2+1+alpha**2)
            risks.append(mse)
        demand(risks[2]-risks[0] == dot(w1, brightness)**2-dot(w0, brightness)**2+1)
        result[f"b1={brightness[0]},b3={brightness[2]}"] = risks
    return result


def record(name, data):
    file = Path(__file__).with_name(name)
    data = json.dumps(data, indent=2, sort_keys=True, default=str, allow_nan=False)+"\n"
    if sys.argv[1:] == ["--write"]:
        file.write_text(data, encoding="utf-8", newline="\n")
    else:
        demand(not sys.argv[1:], "usage: omit arguments or pass --write")
        demand(file.read_text(encoding="utf-8") == data, "mismatch", name)
    print(data, end="")


if __name__ == "__main__":
    record("audit.json", {"exhaustive": exhaustive(), "examples": examples(), "noise": noise(),
                          "fixed_mse_lock_half_full": fixed_bias()})
