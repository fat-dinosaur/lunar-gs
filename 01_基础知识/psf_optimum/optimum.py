"""E018 exact extremizers via validated root enclosures. Standard library only."""
import argparse
import json
from pathlib import Path

from fixed import S, basis, candidate_inverse_check, dot, endpoint, interval, inverse, need

H, Q = S//2, S//4
RADIUS = S//10**18
OUTPUT_ERR = 200*RADIUS
WINDOWS = (1, 2, 4, 8)


def signs(j):
    return -1 if j % 2 else 1


def step(roots, m, at, width):
    """Integral of U against a box kernel, plus derivatives w.r.t. the jump points."""
    vals = [basis(x-at, width) for x in roots]
    right = signs(m+len(roots))
    factors = [2*signs(k-m) for k in range(len(roots))]
    return (right*width+dot(factors, [v[2] for v in vals]),
            [a*v[0] for a, v in zip(factors, vals, strict=True)])


def opposed(x, m, shift):
    rows = []
    f = []
    for j in range(-m, m+1):
        a, da = step(x, m, S*j, S)
        b, db = step(x, m, S*j+shift, S)
        f.append(a+b)
        rows.append([u+v for u, v in zip(da, db, strict=True)])
    return f, rows


def aligned(x, m):
    n = 2*m+2
    roots, w, q = x[:n], x[n:2*n], x[-1]
    nodes = [j*S-Q for j in range(-m, m+2)]
    f, rows = [], []
    for node in nodes:
        a, da = step(roots, m, node, H)
        f.append(a-q)
        rows.append(da+[0]*n+[-S])
    for k, t in enumerate(roots):
        vals = [basis(t-node, H) for node in nodes]
        a, da, _ = basis(t-Q, H)
        b, db, _ = basis(t-Q-S, H)
        coeff = [v[0] for v in vals]
        deriv = da-db-dot(w, [v[1] for v in vals])//S
        f.append(a-b-dot(w, coeff)//S)
        rows.append([deriv*int(j == k) for j in range(n)]+[-v for v in coeff]+[0])
    f.append(sum(w))
    rows.append([0]*n+[S]*n+[0])
    return f, rows


def seed(m, same, shift):
    if not same:
        return [j*S+shift//2 for j in range(-m, m+1)]
    nodes = [j*S-Q for j in range(-m, m+2)]
    matrix = [[basis(t-u, H)[0] for u in nodes] for t in nodes]
    rhs = [basis(t-Q, H)[0]-basis(t-Q-S, H)[0] for t in nodes]
    w = [dot(row, rhs)//S for row in inverse(matrix)]
    return nodes+w+[0]


def discover(m, same, shift=H):
    x = seed(m, same, shift)
    need(0 < shift <= H and (not same or shift == H))
    for _ in range(18):
        f, matrix = aligned(x, m) if same else opposed(x, m, shift)
        if max(map(abs, f)) < S//10**25:
            return x
        x = [v-dot(row, f)//S for v, row in zip(x, inverse(matrix), strict=True)]
    raise ArithmeticError("Newton candidate not found")


def certify(m, same, x, shift=H):
    """Verify a contraction in a 1e-18 box. Does not need a Newton iteration log."""
    n = 2*m+1+int(same)
    need(m in WINDOWS and len(x) == (2*n+1 if same else n))
    need(all(type(v) is int and abs(v) <= 12*S for v in x))
    roots = x[:n]
    need(all(b-a > H for a, b in zip(roots, roots[1:])))
    if same:
        need(sum(map(abs, x[n:2*n])) < 8*S)
    need(0 < shift <= H and (not same or shift == H))
    f, jac = aligned(x, m) if same else opposed(x, m, shift)
    aux = inverse(jac)
    need(max(sum(map(abs, row)) for row in aux) < 1000*S)
    need(candidate_inverse_check(jac, aux)*100 < S*S)
    need(max(map(abs, f)) <= S//10**23)
    # F and J errors at center each < 1e-24; Jacobian variation < 1e5 RADIUS/S.
    # Thus ||I-BJ|| < 1/10 throughout and ||BF(center)|| < RADIUS/(10*S).
    values = [step(roots, m, j*S, S)[0] for j in range(-m, m+1)]
    need(all(abs(a+b-shift) < S//10 for a, b in zip(roots, reversed(roots))))
    if same:
        values = [-v for v in values]  # orient the central edge like the opposed one
    else:
        need(all(signs(i-m)*v > OUTPUT_ERR for i, v in enumerate(values)))
    need(all(signs(i-m)*(a-b) > 2*OUTPUT_ERR
             for i, (a, b) in enumerate(zip(values, values[1:]))))
    return values


def edges(values):
    return [abs(a-b)//2 for a, b in zip(values, values[1:])]


def evaluate(m, solutions):
    anti = certify(m, False, solutions["opposed"])
    same = certify(m, True, solutions["aligned"])
    ea, es = edges(anti), edges(same)
    for e in (ea, es):
        # Central edges match by reflection (see proof), all others are larger.
        need(abs(e[m-1]-e[m]) < 2*OUTPUT_ERR)
        need(all(v > e[m]+2*OUTPUT_ERR for j, v in enumerate(e) if j not in (m-1, m)))
    need(ea[m] > es[m]+2*OUTPUT_ERR)
    need(all(abs(v) > anti[m]+2*OUTPUT_ERR for j, v in enumerate(anti) if j != m))
    # 72% aligned + 28% opposed keeps both gradients in the same direction.
    lower_mix = min(min((18*b-7*a)//25 for a, b in zip(ea, es, strict=True)),
                    7*anti[m]//25)
    need(lower_mix > S//100+OUTPUT_ERR)
    return {
        "M": interval(ea[m], OUTPUT_ERR),
        "M_frame": interval(anti[m], OUTPUT_ERR),
        "M_aligned": interval(es[m], OUTPUT_ERR),
        "aligned_with_frame_difference_lower": endpoint(lower_mix-OUTPUT_ERR),
        "opposed_2y_minus_1": [interval(v, OUTPUT_ERR) for v in anti],
        "aligned_2y_minus_1": [interval(v, OUTPUT_ERR) for v in same],
    }


def search():
    solutions = {
        str(m): {k: discover(m, same) for k, same in (("opposed", False), ("aligned", True))}
        for m in WINDOWS
    }
    for m in (4, 8):
        for den in (4, 8):
            solutions[str(m)][f"opposed_1_{den}"] = discover(m, False, S//den)
    return solutions


def verify(solutions):
    need(set(solutions) == {str(m) for m in WINDOWS})
    summary = {str(m): evaluate(m, solutions[str(m)]) for m in WINDOWS}
    for m in (4, 8):
        for den in (4, 8):
            key = f"opposed_1_{den}"
            v = certify(m, False, solutions[str(m)][key], S//den)
            need(all(abs(a) > v[m]+2*OUTPUT_ERR for j, a in enumerate(v) if j != m))
            summary[str(m)][f"M_frame_1_{den}"] = interval(v[m], OUTPUT_ERR)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", action="store_true", help="find candidates from scratch")
    args = parser.parse_args()
    folder = Path(__file__).parent
    if args.search:
        solutions = search()
        verify(solutions)
        print(json.dumps(solutions, indent=2))
    else:
        solutions = json.loads((folder/"roots.json").read_text(encoding="utf-8"))
        print(json.dumps(verify(solutions), indent=2))
