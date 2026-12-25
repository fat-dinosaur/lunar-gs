"""Independent exact constructions for the one-hole result on a 6 x 6 stencil."""
import json
import sys
from functools import cache
from itertools import combinations, product

from verify import F, ONE, ZERO, HERE, TARGET, actual, check, grid, linear, solve

NODES = grid(2)
PHASES = (ZERO, F(1, 3), F(1, 2), F(2, 3), ONE)
MU_FLOOR = F(1, 20000)
NU_FLOOR = F(1, 360)


def moment(w, u, power):
    return sum(v*(j-u)**power for j, v in w.items())


def blend(alpha, left, right):
    return {j: alpha*left.get(j, ZERO)+(1-alpha)*right.get(j, ZERO) for j in NODES}


def sparse(keep, u):
    # Enumerate all bracketing two-node distributions and intersections with zero skew.
    # Does not select nodes using the cases in the proof.
    if u in keep:
        return {int(u): ONE}
    pairs = []
    for x, y in combinations(keep, 2):
        if x < u < y:
            w = {x: (y-u)/(y-x), y: (u-x)/(y-x)}
            pairs.append((moment(w, u, 3), w))
    candidates = [w for t, w in pairs if not t]
    for (t, left), (s, right) in combinations(pairs, 2):
        if t*s < 0:
            candidates.append(blend(s/(s-t), left, right))
    return min(candidates, key=lambda w: moment(w, u, 2))


@cache
def axis(u, hole):
    keep = tuple(j for j in NODES if j != hole)
    base = sparse(keep, u)
    check(moment(base, u, 2) <= F(4, 3) and moment(base, u, 3) == 0, "small variance")
    aux = dict.fromkeys(keep, F(1, 20))
    x, y = keep[0], keep[-1]
    remaining = 1-sum(aux.values())
    extra = (remaining*(u-x)-moment(aux, u, 1))/(y-x)
    aux[x] += remaining-extra
    aux[y] += extra
    check(min(aux.values()) >= F(1, 20) and moment(aux, u, 1) == 0, "auxiliary")
    mu = blend(F(1, 1000), aux, base)
    check(mu[hole] == 0 and min(mu[j] for j in keep) >= MU_FLOOR, "mu")
    target = [ONE, ZERO, 2-moment(mu, u, 2), -moment(mu, u, 3)]
    rhs = [v-NU_FLOOR*sum((j-u)**k for j in NODES) for k, v in enumerate(target)]
    for indices in combinations(NODES, 4):
        w, _ = solve([[(j-u)**k for j in indices] for k in range(4)], rhs)
        if min(w) >= 0:
            nu = dict.fromkeys(NODES, NU_FLOOR)
            for j, delta in zip(indices, w, strict=True):
                nu[j] += delta
            check([moment(nu, u, k) for k in range(4)] == target, "compensation")
            return mu, nu
    raise ArithmeticError("failed to find compensation")


def run():
    samples = list(product(NODES, repeat=2))
    minimum = ONE
    count = 0
    seen_ranks = set()
    for u, v in product(PHASES, repeat=2):
        cols, _ = actual(samples, (u, v), ONE, lambda x, y: (2*x+y-3, x-y+1))
        for i in NODES:
            # One witness of row rank ten valid simultaneously for all six holes in that column.
            xs = [x for x in NODES if x != i]
            anchor = [(xs[r], NODES[s]) for r in range(4) for s in range(4-r)]
            _, det = solve(list(zip(*(cols[j] for j in anchor))), TARGET)
            check(det > 0, "rank")
            seen_ranks.add((u, v, i))
            mx, nx = axis(u, i)
            for j in NODES:
                my, ny = axis(v, j)
                w = {(x, y): (mx[x]*ny[y]+nx[x]*my[y])/2 for x, y in samples}
                check(w[i, j] == 0 and linear(cols, w) == TARGET, "hole residual")
                del w[i, j]
                minimum = min(minimum, min(w.values()))
                count += 1
    bound = MU_FLOOR*NU_FLOOR/2
    check(count == 900 and minimum >= bound, "strict floor")
    return dict(derivation="d7e6b8909b5044ffe01923f8e6a9a39684ed06b2", m=2, a=1,
                phases_per_axis=list(map(str, PHASES)), holes_per_phase_pair=36,
                exact_solutions=count, rank_witnesses=len(seen_ranks),
                guaranteed_floor=str(bound), sampled_minimum=str(minimum), max_abs_residual="0")


if __name__ == "__main__":
    raw = (json.dumps(run(), indent=2, sort_keys=True)+"\n").encode()
    dest = HERE / "holes.json"
    if sys.argv[1:] == ["--create"]:
        with dest.open("xb") as stream:
            stream.write(raw)
    else:
        check(not sys.argv[1:], "expected --create or no arguments")
    check(dest.read_bytes() == raw, "hole evidence mismatch")
    print(raw.decode("ascii"))
