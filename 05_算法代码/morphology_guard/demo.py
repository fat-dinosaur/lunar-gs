"""Deterministic hand-designed development surfaces. No data or model I/O."""

from fractions import Fraction as F
from time import perf_counter

from . import contrast, feasible_step, grid_edges, protect, rings, verify


def case33():
    """Synthetic 1 m grid. Coordinates and masks are fixed before any solves."""
    z, lower, upper, proposal, truth = [], [], [], [], []
    for i in range(33 * 33):
        r, c = i // 33 - 16, i % 33 - 16
        d2 = r * r + c * c
        base = F(2 * r - c, 128) - F(max(0, 10 - max(abs(r), abs(c))), 16)
        bias = (6 if d2 <= 4 else 4 if d2 <= 9 or 121 <= d2 <= 169
                else 2 if d2 <= 225 else 0)
        t = base - F(bias, 16)
        # Intentionally wrong in the pit and overconfident on the rim.
        vote = 1 if d2 <= 9 else -5 if 121 <= d2 <= 169 else (2 * r - c) % 6 - 4
        z.append(base)
        truth.append(t)
        lower.append(t - F(1, 16))
        upper.append(t + F(1, 16))
        proposal.append(base + F(vote, 16))
    return z, lower, upper, proposal, truth


def dot(d, x):
    return sum(w * x[i] for i, w in d.items())


def describe(z, x, truth, rows):
    err = [abs(a - b) for a, b in zip(x, truth)]
    before = [abs(a - b) for a, b in zip(z, truth)]
    loss = [abs(dot(d, x) - dot(d, truth)) for d in rows]
    return (sum(a != b for a, b in zip(z, x)),
            sum(a > b for a, b in zip(err, before)), sum(err) / len(z), *loss)


def show(z, lower, upper, proposal, truth, rows, cases):
    # Timing includes one protection solve and its internal certificate check.
    print("case,mode,moved,harmed,MAE_m,shape_errors_m...,variables,pivots,seconds")
    for name, forms in cases:
        for mode in (("direct",) if forms is None else ("proposal", "mae", "mobility")):
            if forms is None:
                x = z if name == "initial" else proposal
                nv, np, elapsed = "-", "-", "-"
            else:
                kwargs = {"mode": mode}
                if mode == "proposal":
                    kwargs["proposal"] = proposal
                t0 = perf_counter()
                result = protect(z, lower, upper, forms, **kwargs)
                elapsed = f"{perf_counter() - t0:.4f}"
                verify(result, z, lower, upper, forms, **kwargs)
                x, nv, np = result.x, result.variables, result.pivots
                for d in forms:
                    if abs(dot(d, x) - dot(d, truth)) > abs(dot(d, z) - dot(d, truth)):
                        raise ArithmeticError("protected shape damaged")
            moved, harmed, *errors = describe(z, x, truth, rows)
            if forms is not None and harmed:
                raise ArithmeticError("protected cell damaged")
            print(name, mode, moved, harmed, *(f"{float(v):.8f}" for v in errors),
                  nv, np, elapsed, sep=",")


def edge_stress():
    """A second, deliberately uncompressible all-edge development check."""
    n = 33
    z = [0] * (n * n)
    truth = [1 + i % 2 for i in range(n * n)]
    edges = grid_edges(n, n)
    start = perf_counter()
    result = protect(z, truth, truth, edges, pivot_limit=0)
    elapsed = perf_counter() - start
    if result.x != tuple(truth):
        raise ArithmeticError("point-identified truth was not recovered")
    print(f"edge stress, exact mae, {result.pivots} pivots, {elapsed:.4f} s")
    proposal = [0 if i % 2 == 0 else 3 for i in range(n * n)]
    start = perf_counter()
    x = feasible_step(z, truth, truth, edges, mode="proposal", proposal=proposal)
    elapsed = perf_counter() - start
    print(f"edge stress, feasible only, {sum(v != 0 for v in x)} moved, {elapsed:.4f} s")


def main():
    d = contrast([0, 2], [1])
    show((2, 0, 2), (1, -2, 1), (1, -1, 1), (1, 1, 1), (1, -1, 1), [d],
         [("initial", None), ("raw", None), ("cell", []), ("joint", [d])])
    rows = [rings(33, 33, (16, 16), abc)
            for abc in [(3, 11, 13), (2, 6, 8), (5, 9, 12), (4, 14, 16)]]
    show(*case33(), rows, [
        ("initial", None), ("raw", None), ("cell", []), ("one", rows[:1]),
        ("four", rows), ("four+edges", rows + grid_edges(33, 33)),
    ])


if __name__ == "__main__":
    main()
    edge_stress()
