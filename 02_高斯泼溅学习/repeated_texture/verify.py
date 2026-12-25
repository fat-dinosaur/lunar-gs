"""Secondary checks: independent LP, exact rational separation, finite sampled profiles."""

from camera import HERE, np
from phase import Q, BOUND, Domain, wrap, motion, keep_cells
from itertools import product
from fractions import Fraction
from scipy.optimize import linprog, OptimizeWarning
import json, warnings


def solve_lp(M, lo, hi):
    # Minimax residual with a fixed nonzero cycle index. No strip vertex code.
    width = np.abs(M) @ (2 * BOUND)
    out = (np.inf, None)
    R = [range(-int(t + 0.5), int(t + 0.5) + 1) for t in width]
    for k in product(*R):
        if not any(k):
            continue
        A = np.c_[np.vstack([M, -M]), -np.ones(2 * len(M))]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected: .*threads.*",
                category=OptimizeWarning,
            )
            res = linprog(
                [0, 0, 1],
                A,
                np.r_[k, -np.array(k)],
                bounds=[*zip(lo, hi), (0, None)],
                method="highs-ds",
                options=dict(threads=1, parallel=False),
            )
        assert res.success
        if res.fun < out[0]:
            out = (res.fun, k)
    return out


def direct(q, d, case):
    M = q @ d
    relative = np.array(case["exact"]["two"]["lower"])
    # Reproduce identical appearances from two genuinely different poses.
    samples = np.array(list(product(range(-16, 17), repeat=2)))
    stack = []
    for p in relative:
        a = (samples - d @ p) @ q.T
        stack.append(
            0.5
            + 0.13 * np.cos(2 * np.pi * (a[:, 0] - 0.17))
            + 0.1 * np.cos(2 * np.pi * (a[:, 1] + 0.21))
        )
    assert np.ptp(stack, axis=0).max() < 1e-13 and np.ptp(relative[:, 0]) > 100.0 - 1e-10


def check_ratio(case):
    old = case["first_phase_per_m"]
    t = np.linspace(0.5, old * 160, 100001)
    for v in case["cases"]:
        best = np.minimum.reduce(np.maximum(abs(wrap(t)), abs(wrap(v["ratio"] * t))))
        assert abs(best - v["nonzero_base_branch_gap"]) < 2e-4


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    for tag in ("ctrl", "probe"):
        case = data[tag]
        g = np.array(case["g"])
        d = motion(g)
        check_ratio(case["extra_view"])
        direct(Q[:2], d, case)
        mat = Q @ d
        value, k = solve_lp(mat, -2 * BOUND, 2 * BOUND)
        r = float(Fraction(1, 11) / (1 + Fraction(8, 11) + Fraction(7, 13)))
        assert abs(value - r) < 1.0e-9
        x = np.linalg.solve(d, np.array([8 * (4 + r), 7 * r]))
        assert np.all(abs(x) <= 2 * BOUND) and abs(wrap(mat @ x)).max() <= r + 1e-13
        # Compare vertices of active bands with the analytic maximum before threshold.
        assert Domain(mat, 2 * BOUND).separation()[0] <= r <= Domain(mat, 2 * BOUND).separation()[1]
        assert abs(g[0]) * 2 * BOUND[0] < 88
        # All horizontal multiscale trials paired with a separate line band.
        for rec in case["frequency_choice"][:4]:
            inv = int(round(1 / rec["q3"][0]))
            assert (np.lcm(inv, 8) > abs(g[0]) * 160) == (rec["global_gap"][0] > 0)
        print(tag, "nonzero LP", value, k, "witness", x)
    # New edge tests: intersecting strips collapsing to a point, empty branch,
    # one saturated band, both saturated, and corner equality at the height bound.
    d = Domain(np.diag([0.001, 0.1]))
    p = d.solve([0.08, 0.2], 0.0)
    np.testing.assert_allclose(p[1], [[80, 2]])
    assert not len(d.solve([0.25, 0.2], 0.0)[0])
    assert len(d.solve([0.25, 0.2], [0.5, 0.0])[0]) == 1
    np.testing.assert_allclose(d.solve([0.25, 0.2], 0.5)[2], [BOUND])
    # Simultaneous covering statement checked as deterministic per-cell bound.
    M = Q @ motion(data["probe"]["g"])
    for rec in [data["extra"]["safe"], data["extra"]["ordinary_gate"]]:
        gate = np.array(rec["gate"])
        for corner in product([-1.0, 1.0], repeat=2):
            offset = np.array(rec["steps"]) * corner / 2
            assert (abs(M @ offset) <= gate - 0.005 + 1.0e-12).all()
    # Unequal half-widths, corners, wrapped phases and different edge cell sizes.
    rng = np.random.default_rng(86253)
    for corner in product([-1.0, 1.0], repeat=2):
        radii = rng.uniform(0, [10.0, 1.0], size=(500, 2))
        true = rng.uniform(-BOUND, BOUND)
        centres = true - radii * corner
        err = np.array([0.002, 0.041, 0.008])
        for sign in product([-1.0, 1.0], repeat=len(Q)):
            z = wrap(M @ true + err * sign)
            assert keep_cells(M, z, err, centres, radii)[0].all()
    print("RT01 verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
