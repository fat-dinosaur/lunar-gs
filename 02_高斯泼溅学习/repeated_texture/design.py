"""Exploratory extra-view margin, including uncertainty in the auxiliary row."""

from camera import HERE, np, dump
from phase import wrap
import sys, json


def margin(L, r, d):
    """Min max(||x||_Z,(||r x||_Z-d)+) for .5 <= x <= L, r>=0."""
    assert L >= 0.5 and r >= 0 and d >= 0
    best = None
    for n in range(1, int(np.floor(L + 0.5)) + 1):
        lo, hi = n - 0.5, min(n + 0.5, L)
        for j in range(max(0, int(np.ceil(r * lo - 0.5))), int(np.floor(r * hi + 0.5)) + 1):
            # Move from n toward the nearest zero of the second tube.
            e = j - r * n
            x = np.clip(n + np.sign(e) * max(0.0, abs(e) - d) / (1 + r), lo, hi)
            gap = max(abs(x - n), abs(r * x - j) - d)
            row = (gap, n, j, x)
            best = row if best is None or row < best else best
    return best


def check():
    # Compare piecewise expression to sampled continuous objective and to
    # the upper bound at many r, including cases where L clips the last branch.
    t = np.random.default_rng(74209)
    for L, r, d in t.uniform([0.51, 0.0, 0.0], [10.0, 4.0, 0.49], size=(72, 3)):
        m = margin(L, r, d)[0]
        x = np.linspace(0.5, L, 80001)
        upper = np.maximum(abs(wrap(x)), abs(wrap(r * x)) - d).min()
        assert -1e-12 <= upper - m <= max(1.0, r) * (x[1] - x[0]) / 2 + 1e-12
    for K in range(1, 10):
        for d in [0.0, 0.03, 0.08, 0.17, 0.5]:
            opt = max(0.0, (1 - (K + 1) * d) / (K + 2))
            for L in [K + opt, K + 0.5, K + 1 - max(opt, 1.0e-6)]:
                assert abs(opt - margin(L, 1 / (K + 1), d)[0]) < 1.0e-12
                for r in [0.0, 0.1, 0.4, 1.0, 2.0, np.pi, *t.uniform(0.0, 3.0, 6)]:
                    assert margin(L, r, d)[0] <= opt + 1.0e-12


def run():
    old = json.loads((HERE / "results.json").read_text(encoding="utf8"))["probe"]["extra_view"]
    K, L = old["K"], old["span"]
    assert K == 5 and K + 1 / (K + 2) <= L <= K + 1 - 1 / (K + 2)
    for base in old["cases"]:
        assert abs(margin(L, base["ratio"], 0.0)[0] - base["nonzero_base_branch_gap"]) < 1e-12
    rec = []
    for d in [0.0, 0.04, 0.08, 0.12, 1 / 6, 0.20]:
        opt = max(0.0, (1 - (K + 1) * d) / (K + 2))
        vals = [margin(L, r, d) for r in (1 / 6, 5 / 6, 11 / 6)]
        assert abs(vals[0][0] - opt) < 1.0e-12
        rec.append(
            dict(
                row_difference_cycles=d,
                beta_if_B2_is_2=d / 4,
                optimal_gap_cycles=opt,
                gap_by_ratio=[v[0] for v in vals],
                witness_x=vals[0][3],
                height_m=vals[0][3] / old["first_phase_per_m"],
            )
        )
    return dict(K=K, L=L, ratios=[1 / 6, 5 / 6, 11 / 6], trials=rec)


if __name__ == "__main__":
    check()
    src = dump(run())
    f = HERE / "design.json"
    if sys.argv[1:] == ["--save"]:
        f.write_text(src, encoding="utf8", newline="\n")
    else:
        assert not sys.argv[1:] and f.read_text(encoding="utf8") == src
    print(src)
