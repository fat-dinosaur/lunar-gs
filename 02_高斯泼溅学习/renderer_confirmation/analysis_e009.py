"""Predeclared block-level estimands. No renderer, generator or input files."""
from math import comb, fsum
from common import CFG, DEFAULT, np, require

METRICS = ("L", "J", "abs_P", "abs_M", "abs_F", "MAE", "paint", "B",
           "mae_P", "mae_M", "mae_F")
PROTECT = ("abs_P", "abs_M", "abs_F", "MAE")
MODES = ("default", "marginal")


def mean(xs):
    values = list(xs)
    if not values or None in values:
        return None
    return fsum(values)/len(values)


def block_summary(block, primary, complete):
    """Each of the eight cells has eight T,A,H contrasts, even on failed blocks."""
    require(len(primary) == 64 and len({(r["angle"], r["diameter"], r["changed"], r["T"],
            r["A"], r["H"]) for r in primary}) == 64, "missing or repeated contrast")
    default = [r for r in primary if (r["T"], r["A"], r["H"]) == DEFAULT]
    require(len(default) == 8, "default point absent")
    reasons = [] if complete else ["coverage_or_numeric"]
    wins = sum(r["L"] is not None and r["L"] > 0 for r in default)
    if wins < CFG["minimum_L_wins"]:
        reasons.append("L_wins")
    row = dict(block=block, complete=int(complete), wins=wins)
    for mode, items in zip(MODES, (default, primary), strict=True):
        for k in METRICS:
            val = mean(d[k] for d in items)
            row[mode+"_"+k] = val
            gate = (CFG["min_gain_"+k] if k in ("L", "J") else
                    -CFG["max_degradation"] if k in PROTECT else None)
            if gate is not None and (val is None or val < gate):
                reasons.append(mode+"_"+k)
    for f in ("T", "A", "H"):
        for k in METRICS:
            low, high = [mean(d[k] for d in primary if d[f] == v) for v in (0, 1)]
            row["interaction_"+f+"_"+k] = None if None in (high, low) else high-low
    return row | dict(success=int(not reasons), failure="|".join(reasons))


def finite_tail(population, total, draws, cutoff):
    """P(X >= cutoff) under simple random sampling without replacement."""
    lo, hi = max(cutoff, draws-(population-total), 0), min(total, draws)
    return sum(comb(total, k)*comb(population-total, draws-k)
               for k in range(lo, hi+1))/comb(population, draws)


def finite_ci(population, draws, wins):
    def lower(x):
        left, right = 0, population
        while left < right:
            mid = (left+right)//2
            if finite_tail(population, mid, draws, x) >= (1-CFG["interval"])/2:
                right = mid
            else:
                left = mid+1
        return left
    return [lower(wins)/population, 1-lower(draws-wins)/population]


def rates(n, wins):
    from scipy.stats import binomtest
    rule = CFG["formal"]
    N = rule["high_exclusive"]-rule["low"]
    require(n == rule["count"] and 0 <= wins <= n, "invalid number of units")
    p_finite = finite_tail(N, N//2, n, wins)
    interval = binomtest(wins, n).proportion_ci(CFG["interval"], method="exact")
    p_iid = sum(comb(n, k) for k in range(wins, n+1))/2**n
    passed = wins >= CFG["required_successes"]
    require(passed == (p_finite <= CFG["one_sided_alpha"]) == (p_iid <= CFG["one_sided_alpha"]),
            "boundary disagreement")
    return dict(finite_p=p_finite, finite_interval=finite_ci(N, n, wins),
                iid_reference_p=p_iid, iid_reference_interval=list(interval), reject=passed)


def aggregate(phase, blocks):
    n = len(blocks)
    wins = sum(r["success"] for r in blocks)
    report = dict(units=n, successes=wins, complete=sum(r["complete"] for r in blocks),
                  fraction=wins/n, confirmation=None, paired={}, bootstrap=None)
    if phase == "formal":
        report["confirmation"] = rates(n, wins)
    if report["complete"] < n:
        report["continuous_status"] = "incomplete: no complete-case inference"
        return report
    report["continuous_status"] = "complete"
    if phase == "formal":
        rng = np.random.Generator(np.random.PCG64(CFG["development"][0]))
        draws = rng.integers(n, size=(CFG["bootstrap_draws"], n))
        report["bootstrap"] = dict(replicates=len(draws), unit="block", method="percentile")
    for field in blocks[0]:
        if field.startswith(("default_", "marginal_", "interaction_")):
            values = np.array([b[field] for b in blocks], dtype=float)
            worst = int(values.argmin())
            item = dict(mean=float(values.mean()), minimum=float(values[worst]),
                        minimum_block=blocks[worst]["block"], maximum=float(values.max()))
            if phase == "formal":
                alpha = (1-CFG["interval"])/2
                item["interval"] = np.quantile(values[draws].mean(1), [alpha, 1-alpha]).tolist()
            report["paired"][field] = item
    return report
