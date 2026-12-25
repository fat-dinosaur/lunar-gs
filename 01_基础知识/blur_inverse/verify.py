"""BI01 synthetic validation. No image, external data or random state read."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from boxes import BoxPlan, local_interval, inflated_error, D
from exact import ExactLine, minimum_error, mix, adjoint, Q, TAPS, WIDTHS

STRONG = (1, 2, 1)
SIGNED = (-1, 10, -1)
N = 33
SEED = 11033


def check(ok):
    if not ok:
        raise ArithmeticError("BI01 synthetic check failed")


def generate():
    rng = np.random.default_rng(SEED)
    z = rng.integers(0, Q+1, size=(64, N+2))
    numerator = z[:, :-2]+6*z[:, 1:-1]+z[:, 2:]
    y = np.rint(numerator/8).astype(np.int64)
    # Exact integer mixtures can consume the entire one-count error allowance.
    mask = numerator % 8 == 0
    noise = rng.choice([-1, 1], size=y.shape)
    y[mask] = np.clip((y+noise)[mask], 0, Q)
    check(np.max(abs(8*y-numerator)) == 8)
    return z, y


def check_batch(z, y):
    plan = BoxPlan()
    data = y.reshape(4, 16, N)
    data.flags.writeable = False
    batch = plan.bounds(data)
    for k, box in batch.items():
        check(box.shape == (4, 16, N-k+1, 2))
        true = np.lib.stride_tricks.sliding_window_view(z[:, 1:-1], k, axis=1).sum(axis=2)/Q
        true = true.reshape(box.shape[:-1])
        check(np.all((box[..., 0] <= true) & (true <= box[..., 1])))
    # Only group and requested halo may influence the outer interval.
    x = y[1].copy()
    x[:6], x[16:] = 0, Q
    check(np.array_equal(plan.outer(x)[2][10], batch[2][0, 1, 10]))
    mixed = np.stack((y[0], ([0, Q]*17)[:N]))
    check(plan.feasible(mixed).tolist() == [True, False])
    for bad in (mixed, np.ones(N), np.full(N, -1), np.full(N, Q+1), np.zeros(32, int)):
        try:
            plan.bounds(bad)
        except ValueError:
            continue
        raise ArithmeticError("invalid input accepted")
    # A genuine unknown guard. Zero-padding would force the first observation to 0.
    boundary = [512]+[0]*(N-1)
    check(plan.bounds(boundary)[1][0, 0] == 0)
    check(ExactLine(boundary).interval(0, audit=True)[0] == 0)
    check(BoxPlan(1).bounds([Q])[1].shape == (1, 2))
    singular = BoxPlan(5, taps=(1, 0, 1))
    check(singular.skipped > 0 and singular.feasible([2048]*5))
    check(np.isfinite(singular.bounds([2048]*5)[1]).all())
    return dict(rows=len(z), groups_verified=len(z)*121, seed=SEED,
                boundaries=True, inconsistent_rejected=True, locality=True)


def compare(y, taps):
    obj = ExactLine(y, taps=taps)
    check(obj.feasible)
    exact = obj.all_bounds(audit=True)
    plan = BoxPlan(len(y), taps=taps)
    fast = plan.bounds(y)
    check(sum(map(len, exact.values())) == 121)
    summary = {}
    for k in WIDTHS:
        gains = improved = ties = 0
        means = [F(0)]*4
        for i, (lo, hi) in enumerate(exact[k]):
            outer = tuple(map(F, fast[k][i]))
            marginal = tuple(sum(col) for col in zip(*exact[1][i:i+k]))
            single = [sum(map(F, v)) for v in fast[1][i:i+k].T]
            check(0 <= single[0] <= outer[0] <= lo <= hi <= outer[1] <= single[1] <= k)
            check(marginal[0] <= lo and marginal[1] >= hi)
            direct = local_interval(y, i, k, taps=taps)
            check(direct[0] <= lo and direct[1] >= hi)
            # One-sided inflation relative to this particular unrounded dual.
            # Intersecting other valid intervals can only improve these inequalities.
            drift = (F(len(y), 2*D)*(sum(taps)*(1+F(1, Q))+sum(map(abs, taps)))
                     + F(1, Q*D))
            check(direct[0]-drift <= outer[0] and outer[1] <= direct[1]+drift)
            widths = [v-u for u, v in (single, marginal, outer, (lo, hi))]
            for j, value in enumerate(widths):
                means[j] += value
            gains += widths[2] < widths[1]
            improved += widths[3] < widths[1]
            ties += widths[3] == widths[1]
        summary[str(k)] = dict(count=len(exact[k]), outer_narrower_than_exact_sum=gains,
                               optimal_narrower_than_exact_sum=improved, optimal_equal=ties,
                               mean_width=[float(t/len(exact[k])) for t in means])
    return summary, exact


def gray_proof(taps, exact):
    y = [2048]*N
    u = {}
    for k in WIDTHS:
        i = (N-k)//2
        total = sum(v-u for u, v in exact[1][i:i+k])
        opt = exact[k][i][1]-exact[k][i][0]
        records = {}
        for halo in (0, 1, 2, 3, 4, 8, 32):
            lo, hi = local_interval(y, i, k, halo, taps=taps)
            dlo, dhi = map(F, BoxPlan(N, halo, taps=taps).bounds(y)[k][i])
            check(lo <= exact[k][i][0] <= exact[k][i][1] <= hi)
            check(dlo <= exact[k][i][0] <= exact[k][i][1] <= dhi)
            records[str(halo)] = dict(local_width_code=str((hi-lo)*Q),
                                      outer_width_code=float((dhi-dlo)*Q))
            if halo == 4 and k > 1:
                check((dhi-dlo)*Q < (4 if taps == TAPS else Q)*k)
        u[str(k)] = dict(start=i, sum_exact_width_code=float(Q*total),
                         optimum_width_code=float(Q*opt), halo=records)
    return u


def psf():
    # Interior starts dark. Side weights changed equally by +/-1/4096.
    z = [Q, 0]*17+[Q]
    radius = F(1, 1024)
    check(inflated_error(1, radius) == 3)
    results = {}
    for direction in (1, -1):
        t = (512+direction, 3072-2*direction, 512+direction)
        y = [v//Q for v in mix(z, t)]
        check(all(v % Q == 0 for v in mix(z, t)))
        check(ExactLine(y, 0, t).feasible)
        nominal = ExactLine(y)
        required = minimum_error(y)
        safe = BoxPlan(psf_l1=radius).bounds(y)
        for k in WIDTHS:
            for i, (lo, hi) in enumerate(safe[k]):
                check(lo <= sum(z[i+1:i+k+1])/Q <= hi)
        results[str(direction)] = dict(nominal_feasible=nominal.feasible,
                                       exact_min_code_error=str(required),
                                       inflated_covers_truth=True)
        if direction == 1:
            check(nominal.feasible)
            lo = nominal.interval(16, audit=True)[0]
            check(z[17] == 0 and lo > 0)
            results["1"]["false_lower_code"] = float(lo*Q)
        else:
            check(required > 1 and not nominal.feasible)
    return results


def paper_examples():
    # Check the explicit dual and the two alternating witnesses from THEORY.md.
    w = [1, -6, 35, -204, 1189, 1189, -204, 35, -6, 1]
    check(adjoint(w) == [1]+[0]*4+[8119, 8119]+[0]*4+[1])
    pair = F(16*sum(map(abs, w))+2*Q, 8119)
    check(pair == F(54112, 8119))
    y = [2048]*N
    for taps, amp in ((TAPS, 2), (STRONG, 2048)):
        for sign in (-1, 1):
            z = [2048+sign*amp*(-1)**i for i in range(N+2)]
            check(max(abs(F(h, sum(taps))-2048) for h in mix(z, taps)) <= 1)
    for k, ref in ((2, pair), (4, F(508384, 47321)), (8, F(30134080, 1607521))):
        lo, hi = local_interval(y, (N-k)//2, k)
        check((hi-lo)*Q == ref < 4*k)
    lo, hi = local_interval(y, 15, 2, 0, taps=STRONG)
    check((lo, hi) == (F(2, 3)-F(8, 3*Q), F(4, 3)+F(8, 3*Q)))
    lo, hi = local_interval(y, 15, 2, 4, taps=STRONG)
    check((hi-lo)*Q == F(8432, 11))


def main():
    start = perf_counter()
    paper_examples()
    z, random_y = generate()
    result = dict(scope="synthetic only", batch=check_batch(z, random_y),
                  width_order=["sum_outer", "sum_exact_singletons", "outer", "optimal"],
                  cases={}, center={}, psf=psf())
    step = [Q]*16+[3585, 511]+[0]*15
    signed_z = [800+(197*i) % 2401 for i in range(N+2)]
    signed = [round(F(v, 8)) for v in mix(signed_z, SIGNED)]
    for name, y, taps in [
            ("black", [0]*N, TAPS), ("white", [Q]*N, TAPS),
            ("gray", [2048]*N, TAPS), ("strong_gray", [2048]*N, STRONG),
            ("step", step, TAPS), ("random_first", random_y[0], TAPS),
            ("signed", signed, SIGNED)]:
        stats, exact = compare(y, taps)
        result["cases"][name] = stats
        if name in ("gray", "strong_gray"):
            result["center"][name] = gray_proof(taps, exact)
        print(name, "certified", flush=True)
    check(result["cases"]["black"] == result["cases"]["white"])
    print("verification seconds", round(perf_counter()-start, 3))
    return result


def bench():
    _, y = generate()
    plan = BoxPlan()
    rows = np.tile(y, (16, 1))
    # Same arithmetic for every row. Keep timing separate from saved evidence.
    for method in (plan.outer, plan.bounds):
        method(y[:1])
        start = perf_counter()
        out = method(rows)
        print(method.__name__, len(rows), round(perf_counter()-start, 5), out[8].shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(main(), sort_keys=True, allow_nan=False, indent=2)+"\n"
    path = Path(__file__).with_name("synthetic.json")
    if args.save:
        path.write_text(payload, encoding="utf-8", newline="\n")
    else:
        check(path.read_text(encoding="utf-8") == payload)
    bench()
