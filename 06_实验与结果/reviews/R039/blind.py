"""R039 independent phase-level analysis. Input: one explicit directory with seven fixed CSVs."""
import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product
from statistics import median

import check_tables as audit
from check_tables import ANGLES, KINDS, STARTS, PHASES, ROOT, methods, need

N = 96
CELLS = tuple(product(ANGLES, STARTS))
TESTS = ("H1", "H2", "H3", "H4")


def tail(n, k):
    return F(sum(math.comb(n, j) for j in range(k, n+1)), 2**n)


def cp_interval(n, k, alpha=F(1, 80)):
    """Enclose the CP lower endpoint by integer arithmetic at dyadic trial probabilities."""
    need(0 <= k <= n and 0 < alpha < 1, "CP inputs")
    if k == 0:
        return F(0), F(0)
    den = 2**60
    lo, hi = 0, den
    rhs = alpha.numerator*den**n
    coefficients = [(j, math.comb(n, j)) for j in range(k, n+1)]
    while hi-lo > 1:
        x = (lo+hi)//2
        numerator = sum(c*x**j*(den-x)**(n-j) for j, c in coefficients)
        if numerator*alpha.denominator <= rhs:
            lo = x
        else:
            hi = x
    return F(lo, den), F(hi, den)


def holm(success, n=N):
    need(set(success) == set(TESTS) and all(0 <= i <= n for i in success.values()), "tests")
    order = sorted(TESTS, key=lambda k: (-success[k], k))
    result, adjusted, running = {}, F(0), True
    for rank, name in enumerate(order, 1):
        k = success[name]
        p = tail(n, k)
        factor = len(order)+1-rank
        adjusted = min(F(1), max(adjusted, factor*p))
        threshold = F(1, 20*factor)
        running = running and p <= threshold
        need(running == (adjusted <= F(1, 20)), "Holm equivalence")
        lo, hi = cp_interval(n, k)
        result[name] = dict(success=k, n=n, rank=rank, test_cutoff=str(threshold),
                            minimum_count_at_rank=min(j for j in range(n+1) if tail(n, j) <= threshold),
                            p_fraction=str(p), p=float(p), adjusted_fraction=str(adjusted),
                            adjusted=float(adjusted), reject=running, simultaneous_lower=float(lo),
                            lower_enclosure=[str(lo), str(hi)])
    return result


def stats(values):
    a = sorted(values)
    need(len(a) > 0, "empty stratum")
    return dict(n=len(a), mean=math.fsum(a)/len(a), median=float(median(a)),
                minimum=float(a[0]), maximum=float(a[-1]))


def decisions(t, s, cast=Decimal):
    cases, pairs = t["cases"], t["pairs"]
    h1, strong, weak = {}, {}, {}
    for a in ANGLES:
        def rms(m):
            return cast(cases[s, a, "null", m, "zero", "plane"]["centered_rms_m"])
        h1[a] = rms("gs")-rms("normalized")
        strong[a] = cast(pairs[s, a, "pit", "gs", "zero"]["response"])
        weak[a] = cast(pairs[s, a, "weak", "gs", "zero"]["response"])
    phase = t["phase_contrasts"][s, "0", "null", "plane"]
    shift = cast(phase["rms_125_875_m"])
    base = cast(phase["integer_shift_rms_m"])
    delta = {}
    for a, i in CELLS:
        def error(m):
            return cast(cases[s, a, "pit", m, i, "pit"]["mae_m"])
        delta[a, i] = error("normalized")-error("gs")
    result = {}
    for a in ANGLES:
        result["h1_"+a] = h1[a] > cast("0.001")
        result["strong_"+a] = strong[a] > cast("0.5")
        result["weak_"+a] = abs(weak[a]) < cast("0.1")
    result["phase_min"] = shift > cast("0.0001")
    result["phase_control"] = shift > 10*base
    result["H1"] = all(result["h1_"+a] for a in ANGLES)
    result["H2"] = result["phase_min"] and result["phase_control"]
    result["H3"] = all(result["strong_"+a] and result["weak_"+a] for a in ANGLES)
    result["H4"] = result["H1"] and max(delta.values()) <= 0
    metrics = dict(phase_125_875_m=shift, phase_500_1500_m=base,
                   H2_margin_m=shift-max(cast("0.0001"), 10*base),
                   H1_margin_m=min(h1.values())-cast(".001"),
                   H3_strong_margin=min(strong.values())-cast(".5"),
                   H3_weak_margin=cast(".1")-max(map(abs, weak.values())))
    for a in ANGLES:
        metrics.update({"H1_difference_m_"+a: h1[a], "H3_strong_"+a: strong[a], "H3_weak_"+a: weak[a]})
    return result, delta, metrics


def describe_h4(ballots):
    def signs(vals):
        return dict(worse=sum(v > 0 for v in vals), equal=sum(v == 0 for v in vals),
                    better=sum(v < 0 for v in vals), difference_m=stats(vals))

    masks = [set(cell for cell, v in d.items() if v > 0) for vote, d, _ in ballots]
    h1 = [v["H1"] for v, _, _ in ballots]
    cell_report = {}
    for cell in CELLS:
        row = signs([d[cell] for _, d, _ in ballots])
        row.update(only_violation=sum(b == {cell} for b in masks),
                   pass_without_cell=sum(ok and not (b-{cell}) for ok, b in zip(h1, masks, strict=True)))
        cell_report["_".join(cell)] = row

    def leave_out(index, label):
        include = {cell for cell in CELLS if cell[index] == label}
        keep_fails = [bool(b-include) for b in masks]
        return dict(phases_any_worse=sum(bool(b & include) for b in masks),
                    phases_only_here=sum(bool(b) and not (b-include) for b in masks),
                    remaining_any_worse=sum(keep_fails),
                    remaining_joint_fail=sum(f or not ok for ok, f in zip(h1, keep_fails, strict=True)),
                    phase_mean_difference=signs([sum(d[c] for c in include)/len(include)
                                                for _, d, _ in ballots]))

    return dict(cells=cell_report, by_direction={a:leave_out(0, a) for a in ANGLES},
                by_initial={i:leave_out(1, i) for i in STARTS},
                worse_cells=dict(Counter(map(len, masks))),
                worse_directions=dict(Counter(len({c[0] for c in b}) for b in masks)),
                worse_initials=dict(Counter(len({c[1] for c in b}) for b in masks)),
                worse_direction_sets=dict(Counter("+".join(a for a in ANGLES if any(c[0] == a for c in b))
                                                   or "none" for b in masks)),
                nine_pass=sum(not b for b in masks),
                h1_only_failure=sum(not ok and not b for ok, b in zip(h1, masks, strict=True)),
                phase_mean=signs([sum(d.values())/9 for _, d, _ in ballots]),
                phase_max=signs([max(d.values()) for _, d, _ in ballots]),
                closest_to_zero_m=float(min(abs(v) for _, d, _ in ballots for v in d.values())))


def votes(t, seeds):
    all_votes, compact = [], []
    for index, s in enumerate(seeds, 1):
        vote, delta, margin = decisions(t, s)
        binary, other, _ = decisions(t, s, float)
        need(vote == binary and all((delta[k] > 0) == (other[k] > 0) for k in delta),
             "binary boundary discrepancy")
        all_votes.append((vote, delta, margin))
        row = dict(seed_order=index, **{k:int(vote[k]) for k in TESTS})
        row.update({"worse_"+"_".join(cell):int(delta[cell] > 0) for cell in CELLS})
        compact.append(row)
    success = {h:sum(q[h] for q, _, _ in all_votes) for h in TESTS}
    measures = {k:stats(row[k] for _, _, row in all_votes) for k in all_votes[0][2]}
    return (dict(hypotheses=holm(success), H4=describe_h4(all_votes),
                 margins=measures, binary_agreement=True), compact)


def strata(t):
    groups = defaultdict(list)

    def add(group, **values):
        for field, value in values.items():
            groups[group+(field,)].append(float(value))

    for pname, cname in (("pairs", "cases"), ("phase_pairs", "phase_cases")):
        for k, pair in t[pname].items():
            x, y = (t[cname][k+(s,)] for s in audit.SIDES)
            add((pname, k[1], k[2], pair["method"], pair["init"], pair.get("phase", "0.5")
                 if pair["method"] == "gs" else ""),
                pit_mae_m=y["mae_m"], plane_centered_rms_m=x["centered_rms_m"],
                response=pair["response"], mean_mae_m=pair["mean_mae_m"],
                mean_rmse_m=pair["mean_rmse_m"], pit_depth_m=y["depth_m"],
                plane_depth_m=x["depth_m"], diff_depth_m=pair["diff_depth_m"],
                true_diff_depth_m=pair["true_diff_depth_m"], diff_center_m=pair["diff_center_m"],
                diff_rms_m=pair["diff_rms_m"], diff_mae_m=pair["diff_mae_m"])
    for k, r in t["signed_initial"].items():
        add(("signed_initial", k[1], k[2], r["method"], "plus_minus", ""),
            **{r["side"]+"_half_span_rms_m":r["half_span_rms_m"]})
    for k, r in t["physical"].items():
        add(("physical", k[1], k[2], "", "", ""), image_change_rms=r["image_change_rms"],
            derivative_max=r["derivative_max"], hit_max_m=r["hit_max_m"])
    for k, r in t["phase_contrasts"].items():
        add(("phase_contrasts", k[1], k[2], "gs", "zero", ""),
            **{r["side"]+"_"+col:r[col] for col in audit.HEADERS["phase_contrasts"].split()
               if col.endswith("_m")})
    labels = ("source", "angle_deg", "kind", "method", "init", "intercept", "metric")
    need(len(groups) == 2367 and all(len(v) == N for v in groups.values()), "stratum size")
    return [dict(zip(labels, k, strict=True), **stats(groups[k])) for k in sorted(groups)]


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def compute(directory):
    seeds, tables, meta = audit.load(directory)
    with localcontext() as ctx:
        ctx.prec = 80
        result, compact = votes(tables, seeds)
    summaries = strata(tables)
    files = {"strata.csv": csv_bytes(summaries), "phase.csv": csv_bytes(compact)}
    result.update(registered="881f4602c024c6ecf86f34fad674824985389946", checks=meta,
                  ordered_by="ascending numeric seed, start at 1", stratum_rows=len(summaries),
                  output_sha256={k:audit.digest(v) for k,v in files.items()})
    files["result.json"] = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=audit.Path)
    parser.add_argument("--create", action="store_true", help="Create once. Default verifies bytes.")
    args = parser.parse_args()
    files = compute(args.scores)
    if args.create:
        need(not any((ROOT/k).exists() for k in files), "refusing to overwrite")
        for name, raw in files.items():
            with (ROOT/name).open("xb") as handle:
                handle.write(raw)
    for name, raw in files.items():
        need((ROOT/name).read_bytes() == raw, "changed "+name)
        print(name, len(raw), audit.digest(raw))


if __name__ == "__main__":
    main()
