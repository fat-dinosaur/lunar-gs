"""Recompute the four public groups only. No formal input accessor."""
import csv
import io
import json
import sys
from hashlib import sha256
from fractions import Fraction as F
from oracle import (HERE, T, U, CENTERS, np, ticks, audit, check, worst, optimum,
                    orbit_gap, masks, union, graph, grade, digest)
from paired_relief import generate
from guarded_relief import verify_optimum
from shape_evidence.outer import outer

METHODS = ("soft", "trend", "box", "registered")


def verify_widths():
    from shape_continuum.kernel import grid_cost, _toll
    d = graph("soft")
    check(d == grid_cost(True, _toll("soft")).astype(np.int64)*U, "closed form")
    check(graph("trend") == grid_cost(True, None).astype(np.int64)*U, "trend")
    for extra in (1, 4):
        check(graph("soft", extra) == np.minimum(d+extra*U, graph("plain")), "width law")


def groups(rows, field):
    return [g for g in range(4) if all(x[field] == 1 for x in rows if x["group"] == g)]


def summary(rows):
    totals = {}
    for method in METHODS:
        sub = [r for r in rows if r["method"] == method]
        strong = [r for r in sub if r["level"][0] in "ab"]
        check(len(strong) == 16 and len(sub) == 32, "denominator")
        totals[method] = dict(strong_actual=sum(r["actual"] for r in strong),
                              full_actual_groups=groups(strong, "actual"),
                              strong_mean_gain_m=str(sum(F(r["gain_m"]) for r in strong)/16),
                              strong_mean_gain198_m=str(sum(F(r["gain198_m"]) for r in strong)/16),
                              moved_weak_null=sum(r["moved"] for r in sub if r not in strong),
                              worse99=sum(r["worse99"] for r in sub))
        if method != "box":
            totals[method].update(strong_cert=sum(r["certified"] for r in strong),
                                  min_cert=str(min(F(r["cert"]) for r in strong)),
                                  full_cert_groups=groups(strong, "certified"),
                                  full_both_groups=groups(strong, "both"),
                                  branches_all=sum(r["supports"] for r in sub))
    return totals


def margin_record(z, cases, group, level):
    """Post hoc breakpoint check. The continuous interpolation argument is in README."""
    check((z % (U//4)) == 0, "plane quantum")
    for q in cases:
        check(q.gap % (U//4) == 0, "entry lattice")
        for f in (q.lo, q.hi, q.grid_lo, q.grid_hi):
            check((f % (U//4)) == 0, "piecewise affine lattice")
    focus = (group, level) == (3, "b_pit")
    cut = (23*U)//72
    tests = (U//4, 5*U//16, 3*U//8, cut, cut+1) if focus else (3*U//8,)
    points = []
    for e in tests:
        b = union(cases, "soft", e)
        v = optimum(z, b)
        check(min(b.caps.values()) > 0 and len({s for s, _ in b.caps}) == 1, "orientation")
        terms = []
        for (s, k), cap in b.caps.items():
            amount = s*int(v[masks(CENTERS[k])[0]].sum())
            terms.append((4*amount-cap, CENTERS[k], amount, cap))
        gap, center, movement, cap = min(terms)
        if focus:
            check(center == (15, 15) and gap == 23*U//4-18*e, "critical line")
        else:
            check(gap >= 0, "earlier breakdown")
        points.append(dict(group=group, level=level, extra_ticks=str(F(e, U)),
                           active_xy=list(center), branches=len(b.caps),
                           moved_sum=str(F(movement, U)), cap_sum=str(F(cap, U)),
                           margin=str(F(gap, U))))
    return points


def run_dev():
    rows, stress, margins = [], [], []
    for g in range(4):
        scenes = generate(bytes(range(32)), g)
        check(len(scenes) == 8, "group count")
        check(scenes[6]["codes"] == scenes[7]["codes"], "null pair")
        for sample in scenes:
            z = ticks(sample["initial_m"])
            a, b = map(ticks, outer(sample["codes"]).envelope_m())
            answers = {m: audit(z, a, b, m) for m in METHODS}
            check(verify_optimum((z+answers["box"][0])/T, z/T, a/T, b/T, name="direct1"),
                  "original E016 check")
            v, bb, branches = answers["soft"]
            # Post-registration experiment on the same boxes. No tuning.
            widened = {}
            for delta in (1, 4):
                wide = union(branches, "soft", delta*U)
                widened[delta] = wide, optimum(z, wide), worst(v, wide)
            t = ticks(sample["truth_m"])-z
            c = tuple(sample["metadata"]["center_xy"])
            check((a <= t+z) & (t+z <= b), "box cover")
            check(orbit_gap(abs(t), c) <= 0, "soft membership")
            level = sample["level"]
            if level[0] in 'ab':
                margins.extend(margin_record(z, branches, g, level))
            for m, (action, hull, _) in answers.items():
                if level.startswith("null") or ((a <= z) & (z <= b)).all():
                    check(action == 0, "plane is admissible")
                rows.append(dict(group=g, level=level, method=m,
                                 **grade(action, hull, t, c),
                                 prediction_sha256=digest((z+action)/T)))
            for delta, (wide, action, (h, e)) in widened.items():
                metrics = grade(action, wide, t, c)
                threshold = min((q.gap for q in branches if q.gap), default=None)
                entrants = len(wide.caps)-len(bb.caps)
                if not entrants:
                    check(h <= delta*U and e <= 2*delta*U, "width sensitivity")
                stress.append(dict(group=g, level=level, extra_ticks=delta,
                                   first_entry_ticks="never" if threshold is None else str(F(threshold, U)),
                                   new_branches=entrants, old_point_max_loss_ticks=str(F(h, U)),
                                   old_edge_max_loss_ticks=str(F(e, U)), new_cert=metrics["cert"],
                                   new_actual=metrics["actual"], new_both=metrics["both"]))
        print("public group", g, "checked", flush=True)
    return rows, stress, margins


def table(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main():
    from examples import pairs, switch
    check(sys.argv[1:] in ([], ["--record"]), "usage: replay.py [--record]")
    verify_widths()
    rows, stress, margins = run_dev()
    report = dict(groups=summary(rows), margin=margins, synthetic=pairs(), branch_switch=switch())
    for name, data in (("dev.csv", table(rows)), ("width.csv", table(stress)),
                       ("evidence.json", json.dumps(report, ensure_ascii=False, indent=2,
                                                    allow_nan=False)+"\n")):
        path = HERE/name
        if sys.argv[1:]:
            with path.open("xb") as file:
                file.write(data.encode())
        check(path.read_text(encoding="utf-8") == data, name)
        print(name, sha256(data.encode()).hexdigest())


if __name__ == "__main__":
    main()
