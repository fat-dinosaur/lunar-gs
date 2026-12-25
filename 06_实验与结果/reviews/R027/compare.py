"""R027 stage two. Read the pinned public first summary only after checking the prior blind report."""
import bisect
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
SEAL = "fe8cf3e0df41e972700071d1d12056ad7853600e"
DIGESTS = {
    "BLIND.md": "56bd70d6a0520e050200de6349eff78569fdb92c7c7406e25d30f93a22c7592c",
    "independent.json": "547dd040e3c32bdb3fcf990e221110d9678b867c8d2a20eadc5cfbb18ba5db37",
    "independent.py": "22fe499dc1a06ec4e94d3f185a5848e7c4fdd76790a73812ca8042c7ea57a49f",
}
for name, digest in DIGESTS.items():
    if hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
        raise ValueError("blind stage changed: "+name)

import independent as a  # noqa: E402


def metric_block(q, table=None):
    d = dict(n=q["n"], evaluated=q["total"], gain_by_pass=q["by_day_gain"], equal_pass_gain_m=q["gain"])
    if table is not None:
        d["equal_pass_mae_m"] = {m: a.average([a.average([abs(x[m]) for x in rows.values()])
                                               for rows in table.values()]) for m in a.METHODS}
    else:
        d["equal_pass_mae_m"] = q["equal_mae"]
        d["by_pass"] = {day: {m: {("p95_abs_m" if k == "p95" else "n" if k == "n" else k+"_m"): v
                                    for k, v in scores.items()} for m, scores in stats.items()}
                        for day, stats in q["residual_stats_m"].items()}
    return d


def signed_gap(x, y, shift):
    return abs(x-shift)-abs(y-shift)


def position(rows):
    distances = [0.]
    for l, r in zip(rows, rows[1:]):
        def sphere(p):
            x = math.cos(p["lat"])
            return (x*math.cos(p["lon"]), x*math.sin(p["lon"]), math.sin(p["lat"]))
        angle = 2*math.asin(math.dist(sphere(l), sphere(r))/2)
        distances.append(distances[-1]+angle*1737400)
    return distances


def chord_probes(rows, distances, point):
    # Post-comparison diagnostics only. No access to the separate chord rules or their code.
    plans = defaultdict(list)
    times = {r["utc"]: i for i, r in enumerate(rows)}
    from datetime import timedelta
    for j, center in enumerate(distances):
        endpoints = [times.get(rows[j]["utc"]+timedelta(seconds=dt)) for dt in (-4, 4)]
        if None not in endpoints:
            plans["four_seconds"].append([j, *endpoints])
        brackets, close = [j], [j]
        valid = True
        for target in (center-6000, center+6000):
            i = bisect.bisect_left(distances, target)
            if i == 0 or i == len(rows):
                break
            brackets.extend([i-1, i])
            valid &= 1350 <= distances[i]-distances[i-1] <= 1650
            k = min((i-1, i), key=lambda z: abs(distances[z]-target))
            if abs(distances[k]-target) <= 750:
                close.append(k)
        else:
            plans["linear_brackets"].append(brackets)
            if valid:
                plans["linear_brackets_no_gap"].append(brackets)
            if len(close) == 3:
                plans["nearest_half_spacing"].append(close)
    return {k: dict(total=len(combinations), n=sum(all(rows[i]["row"] in point for i in combo)
                                                  for combo in combinations))
            for k, combinations in plans.items()}


def shared_quantization(series, radius):
    """Exact piecewise-affine extrema on the box of endpoint errors of a path.

    Each vertex is made of chains of tight kinks z[i+1]-z[i] in {x_i,y_i},
    with each chain pinned to a box face somewhere. Enumerate projections of
    such vertices both ways. Then optimize jointly by dynamic programming.
    """
    ends = {-radius, radius}
    n = len(series)
    sets = [set(ends) for _ in range(n+1)]
    for step in (1, -1):
        cursor = 0 if step == 1 else n
        vals = ends.copy()
        for _ in range(n):
            nxt = cursor+step
            kinks = series[min(nxt, cursor)] or ()
            vals = ends | {z+step*e for z in vals for e in kinks if abs(z+step*e) <= radius+1e-12}
            vals = {min(radius, max(-radius, z)) for z in vals}
            sets[nxt].update(vals)
            cursor = nxt
    dp = {z: (0., 0.) for z in sets[0]}
    for i, edge in enumerate(series):
        state = {}
        for b in sets[i+1]:
            scores = [(lo+v, hi+v) for k, (lo, hi) in dp.items()
                      for v in [(signed_gap(*edge, b-k) if edge is not None else 0.)]]
            state[b] = min(t[0] for t in scores), max(t[1] for t in scores)
        dp = state
    count = sum(e is not None for e in series)
    return [min(t[0] for t in dp.values())/count, max(t[1] for t in dp.values())/count]


def affine_limits(xy, offset, drift, edge):
    # Each knot x=zero+coefficient*drift, or constant box sides. Check all vertices.
    candidates = {(u, v) for u in (-offset, offset) for v in (-drift, drift)}
    knots = [(c, x) for c, pair in xy for x in pair]
    if edge:
        candidates.update((0., x/c) for c, x in knots if c and abs(x/c) <= drift)
    else:
        for c, x in knots:
            for v in (-drift, drift):
                if abs(x-v*c) <= offset:
                    candidates.add((x-v*c, v))
            for u in (-offset, offset):
                if c and abs((x-u)/c) <= drift:
                    candidates.add((u, (x-u)/c))
        for (c, x), (k, y) in combinations(knots, 2):
            if c != k:
                v = (x-y)/(c-k)
                u = x-c*v
                if abs(v) <= drift and abs(u) <= offset:
                    candidates.add((u, v))
    values = [a.average([signed_gap(*pair, (0 if edge else u)+v*c) for c, pair in xy])
              for u, v in candidates]
    return [min(values), max(values)]


def uncertainty(day_rows, table, method, mode, eligible):
    distances = position(day_rows)
    w = [2*s/distances[-1]-1 for s in distances]
    edge = mode == "edge"
    series = []
    xy = []
    for i, row in enumerate(day_rows[:len(day_rows)-int(edge)]):
        x = table.get(row["row"])
        pair = (x[method], x["gs"]) if x else None
        series.append(pair)
        if pair:
            xy.append(((w[i+1]-w[i] if edge else w[i]), pair))
    q = dict(status="ok", n=len(table), total=len(series),
             gs_mae_m=a.average([abs(p[1]) for _, p in xy]),
             control_mae_m=a.average([abs(p[0]) for _, p in xy]),
             gap_m=a.contrast(table, method), quantization_m={}, affine_m={})
    if edge:
        q["eligible"] = eligible
    for radius in (.5, 1):
        if edge:
            limits = shared_quantization(series, radius)
        else:
            values = [[signed_gap(x, y, k) for k in (x, y, -radius, radius) if abs(k) <= radius]
                      for _, (x, y) in xy]
            limits = [a.average([fun(v) for v in values]) for fun in (min, max)]
        q["quantization_m"][str(radius)] = limits
    if method != "inverse":
        del q["affine_m"]
        return q
    for u in (5, 20):
        for v in (1, 5):
            q["affine_m"][f"{u},{v}"] = affine_limits(xy, u, v, edge)
    return q


def pool(seq):
    out = {}
    for k in seq[0]:
        values = [d[k] for d in seq]
        if k in ("n", "eligible", "total"):
            out[k] = sum(values)
        elif k == "status":
            out[k] = "ok"
        elif isinstance(values[0], dict):
            out[k] = {name: [a.average([x[name][j] for x in values]) for j in (0, 1)] for name in values[0]}
        else:
            out[k] = a.average(values)
    return out


def risk_summary(blind, days, table):
    result = {}
    for method in a.OTHERS:
        for cap in (10, 50, 100):
            key = f"{method}_{cap}"
            q = blind["losses"][key]
            out = dict(service_m=[q["service"]]*2, latent_m=q["latent"],
                       full_group_common_gain_m=blind["main"]["nominal_point"]["gain"][method])
            bad, strata = [], defaultdict(lambda: [0., 0., 0.])
            for d, rows in days.items():
                lower, upper = [0.], [0.]
                mass = 1/(3*len(rows))
                for row in rows:
                    cell = strata[row["result"]["h0_proxy"]["category"]]
                    cell[0] += mass
                    z = table[d].get(row["row"])
                    if z is None:
                        cell[2] += mass*cap
                        continue
                    x, y = z[method], z["gs"]
                    curr = min(cap, abs(x))-min(cap, abs(y))
                    cell[1] += mass*curr
                    # A single reference may be changed arbitrarily, keeping both predictions fixed.
                    span = min(abs(x-y), cap)
                    lower.append((-span-curr)/len(rows))
                    upper.append((span-curr)/len(rows))
                bad.append([min(lower), max(upper)])
            out["one_contaminated_per_pass_m"] = [q["service"]+a.average([b[i] for b in bad])
                                                  for i in (0, 1)]
            if cap == 50:
                out["by_proxy"] = {g: dict(mass=mass, contribution=dict(service=[s, s], latent=[s-b, s+b]))
                                   for g, (mass, s, b) in strata.items()}
                status = {ref: {sym: dict(n=0, mass=0.) for sym in ("neither", "base_only", "candidate_only", "both")}
                          for ref in ("with_ref", "no_ref")}
                for d, rows in days.items():
                    for row in rows:
                        cell = status["with_ref"]["both" if row["row"] in table[d] else "neither"]
                        cell["mass"] += 1/(3*len(rows))
                        cell["n"] += 1
                out["status"] = status
            result[key] = out
    return result


def expected(blind):
    days, _ = a.inputs()
    sets = {d: a.edges(rows)[0] for d, rows in days.items()}

    def tables(channel, mode):
        return {d: a.residuals(rows, sets[d][mode], channel, mode == "point") for d, rows in days.items()}

    base = {m: tables("nominal", m) for m in ("point", "edge")}
    summary = {k: metric_block(q) for k, q in blind["main"].items()}
    cov = {}
    for d, item in blind["coverage"].items():
        r = "sensitivity" if d == a.DAYS[0] else "candidate"
        cov[d] = dict(planned=item["planned"], states=item["status"], states_verified=item["checked_points"],
                      delivered=summary["nominal_point"]["n"][d], pressure_delivered=summary["guard_point"]["n"][d],
                      sparse=item["sparse"], reference={"ok": item["references"]}, per_surface=item["native"],
                      diagnostics=item["diagnostics"], pair_status=item["state_pairs"],
                      pair_tiers={r: item["accepted_geometry"], "sampling": len(item["gaps"])})
    drills = {}
    for k, q in blind["diagnostics"].items():
        if k == "nominal_even":
            continue
        ch, mode = (k.split("_", 1) if k in ("fixed_edge", "clean_edge", "nominal_odd", "nominal_segments",
                                             "guard_segments") else (k, "point"))
        target = {"nominal_odd": "disjoint", "nominal_segments": "segments", "consistent": "sparse"}.get(k, k)
        drills[target] = metric_block(q, tables(ch, mode))
    for k, name in [("guard", "guard_point"), ("guard_confirmed", "guard_checked"),
                    ("confirmed_state", "nominal_checked")]:
        drills[k] = {z: v for z, v in summary[name].items() if z != "by_pass"}
    strict = {d: {r["row"]: base["point"][d][r["row"]] for r in rows
                  if r["row"] in base["point"][d] and r["result"]["counts"]["common"] >= 97**2*.8}
              for d, rows in days.items()}
    drills["strict_coverage"] = metric_block(a.reduce_passes(strict, details=False), strict)
    for mode in ("point", "edge"):
        drills["pressure_"+mode] = {k: dict(gain_m=blind["pressure"][mode+k], n=summary["guard_"+mode]["n"])
                                    for k in ("20", "40", "60")}

    compare = {}
    for m in a.OTHERS:
        compare[m] = {}
        for mode in ("point", "edge"):
            by_day = {d: uncertainty(rows, base[mode][d], m, mode, len(sets[d]["edge"]))
                      for d, rows in days.items()}
            compare[m][mode] = dict(by_day=by_day, equal_pass=pool(list(by_day.values())))
    probes = {d: chord_probes(rows, position(rows), base["point"][d]) for d, rows in days.items()}
    return probes, dict(id="E007", n=len(a.IDS), possible_edges=sum(len(rows)-1 for rows in days.values()),
                verified_continuous_arc_pairs=0, coverage=cov, point=summary["nominal_point"],
                difference=summary["nominal_edge"], protected=dict(point=summary["guard_point"],
                difference=summary["guard_edge"]), candidate_only=dict(nominal=summary["two_nominal_edge"],
                protected=summary["two_guard_edge"], protected_confirmed=summary["two_guard_checked"]),
                risk=risk_summary(blind, days, base["point"]), sensitivity=drills,
                uncertainty=dict(comparisons=compare))


def leaves(root, prefix=()):
    if isinstance(root, dict):
        if not root:
            yield prefix, {}
        for k, obj in root.items():
            yield from leaves(obj, prefix+(k,))
    elif isinstance(root, list):
        if not root:
            yield prefix, []
        for i, obj in enumerate(root):
            yield from leaves(obj, prefix+(str(i),))
    else:
        yield prefix, root


def main():
    blind = json.loads((ROOT/"independent.json").read_bytes())
    a.require(a.output() == (ROOT/"independent.json").read_text("utf-8").strip(), "independent rerun")
    probes, candidate = expected(blind)
    raw = subprocess.check_output(["git", "show", a.REV+":"+a.REL+"first_summary.json"], cwd=ROOT)
    meta = json.loads(a.read_fixed()[a.REL+"release.json"])
    a.require(a.sha(raw) == meta["summary_sha256"], "published first summary hash")
    published = json.loads(raw, object_pairs_hook=a.unique)
    official = dict(leaves(published))
    our = dict(leaves(candidate))
    errors = {}
    unchecked = ["/".join(p) for p in sorted(official.keys()-our.keys())]
    counts = Counter()
    maxima = defaultdict(float)
    for p, v in our.items():
        x = official.get(p)
        branch = p[0]
        if branch == "uncertainty":
            branch += "."+p[3]
        counts[branch] += 1
        numeric = type(v) is float and a.finite(x)
        if numeric:
            maxima[branch] = max(maxima[branch], abs(x-v))
            ok = math.isclose(v, x, abs_tol=1e-9, rel_tol=1e-11)
        else:
            ok = type(x) is type(v) and x == v and p in official
        if not ok:
            errors["/".join(p)] = [v, x]
    print(json.dumps(dict(blind_commit=SEAL, reference_sha256=a.sha(raw), public_leaves=len(official),
                          attempted=sum(counts.values()), checked_counts=counts, max_float_diff=maxima,
                          unmatched=errors, unchecked=unchecked, chord_probes=probes,
                          published_chord=published["uncertainty"]["comparisons"]["inverse"]["chord_6km"]),
                     sort_keys=True, indent=2, allow_nan=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
