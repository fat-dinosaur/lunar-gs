"""R031 stage 3: read only named public objects and the sealed R031 computations."""
import csv
import io
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F

import replay_relative as sealed
from replay_relative import b, require, sha

PUBLIC = "b7e4dabd99461edeb58c76bf8869c8e740d23e4d"
ROOT = b.HERE
L = "replication/E008_release/"
R = "records/E008/"
H = "reviews/R030/"
E = "replication/E008_effect/attenuation.json"
FILES = (L+"claim.json", L+"release.json", L+"relative.json", L+"first_summary.json",
         R+"manifest.json", R+"trials.csv", R+"summary.json", E,
         H+"audit.json", H+"edges.csv", H+"endpoints.csv", H+"totals.csv")
SITES = tuple(map(str, b.ORBITS))
M = {m: b.METHODS.index(m) for m in b.CONTROLS}
ABS, REL = 1e-9, 1e-11
FIXED = "common_disc"


def show(path):
    require(path in FILES, "public path")
    return subprocess.check_output(["git", "--no-replace-objects", "show", "--no-textconv",
                                   "--no-ext-diff", PUBLIC + ":" + b.BASE + path], cwd=ROOT)


def leaves(v):
    if type(v) is dict:
        return sum(leaves(t) for t in v.values())
    if type(v) is list:
        return sum(leaves(t) for t in v)
    return 1


def scalar(x, want):
    if x == "":
        return "" if type(want) is str else None
    if type(want) is bool:
        return {"True": True, "False": False}[x]
    if type(want) in (int, float):
        return type(want)(x)
    return x


class Check:
    def __init__(self):
        self.stats = defaultdict(lambda: dict(leaves=0, floating=0, max_abs=0.0, mismatches=0))
        self.examples = []

    def compare(self, tag, got, want, name="", *, csv_text=False):
        if type(want) in (dict, list):
            require(type(got) is type(want), "wrong structure " + name)
            if type(want) is dict:
                require(got.keys() == want.keys(), (name, got.keys() ^ want.keys()))
                items = want.items()
            else:
                require(len(got) == len(want), "wrong length " + name)
                items = enumerate(want)
            for k, val in items:
                self.compare(tag, got[k], val, f"{name}/{k}", csv_text=csv_text)
            return
        if csv_text:
            got = scalar(got, want)
        s = self.stats[tag]
        s["leaves"] += 1
        if type(want) is float and type(got) in (int, float):
            require(math.isfinite(got) and math.isfinite(want), name)
            s["floating"] += 1
            s["max_abs"] = max(s["max_abs"], abs(want - got))
            ok = math.isclose(got, want, rel_tol=REL, abs_tol=ABS)
        else:
            ok = type(got) is type(want) and got == want
        if not ok:
            s["mismatches"] += 1
            if len(self.examples) < 10:
                self.examples.append((tag, name, got, want))


def project(v, template):
    """Select explicitly committed quantities only; count other leaves separately."""
    return {k: project(v[k], u) for k, u in template.items()} if type(template) is dict else v


def load():
    frozen = sealed.calculate()
    for name, data in frozen.items():
        require(data == (ROOT / name).read_bytes(), "sealed result changed: " + name)
    files = {path: show(path) for path in FILES}
    data = {path: b.decode(raw) for path, raw in files.items() if path.endswith(".json")}
    meta = b.decode(frozen["blind_result.json"])
    require(sha(files[L+"relative.json"]) == meta["relative_sha256"] == sealed.DIGEST, "relative")
    require(files[R+"summary.json"] == files[L+"first_summary.json"], "first vs published summary")
    code = b.pinned()
    for file, raw in code.items():
        require(sha(raw) == data[R+"manifest.json"]["inputs"][file], "manifest " + file)
    positions = {}
    for path, raw in code.items():
        if path.startswith(b.PACK) and path != b.INDEX:
            for spot in b.decode(raw)["spots"]:
                positions[spot["key"]] = spot["es_m"]
    pack = b.bundle()
    ref = b.parse_sheet(pack, data[L+"relative.json"])
    by_kind = {(d, k): list(b.lines(pack, d, k, ref)) for d in b.DOMAINS for k in ("same", "cross")}
    def read(name):
        return list(b.table(frozen[name]))
    measures = {(r["domain"], r["kind"], r["scope"], r["method"]): r
                for r in read("blind_measures.csv")}
    limits = {(r["scope"], r["method"], int(r["cap_m"])): r for r in read("blind_limits.csv")
              if r["domain"] == FIXED and r["kind"] == "same"}
    return files, data, pack, positions, ref, by_kind, measures, limits


def verify_binding(check, files, data, pack):
    manifest = data[R+"manifest.json"]
    rel, claim, audit = (data[k] for k in (L+"release.json", L+"claim.json", H+"audit.json"))
    pinned = pack.metadata
    shared = dict(study="E008", freeze_sha256=pinned["lock_sha256"],
                  prediction_sha256=pinned["index_sha256"])
    want = dict(shared, n=len(pack.weights), derivative_sha256=sealed.DIGEST,
                summary_sha256=sha(files[R+"summary.json"]), claim_sha256=sha(files[L+"claim.json"]),
                witness_sha256=claim["witness_sha256"])
    public = dict(id="E008", rows=len(pack.weights), outputs={
        name: sha(files[R+name]) for name in ("summary.json", "trials.csv")},
        run=dict(first_summary_identical=True, prediction_sha256=pinned["index_sha256"],
                 release_sha256=sha(files[L+"release.json"]), reference_radius_m=1737400,
                 frame="MOON_ME_DE421"))
    audit_want = dict(freeze_sha256=pinned["lock_sha256"], prediction_sha256=pinned["index_sha256"],
                      job_sha256=pinned["job_sha256"], sha256={
                          k: sha(files[H+k]) for k in ("edges.csv", "endpoints.csv", "totals.csv")})
    for v, expected in ((rel, want), (manifest, public), (audit, audit_want),
                        (claim, dict(shared, windows=len(pack.status), keys=len(pack.points),
                                     eligible=sum(not pack.blocked(k) for k in pack.order)))):
        check.compare("binding", project(v, expected), expected)
    for name in (L+"release.json", L+"relative.json", L+"claim.json", L+"first_summary.json"):
        require(manifest["inputs"][b.BASE + name] == sha(files[name]), "manifest " + name)


def row_id(kind, i):
    return f"{kind}_{i:04d}"


def trials(check, files, data, lines, mm):
    table = list(b.table(files[R+"trials.csv"]))
    modeled, separate = [], []
    diff, changed = 0.0, 0
    for kind in ("same", "cross"):
        for i, r in enumerate(lines[FIXED, kind], 1):
            e = r.e
            key = row_id(kind, i)
            meta = dict(id=key, orbit=str(e.orbit), site=e.site, a=e.a, b=e.b, bin15=e.sector,
                        inv_weight=r.w.denominator, delivered=r.pred is not None)
            # Compare integer-first reference, then separately reconstruct publication serialization.
            for rows, y in ((modeled, r.y), (separate, None if r.y is None else
                                               mm[e.b] / 1000.0 - mm[e.a] / 1000.0)):
                q = dict(meta, reference_delta_m=y)
                for j, m in enumerate(b.METHODS):
                    q[m + "_error_m"] = None if r.drop else r.pred[j] - y
                rows.append(q)
            if r.y is not None:
                delta = abs(r.y - separate[-1]["reference_delta_m"])
                changed += delta != 0
                diff = max(delta, diff)
            check.compare("trials", table[len(modeled)-1], modeled[-1], key, csv_text=True)
    require(len(table) == len(modeled) == 2579, "trial rows")
    digest = sha(b.canonical(separate))
    check.compare("binding", digest, data[L+"release.json"]["trials_sha256"], "trial digest")
    return dict(rows=len(table), serialized_sha256=digest,
                float_reference_order_changed=changed, max_order_difference_m=diff,
                known_reference=sum(r["reference_delta_m"] is not None for r in modeled),
                delivered=sum(r["delivered"] for r in modeled))


def retained(rows, small=False):
    ok = [r for r in rows if not r.drop]
    def groups(seq):
        return len({(r.e.site, r.e.frames) for r in seq})
    w, active = float(b.mass(rows)), float(b.mass(ok))
    def losses(i):
        return math.fsum(float(r.w) * abs(r.pred[i] - r.y) for r in ok)
    gains = {m: losses(j) - losses(b.G) for m, j in M.items()}
    out = dict(n=len(rows), evaluated=len(ok), complete=len(rows) == len(ok),
               active_sites=len({r.e.site for r in ok}), active_groups=groups(ok),
               mass=w, evaluated_mass=active, retained_contribution_m=gains)
    if not small:
        require(active > 0 and not out["complete"], "expected partial coverage")
        delivered = [r for r in rows if r.pred is not None]
        methods = {}
        for j, m in enumerate(b.METHODS):
            es = [(float(r.w), r.pred[j]-r.y) for r in ok]
            methods[m] = dict(bias_m=math.fsum(f*x for f, x in es) / active, mae_m=losses(j) / active,
                              rmse_m=math.sqrt(math.fsum(f*x*x for f, x in es) / active))
        out.update(planned_groups=groups(rows), planned_sites=len({r.e.site for r in rows}),
                   eligible=len(delivered), coverage=active/w, delivered_mass=float(b.mass(delivered)),
                   conditional=dict(methods=methods, gain_m={m: v/active for m, v in gains.items()}),
                   full=None)
    return out


def edge_tree(pack, ref, lines, measures):
    def bins(rows, label):
        parts = defaultdict(list)
        for r in rows:
            e = r.e
            name = str(e.sector) if label == "angle" else e.a.split("/")[-1] + "-" + e.b.split("/")[-1]
            parts[name].append(r)
        return {k: retained(g, small=True) for k, g in parts.items()}

    result = {}
    for kind in ("same", "cross"):
        result[kind] = {}
        for d in b.DOMAINS:
            rows = lines[d, kind]
            entry = retained(rows)
            orbits = {s: retained([r for r in rows if str(r.e.orbit) == s]) for s in SITES}

            def equal(skip=""):
                # The sealed CSV stores pooled omit-one values and the eight separate orbit values.
                ids = [s for s in SITES if s != skip]
                return {m: math.fsum(float(measures[d, kind, s, m]["G_cond_m"]) for s in ids)
                        / len(ids) for m in M}

            entry["conditional_equal_orbit_gain_m"] = equal()
            if d == FIXED:
                entry["by_orbit"] = orbits
                entry["omit_one"] = {s: dict(conditional_equal_orbit_gain_m=equal(s), full_gain_m=None)
                                     for s in SITES}
                entry["bins"] = {label: bins(rows, label) for label in ("angle", "spot_pair")}
            result[kind][d] = entry
    return dict(id="E008", sites=len(pack.status), statuses=dict(Counter(pack.status.values())),
                frames=len({k.rsplit("/", 1)[0] for k in pack.order}), beams=len(pack.order),
                missing=dict(Counter(ref[1].values())), reference_available=len(pack.order)-len(ref[1]),
                primary_control="inverse", positive_gain="favours_gs", end_point="incomplete",
                supports={d: sum(x is not None for x in pack.values[d].values()) for d in b.DOMAINS},
                edges=result)


def baseline_limits(pack, ref, rows, measures, limits):
    def block(part, m, scope):
        # Published orbit bounds normalize to the orbit; the blind CSV keeps global weights.
        scale = float(b.mass(part))
        points = {k for r in part for k in (r.e.a, r.e.b)}
        observed = [r for r in part if not r.drop]
        coverage = {}
        for name, present in (("delivered", True), ("refused", False)):
            for suffix, known in (("known", True), ("unknown", False)):
                bucket = [r for r in part if (r.pred is not None) == present and (r.y is not None) == known]
                coverage[name + "_" + suffix] = dict(count=len(bucket), weight=float(b.mass(bucket))/scale)
        caps = {}
        for cap in b.CAPS:
            base = limits[scope, m, cap]
            caps[str(cap)] = {}
            missing = cap * float(b.mass(part)-b.mass(observed)) / scale
            for label in ("service", "latent"):
                lo, hi = (float(base[label + "_" + side + "_m"]) / scale for side in ("lo", "hi"))
                item = dict(gain=[lo, hi], edgewise_gain=[lo, hi], identified_gain=lo if lo == hi else None,
                            strict_sign="gs" if lo > 0 else "b" if hi < 0 else "undetermined")
                for k, j in (("gs", b.G), ("b", M[m])):
                    cost = math.fsum(float(r.w)*min(cap, abs(r.pred[j]-r.y)) for r in observed) / scale
                    item[k] = [cost + (missing if label == "service" else 0), cost + missing]
                caps[str(cap)][label] = item
        return dict(points=len(points), edges=len(part), frames=len({k.rsplit("/", 1)[0] for k in points}),
                    delivered_points=sum(pack.values[FIXED][k] is not None for k in points),
                    known_ref_points=sum(ref[0][k] is not None for k in points), coverage=coverage, caps=caps)

    out = {m: block(rows, m, "all") for m in M}
    out["inverse"] = dict(all=out["inverse"], direction="b_minus_gs", schema="EB01", unit="m",
                          orbits={s: block([r for r in rows if str(r.e.orbit) == s], "inverse", s)
                                  for s in SITES})
    primary = measures[FIXED, "same", "all", "inverse"]
    return dict(contamination=out, channel=dict(coverage=float(F(primary["retained"])),
                gain_m=float(primary["G_orig_m"]), scope="retained_contribution"))


def summary(check, data, pack, ref, lines, measures, limits):
    actual = data[L+"first_summary.json"]
    tree = edge_tree(pack, ref, lines, measures)
    main = {k: v for k, v in actual.items() if k != "sensitivity"}
    check.compare("nominal", main, tree)
    extra = baseline_limits(pack, ref, lines[FIXED, "same"], measures, limits)
    check.compare("baseline_limits", project(actual["sensitivity"], extra), extra)
    counts = {k: leaves(v)-leaves(extra.get(k, {})) for k, v in actual["sensitivity"].items()}
    require(sum(counts.values()) + leaves(main) + leaves(extra) == leaves(actual), "leaf partition")
    pooled = {}
    for kind, domains in tree["edges"].items():
        pooled[kind] = {}
        for key in ("all", *SITES):
            col = "all" if key == "all" else "omit_" + key
            group = domains[FIXED] if key == "all" else domains[FIXED]["omit_one"][key]
            pooled[kind][col] = dict(pooled_m=float(measures[FIXED, kind, col, "inverse"]["G_cond_m"]),
                                    equal_orbit_m=group["conditional_equal_orbit_gain_m"]["inverse"])
    return dict(total_leaves=leaves(actual), unchecked_sensitivity_leaves=counts,
                inverse_vs_gs=pooled)


def lower_bound(es, disk, point):
    # R030 theory section 4. NW-SE diagonal, uniform 5 m disk and triangle area step^2 / 2.
    y, x = sorted((v / 1.5) % 1.0 for v in es)
    bary = (1-x, x-y, y)
    extrema = [0.] + [math.pi * 2.5**2 * 2 / 1.5**2 * (12*q-3) for q in bary]
    low, high = min(extrema), max(extrema)
    return max(abs(disk), abs(2*point - (high+low)*disk) / (high-low))


def endpoint_check(check, files, pack, positions, rows):
    deg = Counter(k for r in rows for k in (r.e.a, r.e.b))
    active = Counter(k for r in rows if not r.drop for k in (r.e.a, r.e.b))
    result = {}
    degree_zero = 0
    for record in b.table(files[H+"endpoints.csv"]):
        key = record["key"]
        require(key not in result, "duplicate endpoint")
        o, f, s = map(int, key.split("/"))
        site = pack.points[key]["site"]
        disk = pack.values[FIXED][key]
        point = pack.values["common_point"][key]
        cause = "" if disk is not None else ("missing" if pack.status[site] == "ok" else pack.status[site])
        out = dict(key=key, orbit=o, site=site, frame=f, spot=s, disc_ok=disk is not None, reason=cause,
                   degree=deg[key], active_degree=active[key])
        for m, j in M.items():
            amplitude = disk_diff = magnitude = point_diff = bound = None
            if disk is not None:
                # A is passed through from the published endpoint report, not rebuilt from maps.
                amplitude = float(record[m+"_A"])
                disk_diff = disk[b.G] - disk[j]
                point_diff = point[b.G] - point[j]
                magnitude = abs(disk_diff)
                bound = lower_bound(positions[key], disk_diff, point_diff)
                require(math.isfinite(amplitude) and amplitude >= bound-1e-8, "A below P1 bound")
                degree_zero += active[key] == 0 and m == "inverse"
            for col, value in zip(("A", "d", "C", "t", "lower"),
                                  (amplitude, disk_diff, magnitude, point_diff, bound), strict=True):
                out[m+"_"+col] = value
        require(record.keys() == out.keys(), "endpoint fields")
        # Do not count supplied, unverified nonempty A as a matching comparison.
        wanted = {k: v for k, v in out.items() if v is None or not k.endswith("_A")}
        check.compare("R030_endpoints", project(record, wanted), wanted, key, csv_text=True)
        result[key] = out
    require(set(result) == set(pack.order), "endpoint universe")
    return result, degree_zero


def edge_check(check, files, data, pack, rows, endpoints):
    fields = ("A", "C", "D", "signed", "disc_loss", "move_loss", "D_point", "A_lower")
    partition = defaultdict(list)
    result = {}
    for i, (r, record) in enumerate(zip(rows, b.table(files[H+"edges.csv"]), strict=True), 1):
        e = r.e
        a, z = endpoints[e.a], endpoints[e.b]
        key = row_id("same", i)
        out = dict(id=key, orbit=e.orbit, site=e.site, frame=e.frames[0], a=e.a, b=e.b, spot_a=a["spot"],
                   spot_b=z["spot"], bin15=e.sector, inv_weight=r.w.denominator, active=not r.drop,
                   reason_a=a["reason"], reason_b=z["reason"])
        label = r.drop or "available"
        if label == "support":
            label += "_both" if a["reason"] and z["reason"] else "_one"
        partition[label].append(r)
        for m in M:
            prefix = m+"_"
            vals = [None]*len(fields)
            if not r.drop:
                amp = a[prefix+"A"] + z[prefix+"A"]
                c = a[prefix+"C"] + z[prefix+"C"]
                signed = z[prefix+"d"] - a[prefix+"d"]
                point = abs(z[prefix+"t"] - a[prefix+"t"])
                lower = a[prefix+"lower"] + z[prefix+"lower"]
                vals = [amp, c, abs(signed), signed, amp-c, c-abs(signed), point, lower]
            out.update({prefix+k: v for k, v in zip(fields, vals, strict=True)})
        check.compare("R030_edges", record, out, key, csv_text=True)
        result[e] = out
    site_stats = dict(status=dict(Counter(pack.status.values())), beams=len(endpoints),
                      beams_with_disc=sum(v["disc_ok"] for v in endpoints.values()),
                      sites=len(pack.status), frames=len({x.rsplit("/", 1)[0] for x in endpoints}),
                      sites_with_edge=len({r.e.site for r in rows if not r.drop}),
                      frames_with_edge=len({(r.e.site, r.e.frames) for r in rows if not r.drop}),
                      edge_partition={k: dict(edges=len(g), value=float(b.mass(g)), weight=str(b.mass(g)))
                                      for k, g in partition.items()})
    check.compare("R030_support", data[H+"audit.json"]["support"], site_stats)
    return result


def recombine(m, scope, mode, rows, values):
    keep = [r for r in rows if not r.drop]
    total, mass = b.mass(rows), b.mass(keep)
    info = dict(control=m, orbit=scope, mode=mode, n=len(rows), usable=len(keep), planned_mass=str(total),
                active_mass=str(mass), coverage=float(mass/total), full_cap_m=None)
    for label, part in (("planned", rows), ("active", keep)):
        graph = b.graph(part)
        rank, vertices = graph["rank"], graph["keys"]
        info.update({label+"_graph_"+key: v for key, v in dict(vertices=vertices, rank=rank,
                     components=vertices-rank, redundant=len(part)-rank).items()})
    denom = {"fixed": F(1), "conditional": mass}
    local = Counter()
    for r in keep:
        local[r.e.orbit] += r.w

    def w(r):
        return float(r.w / (denom[mode] if mode in denom else len(local)*local[r.e.orbit]))

    for field in ("A", "C", "D", "D_point", "A_lower"):
        info[field] = math.fsum(w(r)*values[r.e][m+"_"+field] for r in keep)
    amp, c, d = info["A"], info["C"], info["D"]
    other_order = math.fsum(w(r)*abs(r.pred[M[m]] - r.pred[b.G]) for r in keep)
    info.update(disc_loss=amp-c, move_loss=c-d, D_edge_order=other_order, disc_loss_lower=info["A_lower"]-c,
                endpoint_A=amp/2, endpoint_C=c/2, disc_fraction=(amp-c)/amp, move_fraction=(c-d)/c,
                retained_fraction=d/amp)
    return info


def check_r030(check, files, data, pack, positions, rows):
    endpoints, isolated = endpoint_check(check, files, pack, positions, rows)
    edge_values = edge_check(check, files, data, pack, rows, endpoints)
    expected = {}
    by_scope = {name: part for name, part in b.scopes(rows) if not name.startswith("omit_")}
    for m in M:
        for scope, group in by_scope.items():
            modes = ["fixed", "conditional"]
            if scope == "all":
                modes.append("equal_orbit_conditional")
            for mode in modes:
                expected[m, scope, mode] = recombine(m, scope, mode, group, edge_values)
    seen = set()
    for row in b.table(files[H+"totals.csv"]):
        t = row["control"], row["orbit"], row["mode"]
        require(t not in seen, "duplicate R030 total")
        seen.add(t)
        check.compare("R030_totals", row, expected[t], "/".join(t), csv_text=True)
    require(seen == expected.keys(), "R030 totals")
    return expected, by_scope, isolated


def attenuation(check, files, data, measures, totals, by_scope):
    controls = {}
    for m, j in M.items():
        out = {}
        for s, rows in by_scope.items():
            blind = measures[FIXED, "same", s, m]
            cost = [abs(r.pred[j]-r.y)-abs(r.pred[b.G]-r.y) for r in rows if not r.drop]
            classes = dict(win=sum(v > 0 for v in cost), loss=sum(v < 0 for v in cost),
                           tie=sum(v == 0 for v in cost))
            def parts(mode, col):
                # Only A requires the R030 release. C/D/T/G come from the prior sealed table.
                values = {k: float(blind[k+"_"+col+"_m"]) for k in "CDTG"}
                values["A"] = totals[m, s, mode]["A"]
                return values
            conditional = parts("conditional", "cond")
            contribution = parts("fixed", "orig")
            ratios = dict(C_over_A=conditional["C"]/conditional["A"],
                          D_over_C=float(blind["D_over_C"]), T_over_D=float(blind["T_over_D"]),
                          G_over_T=float(blind["G_over_T"]))
            inside = float(blind["between_fraction"])
            out[s] = dict(conditional_m=conditional, contribution_m=contribution, full_m=None,
                          both_ends_cancel_majority=ratios["D_over_C"] < .5, ratios=ratios, gs=classes,
                          inside_kept_share=inside, inside_n=int(blind["between"]),
                          inside_weight=blind["between_mass"], kept=int(blind["kept"]),
                          kept_weight=blind["retained"], n=int(blind["edges"]),
                          original_weight=blind["weight"], near_full=inside <= .05 and ratios["T_over_D"] >= .95)
        controls[m] = out
    expected = dict(meters=True, study="E008", comparison="control minus GS", controls=controls,
                    release_sha256=sha(files[L+"release.json"]), source_sha256=sha(files[H+"edges.csv"]))
    check.compare("attenuation", data[E], expected)
    return {m: dict(gs=rows["all"]["gs"], near_full=rows["all"]["near_full"],
                    near_full_orbits=[s for s in SITES if rows[s]["near_full"]]) for m, rows in controls.items()}


def compare():
    files, data, pack, positions, ref, lines, measures, limits = load()
    check = Check()
    verify_binding(check, files, data, pack)
    trial = trials(check, files, data, lines, ref[0])
    main = summary(check, data, pack, ref, lines, measures, limits)
    totals, by_scope, isolated = check_r030(check, files, data, pack, positions, lines[FIXED, "same"])
    details = attenuation(check, files, data, measures, totals, by_scope)
    require(check.stats["attenuation"]["leaves"] == leaves(data[E]), "effect fields")
    return dict(public_revision=PUBLIC, sealed_revision="997d081de5972d477abedf963bbd71ba747fa8ca",
                input_sha256={k: sha(v) for k, v in files.items()}, summary_bytes_equal=True,
                sealed_reproduced=True, absolute_tolerance=ABS, relative_tolerance=REL,
                checks=dict(check.stats), examples=check.examples, trials=trial, first_summary=main,
                R030=dict(endpoints=len(positions), usable_without_incident_edge=isolated,
                          A_inputs_not_reintegrated=5*sum(v is not None for v in pack.values[FIXED].values()),
                          edges=len(lines[FIXED, "same"]), totals=len(totals)),
                attenuation=details)


if __name__ == "__main__":
    result = compare()
    report = b.canonical(result)
    if result["examples"]:
        print(json.dumps(result["examples"], ensure_ascii=True))
        raise SystemExit("discrepancies found")
    dest = ROOT / "comparison.json"
    if sys.argv[1:] == ["--create"]:
        with dest.open("xb") as stream:
            stream.write(report)
    else:
        require(not sys.argv[1:], "expected --create or no option")
    require(report == dest.read_bytes(), "review evidence differs")
    print("OK", sha(report))
