"""Internal consistency checks on aggregates. No reference or prediction arrays."""
from fractions import Fraction as F
from math import fsum, isclose
import re

from eimmart_score.population import (ADDITIONAL, CAPS, CATEGORIES, METHODS, ORBITS,
                                      PAIRINGS, READOUTS, SECONDARY, SIZES, require)
from .horizontal import FIELDS
from .inputs import PROTOCOL_SHA
from .tables import contrasts


def _privacy(value):
    """Do not accept raw or edge-level structures in an aggregate report."""
    if type(value) is dict:
        forbidden = {"references", "relative_mm", "reference_mm", "radius_mm", "radius_m",
                     "a", "b", "local_id", "window", "point_m", "disc_m", "prior_error_m",
                     "gs_error_m", "images", "residual_m", "packets", "trials", "spots"}
        require(forbidden.isdisjoint(value), "disallowed detail in aggregate")
        for item in value.values():
            _privacy(item)
    elif type(value) is list:
        for item in value:
            _privacy(item)


def _close(a, b):
    require(isclose(a, b, rel_tol=1e-11, abs_tol=1e-11), "inconsistent diagnostic value")


def _gate(r, domain, name):
    ex = r["exact"]
    gain, coverage = F(ex["net_m"]), F(ex["coverage"])
    by = list(map(F, ex["orbit_gain_m"]))
    masses = list(map(F, ex["orbit_coverage"]))
    loo = [(13*gain-x)/12 for x in by]
    require(len(masses) == len(by) == 13 and sum(by) == 13*gain and sum(masses) == 13*coverage
            and coverage == F(domain["exact"]["coverage"]) and all(0 <= m <= 1 for m in masses)
            and all(abs(v) <= 5*m for v, m in zip(by, masses))
            and list(map(str, loo)) == ex["leave_one_m"]
            and F(ex["leave_one_min_m"]) == min(loo) and F(ex["leave_one_max_m"]) == max(loo)
            and F(ex["potential_low_m"]) == gain-5*(1-coverage)
            and F(ex["potential_high_m"]) == gain+5*(1-coverage), "orbit arithmetic "+name)
    ready = coverage >= F(1, 2) and min(masses) > 0
    flags = dict(passes=ready and gain > F(1, 100) and min(loo) > 0,
                 reverse_passes=ready and gain < -F(1, 100) and max(loo) < 0)
    require(all(r[k] is ex[k] is v for k, v in flags.items()), "strict flags "+name)
    fp = r["binary64"]
    changed = [k for k, v in flags.items() if v != fp[k]]
    require(fp["decision_differs"] is bool(changed), "floating disagreement")
    return changed


def check_summary(s):
    _privacy(s)
    require(s["id"] == "E022" and s["source_trial"] == "E020" and s["engine"] == "aperture_pair"
            and s["site"] == "EIMMARTA" and s["independent"] is False
            and s["protocol_sha256"] == PROTOCOL_SHA and s["scope"] in ("six", "ten")
            and s["orbits"] == list(ORBITS) and s["rows"] == 13827
            and s["windows"] == sum(s["statuses"].values()) == 364
            and all(re.fullmatch("[A-Za-z0-9_:.+-]{1,120}", k) for k in s["statuses"])
            and s["crosscheck"]["comparisons"] == 120
            and s["crosscheck"]["strict_pairs"] == 10, "wrong population or trial")
    why = s["reference_reasons"]
    require(set(why) <= {"prediction_missing", "radius_missing", "radius_nonpositive",
                         "valid", "unspecified_missing"} and sum(why.values()) == 3374
            and s["eligible_count"] == 3374-why.get("prediction_missing", 0)
            == s["beam_support"]["all"]["fixed_point"], "reference turnover")
    for key in ("job_sha256", "eligible_sha256", "receipts_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", s[key]), "invalid digest")
    expected = {a+"_"+b for a in CATEGORIES for b in READOUTS}
    require(set(s["groups"]) == expected, "group inventory")
    for name, groups in s["groups"].items():
        total = 5648 if name.startswith("same") else 8179
        for mask, size in SIZES.items():
            g = groups[mask]
            require(0 <= g["available"] <= g["predicted"] <= g["original"] == total
                    and set(g["methods"]) == set(METHODS[:size])
                    and set(g["pairs"]) == {a+"_vs_"+b for d, a, b in PAIRINGS if d == mask},
                    "support or method counts")
            coverage = F(g["exact"]["available_mass"])
            require(0 <= coverage <= F(g["exact"]["prediction_mass"]) <= 1
                    and float(coverage) == g["coverage"] == g["available_mass"], "coverage")
            for method, v in g["methods"].items():
                require((v["mae_m"] is None) == (coverage == 0) and
                        v["service5"] == float(F(g["exact"]["service5"][method])), "risk identity")
                for cap in CAPS:
                    _close(v["service"+str(cap)], v["observed"+str(cap)]+cap*float(1-coverage))
            for pair, series in g["pairs"].items():
                a, b = pair.split("_vs_")
                for cap in CAPS:
                    v = series[str(cap)]
                    require(float(F(v["exact"]["net_m"])) == v["net_m"], "gain display")
                    _close(v["net_m"], g["methods"][a]["service"+str(cap)]-
                           g["methods"][b]["service"+str(cap)])
                changed = _gate(series["5"], g, pair)
                if name == "same_disc":
                    require(s["fp_comparison"][pair]["changed"] == changed, "FP audit flag")
        for k in ("available", "predicted"):
            require(groups["common"][k] <= groups["common6"][k] <= groups["fixed"][k]
                    and groups["common6"][k]-groups["common"][k] == groups["loss_to_common"][k],
                    "loss to common")
    same = s["groups"]["same_disc"]
    primary = same["common6"]["pairs"]["prior_vs_gs"]["5"]
    require(s["primary"] == primary, "wrong primary mask")
    common = same["common"]["pairs"]
    secondary = {a+"_vs_"+b: common[a+"_vs_"+b]["5"]["passes"] for _, a, b in SECONDARY}
    extras = {a+"_vs_"+b: common[a+"_vs_"+b]["5"]["passes"] for _, a, b in ADDITIONAL}
    traditional = {k: common[k]["5"]["passes" if k == "prior_vs_traditional" else "reverse_passes"]
                   for k in (*extras, "traditional_vs_p_gs")}
    extension = s["scope"] == "ten"
    for key, flags in (("secondary", secondary), ("traditional", traditional)):
        obj = s[key]
        require(obj["extension"] is extension and obj["flags"] == flags and
                obj["all_pass"] is (extension and all(flags.values())), "extension vote")
    require(s["additional"] == extras and s["conclusions"] == dict(
        primary=primary["passes"], primary_reverse=primary["reverse_passes"],
        secondary=all(secondary.values()) if extension else None,
        traditional=all(traditional.values()) if extension else None), "verdict")


def check_strata(s, rows):
    columns = ("kind readout orbit mask method original predicted available original_mass "
               "prediction_mass available_mass rejection coverage identified bias_m mae_m rmse_m "
               "observed1 service1 observed5 service5 observed20 service20 predicted_loss "
               "predicted_drop_mass available_loss available_drop_mass").split()
    keys = [(a, b, str(o), d, m) for a in CATEGORIES for b in READOUTS for o in ORBITS
            for d, size in SIZES.items() for m in METHODS[:size]]
    require(len(rows) == len(keys) == 1352, "wrong strata count")
    buckets = {}
    for row, key in zip(rows, keys, strict=True):
        require(list(row) == columns, "stratum columns")
        require(tuple(str(row[k]) for k in ("kind", "readout", "orbit", "mask", "method")) == key,
                "stratum order")
        a, b, _, d, m = key
        buckets.setdefault((a+"_"+b, d, m), []).append(row)
    for (k, d, m), items in buckets.items():
        g = s["groups"][k][d]
        for name in ("original", "predicted", "available"):
            require(sum(int(r[name]) for r in items) == g[name], "orbit counts")
        _close(fsum(float(r["available_mass"]) for r in items), g["available_mass"])
        for cap in CAPS:
            name = "service"+str(cap)
            _close(fsum(float(r[name]) for r in items)/13, g["methods"][m][name])


def check_stress(s, channels, h):
    _privacy(channels)
    _privacy(h)
    same = s["groups"]["same_disc"]
    require(channels["schema"] == "E022.aperture_channel.1" and
            h["schema"] == "E022.aperture_shift.1" and h["mask"] == "common" and
            channels["orbits"] == h["orbits"] == list(ORBITS) and h["methods"] == list(METHODS)
            and h["computed_displaced_bounds"] is True and h["axes"] == ["south", "east"]
            and h["axis_m"] == [.75*i for i in range(-8, 9)]
            and h["weight_fields"] == list(FIELDS) and set(h["radii"]) == {"3", "6"}
            and h["contrasts"] == [[a, b] for _, a, b in PAIRINGS], "stress inventory")
    service = same["common"]["exact"]["service5"]
    for i, (c, x, r) in enumerate(zip(channels["contrasts"], h["anchors"], contrasts(s), strict=True)):
        mask, a, b = PAIRINGS[i]
        require((c["mask"], c["comparator"], c["candidate"]) == (mask, a, b)
                and c["exact_gain_m"] == r["exact_net_m"] and c["gain_m"] == r["cap5_m"],
                "channel anchor")
        common_gain = F(service[a])-F(service[b])
        require((x["mask"], x["comparator"], x["candidate"]) == ("common", a, b)
                and F(x["exact_gain_m"]) == common_gain
                and x["gain_m"] == float(common_gain), "horizontal anchor")
        require(set(c["channel"]) == {"0.5", "1"} and c["one_bad_frame"]["exact"] is True and
                [len(t) for t in c["one_bad_frame"]["records"]] == [13, 13],
                "channel or frame inventory")
        for amount, pressure in c["channel"].items():
            require(len(pressure["bias_m"]) == 2 and all(len(x) == 5 and
                    all(abs(v) <= float(amount) for v in x) for x in pressure["bias_m"]),
                    "bad channel witness")
            for j in (0, 1):
                _close(pressure["gap_m"][j], abs(pressure["outer_m"][j]-pressure["witnessed_m"][j]))
        for test in (c["one_bad_frame"], c["channel"]["0.5"], c["channel"]["1"]):
            lo, hi = test["outer_m"]
            w, v = test["witnessed_m"]
            require(lo <= w <= c["gain_m"] <= v <= hi, "channel witness outside")
        for radius, nodes in (("3", 49), ("6", 197)):
            info = h["radii"][radius]
            pad = info["roundoff_m"]
            require(info["node_count"] == nodes and pad >= 0
                    and abs(h["nominal"]["gain_m"][i]-float(common_gain)) <= pad
                    and info["support_counts"][FIELDS.index("nominal")] == same["common"]["available"]
                    and info["weight_exact"][FIELDS.index("nominal")] == same["common"]["exact"]["coverage"],
                    "horizontal zero support")
            for key, n in (("single_disk", 1), ("orbit_disk", 13)):
                entry = info[key]
                low, high = entry["service_outer_m"]
                mid = h["nominal"]["gain_m"][i]
                witnesses = entry["service_nodes"]
                lo, hi = (witnesses[k]["gain_m"][i] for k in ("min", "max"))
                require(low[i]-pad <= lo <= mid+pad and mid-pad <= hi <= high[i]+pad,
                        "horizontal witness outside")
                for which in ("core_nodes", "service_nodes"):
                    for side in ("min", "max"):
                        idx = entry[which][side]["index"][i]
                        require(len(idx) == n and all(type(v) is int and 0 <= v < 289 and
                                (v//17-8)**2+(v%17-8)**2 <= (int(radius)/.75)**2 for v in idx),
                                "witness outside disk")
