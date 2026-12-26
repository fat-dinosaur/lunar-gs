"""Post-hoc E022 pressure analysis. Only public aggregates and predicted differences."""
from fractions import Fraction as Q
import json

from .bounds import (GATE, GRID_PAD, N, PAD, ceil_um, certify, coupled_min, deletion_profile,
                     floor_um, frame_budget, independent_min, orbit_breakdown, orbit_swap_budget,
                     shrink_witness, slopes)
from .public import BASE, PINS, TARGETS, predictions, require, sources


def q(v):
    return Q(v)


def contrast(spec, opponent):
    hits = [(i, p) for i, p in enumerate(spec["contrasts"])
            if {p["comparator"], p["candidate"]} == {BASE, opponent}]
    (i, p), = hits
    a, b = p["comparator"], p["candidate"]
    require(p["mask"] == "common", "mixed domain")
    return i, [a, b], a + "_vs_" + b, (1 if b == BASE else -1)


def nominal(summary, key, name, sign, tracks, orbits):
    domain = summary["groups"]["same_disc"]["common"]
    exact = domain["pairs"][key]["5"]["exact"]
    service = domain["exact"]["service5"]
    gain = sign*q(exact["net_m"])
    g = [sign*q(x) for x in exact["orbit_gain_m"]]
    cover = list(map(q, exact["orbit_coverage"]))
    loo = [(sum(g)-x)/(N-1) for x in g]
    require(gain == q(service[name])-q(service[BASE]) == sum(g)/N and
            loo == [sign*q(x) for x in exact["leave_one_m"]] and
            cover == [t["support"] for t in tracks] and min(cover) > 0 and
            sum(cover)/N == q(exact["coverage"]) >= Q(1, 2), "exact orbit and support")
    require(exact["passes" if sign == 1 else "reverse_passes"] and
            gain > GATE and min(loo) > 0, "nominal gate")
    require(sum(t["raw"] for t in tracks)/sum(cover) == q(exact["conditional_prediction_difference_m"])
            and all(abs(x) <= t["capacity"] for x, t in zip(g, tracks, strict=True)), "prediction cap")
    positive, negative = sorted([sign*q(exact["positive_m"]), sign*q(exact["negative_m"])], reverse=True)
    require(positive+negative == gain and positive-negative == q(exact["absolute_contribution_m"])
            and q(exact["cancellation"]) == 1-gain/(positive-negative), "cancellation")
    diagnostics = {}
    for group in ("same_disc", "same_point", "cross_disc", "cross_point"):
        fees = summary["groups"][group]["common"]["pairs"][key]
        diagnostics[group] = [floor_um(sign*q(fees[str(cap)]["exact"]["net_m"])) for cap in (1, 5, 20)]
    return gain, g, dict(net_exact_m=str(gain), net_um=floor_um(gain),
                         coverage_exact=str(sum(cover)/N), orbit_min_um=floor_um(min(g)),
                         orbit_min_id=orbits[g.index(min(g))], loo_min_um=floor_um(min(loo)),
                         omitted_at_loo_min=orbits[loo.index(min(loo))],
                         positive_um=floor_um(positive), negative_um=floor_um(negative),
                         cancellation_percent=round(100*float(q(exact["cancellation"])), 3),
                         conditional_capped_um=floor_um(gain*N/sum(cover)),
                         diagnostic_net_um_1_5_20=diagnostics,
                         deletion=deletion_profile(gain, g))


def published_minimum(obj, sign):
    idx = 0 if sign == 1 else 1
    lower = sign*q(obj["outer_m"][idx]) - PAD
    upper = sign*q(obj["witnessed_m"][idx]) + PAD
    require(lower <= upper, "invalid minimum enclosure")
    return lower, upper


def channel_result(channel, i, identifiers, sign, gain, g, tracks, lips):
    record = channel["contrasts"][i]
    require([record["comparator"], record["candidate"]] == identifiers and record["mask"] == "common"
            and sign*q(record["exact_gain_m"]) == gain, "channel anchor")
    frame = record["one_bad_frame"]
    require(frame["exact"] is True, "unresolved frame search")
    floor, witness = published_minimum(frame, sign)
    require(witness - floor < Q(3, 10**9), "frame closure")
    frames = dict(**independent_min(floor, g, lips), witness_ub_um=ceil_um(witness),
                  deletion=deletion_profile(floor, g))
    capacities = [t["capacity"] for t in tracks]
    worst = capacities.index(max(capacities))
    channels = {}
    for radius in ("0.5", "1"):
        case = record["channel"][radius]
        lower, upper = published_minimum(case, sign)
        idx = 0 if sign == 1 else 1
        bias = list(map(q, case["bias_m"][idx]))
        require(len(bias) == 5 and max(map(abs, bias)) <= Q(radius) and
                case["within_target"][idx] and upper-lower <= q(channel["target_gap_m"])+3*PAD,
                "invalid policy")
        result = channels[radius] = dict(**coupled_min(lower, capacities, lips),
            witness_ub_um=ceil_um(upper), witness_below_10mm=upper < GATE,
            bias_m=case["bias_m"][idx], deletion=deletion_profile(lower, capacities))
        if upper < GATE:
            result["scaled_counterexample"] = shrink_witness(bias, upper, tracks)
        # A separate frame corruption AFTER an arbitrary shared channel policy.
        worst_damage = [2*max(t["frames"].values()) for t in tracks]
        for label, mission_count in (("plus_one_frame_total", 1), ("plus_one_per_orbit", N)):
            def damage(values):
                return sum(sorted(values, reverse=True)[:mission_count])
            net = lower - damage(worst_damage)/N
            loo = [(N*lower - cap - damage(worst_damage[:j]+worst_damage[j+1:]))/(N-1)
                   for j, cap in enumerate(capacities)]
            result[label] = certify(net, loo)
    return dict(frame=frames, channel=channels, capacity_ub_um=ceil_um(max(capacities)),
                capacity_max_orbit=channel["orbits"][worst],
                arbitrary_frame_budget=frame_budget(tracks, g, lips),
                arbitrary_orbit=orbit_swap_budget(capacities, g, lips))


def horizontal_result(h, i, ids, sign, gain, g, tracks):
    require(h["contrasts"][i] == ids and sign*q(h["anchors"][i]["exact_gain_m"]) == gain
            and h["node_index"] == "17*row_south+column_east" and
            h["axis_m"] == [.75*j for j in range(-8, 9)], "grid anchor")
    out = {}
    for radius in ("3", "6"):
        r = h["radii"][radius]
        allowed = {17*y+x for x in range(17) for y in range(17)
                   if (x-8)**2+(y-8)**2 <= (int(radius)*4//3)**2}
        require(r["node_count"] == len(allowed) and q(r["roundoff_m"]) < GRID_PAD, "grid and guard")
        support = [d["boxes"][radius] for d in tracks]
        require(min(support) > 0 and sum(support)/N >= Q(1, 2), "robust core support")
        policies = out[radius] = {}
        idx = int(sign == -1)
        side = "max" if idx else "min"
        for mode in ("orbit_disk", "single_disk"):
            node = r[mode]["service_nodes"][side]
            indices = node["index"][i]
            require(len(indices) == (N if mode == "orbit_disk" else 1) and
                    set(indices) <= allowed, "grid witness")
            node_min = sign*q(node["gain_m"][i])
            lo, hi = node_min - GRID_PAD, node_min + GRID_PAD
            continuous = sign*q(r[mode]["service_outer_m"][idx][i]) - GRID_PAD
            core = sign*q(r[mode]["core_outer_m"][idx][i]) - GRID_PAD
            require(continuous <= hi, "outer excludes node")
            # Even a single common policy on the retained tracks can be padded
            # by a nominal omitted track to form an admissible orbit-wise policy.
            expanded = sign*q(r["orbit_disk"]["service_nodes"][side]["gain_m"][i]) - GRID_PAD
            leave = [(N*expanded-x)/(N-1) for x in g]
            policies[mode] = dict(grid=certify(lo, leave), grid_min_ub_um=ceil_um(hi),
                                  witness_indices=indices, witness_below_10mm=hi < GATE,
                                  witness_negative=hi < 0, per_orbit_enlargement_lb_um=floor_um(expanded),
                                  continuous_service_lb_um=floor_um(continuous),
                                  continuous_core_lb_um=floor_um(core),
                                  continuous_sign_certified=continuous > 0)
    return out


def analyze():
    spec, manifest, summary, channel, h = sources()
    all_tracks = predictions(spec, manifest, summary, h)
    first = all_tracks["gs"]
    lips = slopes(first)
    result = dict(schema="R083.posthoc.1", source_pins=PINS, unit="um", orbits=spec["orbits"],
                  effective_coverage=str(sum(t["support"] for t in first)/N),
                  nominal_evaluable=sum(t["full"] for t in first),
                  cut_lipschitz=[str(v) for v in lips[0]], targets={}, horizontal_support={})
    for radius in ("3", "6"):
        core = [t["boxes"][radius] for t in first]
        result["horizontal_support"][radius] = dict(
            core_coverage=str(sum(core)/N), min_track_coverage=str(min(core)),
            node_count=h["radii"][radius]["node_count"],
            unsupported_ub_um=ceil_um(5*sum(t["support"]-x for t, x in zip(first, core, strict=True))/N))
    for name in TARGETS:
        i, ids, key, sign = contrast(spec, name)
        tracks = all_tracks[name]
        gain, g, base = nominal(summary, key, name, sign, tracks, spec["orbits"])
        base["cert"] = independent_min(gain, g, lips)
        stress = channel_result(channel, i, ids, sign, gain, g, tracks, lips)
        swap = stress["arbitrary_orbit"]
        swap["worst_orbit"] = spec["orbits"][swap.pop("worst_index")]
        result["targets"][name] = dict(nominal=base, **stress,
            breakdown=orbit_breakdown(tracks, g, spec["orbits"]),
            horizontal=horizontal_result(h, i, ids, sign, gain, g, tracks))
    targets = list(result["targets"].values())
    fixed = dict(nominal=[d["nominal"]["cert"] for d in targets],
                 one_bad_frame=[d["frame"] for d in targets],
                 arbitrary_orbit=[d["arbitrary_orbit"] for d in targets],
                 half_channel=[d["channel"]["0.5"] for d in targets])
    result["joint"] = {}
    for name, tests in fixed.items():
        require(all(t["gate_certified"] for t in tests), "joint condition not certified")
        result["joint"][name] = {field: min(t[field] for t in tests) for field in
                                 ("full_lb_um", "loo_lb_um", "shared_extra_um", "by_orbit_extra_um")}
    result["joint"]["any_frames"] = min(d["arbitrary_frame_budget"]["any_frames"] for d in targets)
    result["joint"]["box_radius_bracket_um"] = [
        500000 + result["joint"]["half_channel"]["shared_extra_um"],
        min(d["channel"]["1"]["scaled_counterexample"]["radius_um"] for d in targets)]
    result["joint"]["same_witness_prior_p_gs"] = (
        result["targets"]["prior"]["channel"]["1"]["bias_m"] ==
        result["targets"]["p_gs"]["channel"]["1"]["bias_m"])
    # A genuine sign switch for another pair on the ten-method horizontal domain.
    require(h["contrasts"][0] == ["prior", "gs"] and h["anchors"][0]["mask"] == "common",
            "diagnostic contrast")
    nodes = h["radii"]["3"]["single_disk"]["service_nodes"]
    lo = ceil_um(q(nodes["min"]["gain_m"][0]) + GRID_PAD)
    hi = floor_um(q(nodes["max"]["gain_m"][0]) - GRID_PAD)
    require(lo < 0 < hi, "diagnostic sign")
    result["prior_minus_gs_common_3m"] = dict(negative_ub_um=lo, positive_lb_um=hi,
        indices=[nodes[side]["index"][0][0] for side in ("min", "max")])
    return result


def encode():
    return (json.dumps(analyze(), sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


if __name__ == "__main__":
    print(encode().decode("ascii"), end="")
