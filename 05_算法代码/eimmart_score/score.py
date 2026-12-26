"""Exact E020 settlement on binary endpoints. No custody, images or real data I/O."""
from collections import Counter
from fractions import Fraction as F
from math import fsum, lcm, sqrt

from .strict import verify_exact
from .population import (ADDITIONAL, CAPS, CATEGORIES, DOMAINS, METHODS, N, ORBITS,
                         PAIRINGS, READOUTS, SECONDARY, SIZES, observations, references, require)


def decide(amounts, masses):
    """Original global mass per orbit, no renormalization by measured coverage."""
    require(len(amounts) == len(masses) == N and
            all(type(v) in (int, F) for v in (*amounts, *masses)), "13 exact contributions")
    require(all(0 <= m <= F(1, N) and abs(x) <= 5*m for x, m in zip(amounts, masses)), "orbit bound")
    coverage, g = sum(masses, F()), sum(amounts, F())
    loo = [(g-x)*F(N, N-1) for x in amounts]
    complete = coverage >= F(1, 2) and min(masses) > 0
    return dict(coverage=coverage, net_m=g, orbits=sum(x > 0 for x in masses),
                orbit_gain_m=[N*x for x in amounts], orbit_coverage=[N*x for x in masses],
                leave_one_m=loo, leave_one_min_m=min(loo), leave_one_max_m=max(loo),
                passes=complete and g > F(1, 100) and min(loo) > 0,
                reverse_passes=complete and g < -F(1, 100) and max(loo) < 0)


def _render(obj, cast=float):
    if isinstance(obj, dict):
        return {k: _render(v, cast) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_render(v, cast) for v in obj]
    if type(obj) is F:
        return cast(obj)
    return obj


def _name(pair):
    return pair[1]+"_vs_"+pair[2]


def _scale(beams, domain, field):
    # Denominators of finite binary floats are powers of two; the largest suffices.
    values = {k: s[domain][field+"_m"] for k, s in beams.items() if s[domain][field+"_full"]}
    unit = lcm(1000, max((x.as_integer_ratio()[1] for row in values.values() for x in row), default=1))

    def integer(x):
        n, d = x.as_integer_ratio()
        return n*(unit//d)

    return unit, {k: tuple(map(integer, row)) for k, row in values.items()}


def _support(beams, refs, edges, domain, field, unit, scaled, den):
    valid, predicted, data = {}, {}, {}
    for e in edges:
        w = den//e.denominator
        require(w*e.denominator == den, "edge lattice")
        if e.a not in scaled or e.b not in scaled:
            continue
        predicted[e] = w
        if refs[e.a] is None or refs[e.b] is None:
            continue
        ref = refs[e.b]-refs[e.a]
        err = tuple(b-a-ref*(unit//1000) for a, b in zip(scaled[e.a], scaled[e.b], strict=True))
        a, b = (beams[k][domain][field+"_m"] for k in (e.a, e.b))
        fp = tuple((float(y)-float(x))-ref*.001 for x, y in zip(a, b, strict=True))
        valid[e] = w
        data[e] = err, fp
    return predicted, valid, data


def _methods(selection, size, data, masses, total, unit):
    """All normalized errors in one orbit or the whole population. Integer sums."""
    mass = sum(masses[e] for e in selection)
    rows = {}
    for j, method in enumerate(METHODS[:size]):
        terms = [(masses[e], data[e][0][j]) for e in selection]
        bias = sum(w*x for w, x in terms)
        absolute = sum(w*abs(x) for w, x in terms)
        square = sum(w*x*x for w, x in terms)
        row = dict(bias_m=F(bias, mass*unit) if mass else None,
                   mae_m=F(absolute, mass*unit) if mass else None,
                   rmse_m=sqrt(F(square, mass*unit*unit)) if mass else None)
        for cap in CAPS:
            price = sum(w*min(abs(x), cap*unit) for w, x in terms)
            row["observed"+str(cap)] = F(price, total*unit)
            row["service"+str(cap)] = F(price+(total-mass)*unit*cap, total*unit)
        rows[method] = row
    return rows


def _crosscheck(fp, exact, masses, cap, audit):
    """Compare independently formed binary64 edge residuals to exact contributions."""
    totals = [fsum(fp[o]) for o in ORBITS]
    g = fsum(totals)
    gap = float(abs(F(g)-exact["net_m"]))
    # Per-term perturbations are bounded separately, so a cancellation at zero
    # cannot license unrelated changes of sign, ordering or weights.
    allowed = audit["max_edge_residual_delta_m"]*2 + 32*cap*2**-52
    require(gap <= allowed, "binary64 gain mismatch")
    result = dict(net_m=g, abs_delta_m=gap)
    audit["comparisons"] += 1
    audit["max_abs_delta_m"] = max(audit["max_abs_delta_m"], gap)
    if cap == 5:
        leave = [fsum(totals[:i]+totals[i+1:])*N/(N-1) for i in range(N)]
        ready = sum(masses, F()) >= F(1, 2) and min(masses) > 0
        result.update(passes=ready and g > .01 and min(leave) > 0,
                      reverse_passes=ready and g < -.01 and max(leave) < 0)
        disagree = any(result[k] != exact[k] for k in ("passes", "reverse_passes"))
        result["decision_differs"] = disagree
        audit["decision_differences"] += int(disagree)
        require(all(abs(F(x)-y) <= 2*allowed for x, y in zip(leave, exact["leave_one_m"])),
                "binary64 leave-one mismatch")
    return result


def _compare(pair, data, weights, orbit_mass, unit, den, methods, audit):
    _, before, after = pair
    i, j = METHODS.index(before), METHODS.index(after)
    mass = sum(weights.values())
    scale = den*unit
    raw, change = 0, 0
    totals = {c: Counter() for c in CAPS}
    magnitudes = Counter()
    floating = {c: {o: [] for o in ORBITS} for c in CAPS}
    for edge, (err, fp) in data.items():
        w = weights[edge]
        a, b = abs(err[i]), abs(err[j])
        raw += w*(a-b)
        change += w*abs(err[i]-err[j])
        for cap in CAPS:
            t = cap*unit
            q = w*(min(t, a)-min(t, b))
            totals[cap][edge.orbit] += q
            magnitudes[cap] += abs(q)
            z = min(cap, abs(fp[i]))-min(cap, abs(fp[j]))
            floating[cap][edge.orbit].append(z/edge.denominator)
    result = {}
    for cap in CAPS:
        gains = [F(totals[cap][o], scale) for o in ORBITS]
        net = sum(gains, F())
        absolute = F(magnitudes[cap], scale)
        require(net == methods[before]["service"+str(cap)]-methods[after]["service"+str(cap)],
                "exact service difference")
        margin = F(cap*(den-mass), den)
        record = dict(net_m=net, positive_m=(absolute+net)/2, negative_m=(net-absolute)/2,
                      absolute_contribution_m=absolute,
                      conditional_absolute_m=F(magnitudes[cap], mass*unit) if mass else None,
                      conditional_raw_m=F(raw, mass*unit) if mass else None,
                      conditional_prediction_difference_m=F(change, mass*unit) if mass else None,
                      cancellation=1-abs(net)/absolute if absolute else None,
                      potential_low_m=net-margin, potential_high_m=net+margin)
        if cap == 5:
            record.update(decide(gains, orbit_mass))
        result[str(cap)] = dict(**_render(record), exact=_render(record, str),
                                binary64=_crosscheck(floating[cap], record, orbit_mass, cap, audit))
    return result


def _condition(kind, field, edges, beams, refs, den, report, strata, audit):
    full = den//N
    subsets = {o: [e for e in edges if e.orbit == o] for o in ORBITS}
    covers, states, methods = {}, {}, {}
    for d in DOMAINS:
        unit, scaled = _scale(beams, d, field)
        pred, valid, data = _support(beams, refs, edges, d, field, unit, scaled, den)
        discrepancy = max((abs(x/unit-y) for err, fp in data.values()
                           for x, y in zip(err, fp, strict=True)), default=0.)
        audit["max_edge_residual_delta_m"] = max(audit["max_edge_residual_delta_m"], discrepancy)
        states[d] = pred, valid, data, unit
        orbit_mass = []
        by_orbit = {}
        for o, selected in [(None, edges), *subsets.items()]:
            known = [e for e in selected if e in valid]
            p = sum(pred.get(e, 0) for e in selected)
            m = sum(valid[e] for e in known)
            total = full if o is not None else den
            stats = dict(original=len(selected), predicted=sum(e in pred for e in selected),
                         available=len(known), original_mass=F(total, den), prediction_mass=F(p, den),
                         available_mass=F(m, den), rejection=F(total-p, total),
                         coverage=F(m, total), identified=m == total)
            summary = _methods(known, SIZES[d], data, valid, total, unit)
            if o is None:
                methods[d] = summary
                report[d] = dict(**_render(stats), methods=_render(summary),
                                 exact=dict(**_render(stats, str),
                                            service5={n: str(v["service5"]) for n, v in summary.items()}))
            else:
                orbit_mass.append(F(m, den))
                by_orbit[o] = (_render(stats), _render(summary))
        report[d]["pairs"] = {_name(pair): _compare(pair, data, valid, orbit_mass, unit, den,
                                                     methods[d], audit)
                              for pair in PAIRINGS if pair[0] == d}
        covers[d] = by_orbit
    missing = {}
    for col, key in enumerate(("predicted", "available")):
        core, ten, fixed = (states[d][col] for d in DOMAINS)
        require(ten.keys() <= core.keys() <= fixed.keys(), "edge nesting")
        missing[key] = {e: core[e] for e in core if e not in ten}

    def drop(sub):
        return {k: v for label, gone in missing.items()
                for k, v in ((label, sum(e in gone for e in sub)),
                             (label+"_mass", sum(gone.get(e, 0) for e in sub)/den))}

    report["loss_to_common"] = drop(edges)
    for o, selected in subsets.items():
        lost = drop(selected)
        for d in DOMAINS:
            stats, table = covers[d][o]
            for method, values in table.items():
                strata.append(dict(kind=kind, readout=field, orbit=o, mask=d, method=method,
                                   **stats, **values, predicted_loss=lost["predicted"],
                                   predicted_drop_mass=lost["predicted_mass"],
                                   available_loss=lost["available"], available_drop_mass=lost["available_mass"]))
    return states


def traditional_gate(pairs, extension):
    """Original comparison labels are fixed. Orient each flag towards traditional."""
    require(type(extension) is bool, "explicit ten-method gate")
    chosen = [*ADDITIONAL, ("common", "traditional", "p_gs")]
    direction = {_name(p): "forward" if p[2] == "traditional" else "reverse" for p in chosen}
    flags = {name: pairs[name]["5"]["passes" if sign == "forward" else "reverse_passes"]
             for name, sign in direction.items()}
    return dict(extension=extension, directions=direction, flags=flags,
                all_pass=extension and all(flags.values()))


def score(rows, records, extension):
    """Return E014-compatible trials, summary and strata. Only the exact test decides."""
    require(type(extension) is bool, "explicit extension gate")
    beams, eligible, order, edges = observations(rows)
    refs, why = references(order, eligible, records)
    den = lcm(*(e.denominator for e in edges))
    require(den == 38525760 and den % N == 0, "weight denominator")
    audit = dict(comparisons=0, max_abs_delta_m=0., max_edge_residual_delta_m=0., decision_differences=0)
    reports, strata, trials = {}, [], {}
    support = {}
    for o in (None, *ORBITS):
        sub = [v for k, v in beams.items() if o is None or int(k.split("/")[0]) == o]
        support[str(o or "all")] = dict(total=len(sub), **{
            d+"_"+r: sum(s[d][r+"_full"] for s in sub) for d in DOMAINS for r in READOUTS})
    for kind in CATEGORIES:
        selected = [e for e in edges if e.kind == kind]
        for field in READOUTS:
            group = reports[kind+"_"+field] = {}
            states = _condition(kind, field, selected, beams, refs, den, group, strata, audit)
            if field == "disc":
                pred, valid, data, unit = states["common6"]
                p10, v10 = states["common"][:2]
                for e in selected:
                    y = refs[e.b]-refs[e.a] if refs[e.a] is not None and refs[e.b] is not None else None
                    err = data[e][0] if e in valid else None
                    trials[e] = dict(kind=kind, window=e.window, a=e.a, b=e.b,
                                     weight_denominator=e.denominator, reference_mm=y,
                                     pred6=int(e in pred), pred10=int(e in p10),
                                     valid6=int(e in valid), valid10=int(e in v10),
                                     prior_error_m=err[2]/unit if err else None,
                                     gs_error_m=err[3]/unit if err else None)
            del states
    primary = reports["same_disc"]["common6"]["pairs"]["prior_vs_gs"]["5"]
    pairs = reports["same_disc"]["common"]["pairs"]
    flags = {_name(p): pairs[_name(p)]["5"]["passes"] for p in SECONDARY}
    extra = {_name(p): pairs[_name(p)]["5"]["passes"] for p in ADDITIONAL}
    require(len(trials) == 13827 and len(strata) == 1352 and audit["comparisons"] == 120, "output count")
    summary = dict(site="EIMMARTA", id="E020", rows=len(trials), independent=False,
                   statuses=dict(Counter(r["result"]["status"] for r in rows)), orbits=list(ORBITS),
                   reference_reasons=why, beam_support=support, groups=reports, primary=primary,
                   secondary=dict(extension=extension, flags=flags, all_pass=extension and all(flags.values())),
                   additional=extra, traditional=traditional_gate(pairs, extension), crosscheck=audit)
    summary["fp_comparison"] = verify_exact(rows, records, summary)
    audit["strict_pairs"] = len(summary["fp_comparison"])
    return [trials[e] for e in edges], summary, strata
