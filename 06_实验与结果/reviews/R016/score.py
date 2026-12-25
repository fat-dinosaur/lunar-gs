"""R016. Pure fixed-frame, equal-pass comparisons in metres. No file or image I/O.

Use compare(plan, reference, baseline, candidate, cap_m=..., penalty_m=...).
plan maps (pass_id, source_row) to a predeclared stratum. The other mappings
must have exactly the same keys. Positive gains favour the candidate.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum, isclose, isfinite
from numbers import Real


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


@dataclass(frozen=True)
class Reading:
    """A finite radial elevation, or None with an explicit non-ok status.

    radius_m is a vertical half-width on a measured reference, not a footprint.
    """
    value_m: float | None
    status: str = "ok"
    radius_m: float = 0.

    def __post_init__(self):
        _require(isinstance(self.status, str) and self.status.strip() == self.status
                 and self.status, "nonempty status required")
        _require(_finite(self.radius_m) and self.radius_m >= 0, "invalid vertical uncertainty")
        if self.value_m is None:
            _require(self.status != "ok" and self.radius_m == 0, "missing needs a reason")
        else:
            _require(_finite(self.value_m) and self.status == "ok", "use None plus reason on failure")
            _require(isfinite(abs(float(self.value_m))+float(self.radius_m)), "overflowing range")
            object.__setattr__(self, "value_m", float(self.value_m))
        object.__setattr__(self, "radius_m", float(self.radius_m))

    @property
    def ok(self):
        return self.value_m is not None


def index(items):
    """Use on (key, value) pairs before constructing a dict to catch duplicate keys."""
    result = {}
    for key, value in items:
        _require(isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str)
                 and key[0].strip() == key[0] and key[0] and type(key[1]) is int and key[1] > 0,
                 "invalid address")
        _require(key not in result, f"duplicate key {key}")
        result[key] = value
    return result


def e007_plan(strata=None):
    """Frozen address identifiers only, no measurement or imagery is loaded."""
    windows = (("20080312", 47475, 53), ("20080326", 16923, 48), ("20080629", 70366, 53))
    keys = [(date, start+i) for date, start, n in windows for i in range(n)]
    if strata is None:
        return dict.fromkeys(keys, "unknown")
    index(strata.items())
    _require(set(strata) == set(keys), "expected all 154 original addresses")
    return {key: strata[key] for key in keys}


def _parameters(cap_m, penalty_m, k):
    _require(_finite(cap_m) and _finite(penalty_m) and 0 < penalty_m <= cap_m,
             "require 0 < penalty_m <= cap_m")
    _require(type(k) is int and k >= 0, "k_per_pass must be a nonnegative integer")


def _risk(r, z, cap, missing):
    if not z.ok:
        return missing
    if not r.ok:
        return 0., cap
    gap = abs(z.value_m-r.value_m)
    _require(isfinite(gap), "nonfinite residual")
    return min(max(0., gap-r.radius_m), cap), min(gap+r.radius_m, cap)


def _gain(r, b, c, cap, rb, rc):
    if not (b.ok and c.ok):
        return rb[0]-rc[1], rb[1]-rc[0]
    if not r.ok:
        d = min(abs(b.value_m-c.value_m), cap)
        return -d, d
    # A shared reference y is used in both losses. Extrema of the piecewise
    # linear difference occur at the interval ends or one of the six knots.
    # Use offsets, so a small vertical uncertainty survives a large datum.
    lo, hi = -r.radius_m, r.radius_m
    eb, ec = b.value_m-r.value_m, c.value_m-r.value_m
    knots = {lo, hi}
    for x in (eb, ec):
        knots.update(y for y in (x-cap, x, x+cap) if lo <= y <= hi)
    diff = [min(abs(eb-y), cap)-min(abs(ec-y), cap) for y in knots]
    return min(diff), max(diff)


def bounds(reference, baseline, candidate, *, cap_m, penalty_m):
    """Sharp site bounds for the stipulated admissible loss and reference sets."""
    _parameters(cap_m, penalty_m, 0)
    _require(all(isinstance(x, Reading) for x in (reference, baseline, candidate)),
             "expected Reading values at every address")
    _require(not baseline.radius_m and not candidate.radius_m, "radius_m is reference-only")
    cap, cost = float(cap_m), float(penalty_m)
    result = {}
    for name, missing in (("latent", (0., cap)), ("service", (cost, cost))):
        rb = _risk(reference, baseline, cap, missing)
        rc = _risk(reference, candidate, cap, missing)
        interval = _gain(reference, baseline, candidate, cap, rb, rc)
        result[name] = dict(base_m=rb, candidate_m=rc, gain_m=interval)
    return result


def _site(key, stratum, r, b, c, cap, cost):
    main = bounds(r, b, c, cap_m=cap, penalty_m=cost)
    unknown = bounds(Reading(None, "unresolved"), b, c, cap_m=cap, penalty_m=cost)

    def residual(z):
        return z.value_m-r.value_m if z.ok and r.ok else None

    return dict(key=key, stratum=stratum, reference=r, base=b, candidate=c,
                eb=residual(b), ec=residual(c), main=main, unknown=unknown)


def _weighted(values, weights):
    return fsum(x*w for x, w in zip(values, weights, strict=True))


def _raw(data, field, common=False):
    entries = [(row[field], wt) for row, wt in data if row[field] is not None and
               (not common or (row["eb"] is not None and row["ec"] is not None))]
    total = fsum(w for _, w in entries)
    if not entries:
        return dict(n=0, mass=0., bias_m=None, mae_m=None, median_abs_m=None,
                    p90_abs_m=None, max_abs_m=None)
    ordered = sorted((abs(x), w) for x, w in entries)

    def quantile(q):
        # Left inverse of the weighted empirical CDF.
        acc = []
        for x, w in ordered:
            acc.append(w)
            mass = fsum(acc)
            if mass >= q*total or isclose(mass, q*total, rel_tol=1.e-14):
                return x
        return ordered[-1][0]

    return dict(n=len(entries), mass=total,
                bias_m=fsum(x*w for x, w in entries)/total,
                mae_m=fsum(x*w for x, w in ordered)/total,
                median_abs_m=quantile(.5), p90_abs_m=quantile(.9), max_abs_m=ordered[-1][0])


def _summarize(data, cap, penalty):
    if not data:
        return None
    rows, weights = zip(*data)
    states = ("reference", "base", "candidate")
    counts = {name: dict(Counter(r[name].status for r in rows)) for name in states}
    coverage = {name: _weighted((r[name].ok for r in rows), weights) for name in states}
    joint = {}
    for ref_state in (True, False):
        cells = {}
        for label, flags in (("both", (True, True)), ("base_only", (True, False)),
                             ("candidate_only", (False, True)), ("neither", (False, False))):
            hits = [w for r, w in data if r["reference"].ok == ref_state and
                    (r["base"].ok, r["candidate"].ok) == flags]
            cells[label] = dict(n=len(hits), mass=fsum(hits))
        joint["with_ref" if ref_state else "no_ref"] = cells
    raw = dict(base=_raw(data, "eb"), candidate=_raw(data, "ec"),
               common_base=_raw(data, "eb", True), common_candidate=_raw(data, "ec", True))
    raw["common_gain_m"] = (raw["common_base"]["mae_m"]-raw["common_candidate"]["mae_m"]
                            if raw["common_base"]["n"] else None)
    raw["above_cap"] = {field: sum(r[field] is not None and abs(r[field]) > cap for r in rows)
                        for field in ("eb", "ec")}
    report = dict(n=len(rows), statuses=counts, coverage=coverage, joint=joint, raw=raw)
    for target in ("latent", "service"):
        values = {}
        for field in ("base_m", "candidate_m", "gain_m"):
            values[field] = tuple(_weighted((r["main"][target][field][j] for r in rows), weights)
                                  for j in (0, 1))
        report[target] = values
    # Changing the common refusal cost moves both gain endpoints by the same amount.
    slope = coverage["candidate"]-coverage["base"]
    roots = []
    for end in report["service"]["gain_m"]:
        root = penalty-end/slope if abs(slope) > 1.e-14 else None
        if root is not None and isclose(root, cap, rel_tol=1.e-14):
            root = cap
        roots.append(root if root is not None and 0 < root <= cap else None)
    report["penalty_slope"] = slope
    report["penalty_roots_m"] = tuple(roots)
    return report


def _pass_report(rows, cap, penalty, k):
    n = len(rows)
    report = _summarize([(row, 1/n) for row in rows], cap, penalty)
    robust = {}
    for target in ("latent", "service"):
        ends = []
        for j, sign in enumerate((-1, 1)):
            # If the pass allows up to k gross reference errors, the worst subset
            # need not be the same for lower and upper endpoints.
            pairs = [(r["main"][target]["gain_m"][j], r["unknown"][target]["gain_m"][j])
                     for r in rows]
            pairs.sort(key=lambda pair: sign*(pair[1]-pair[0]), reverse=True)
            worst = [new if i < k and sign*(new-old) > 0 else old
                     for i, (old, new) in enumerate(pairs)]
            ends.append(fsum(x*(1/n) for x in worst))
        robust[target] = tuple(ends)
    report["contaminated_gain_m"] = robust
    return report


def _combine(groups, by_pass, cap, penalty, pooled=False):
    if not groups:
        return None
    total = sum(map(len, groups.values()))
    weights = {p: len(rows)/total if pooled else 1/len(groups) for p, rows in groups.items()}
    data = [(r, 1/total if pooled else 1/(len(groups)*len(rows)))
            for rows in groups.values() for r in rows]
    report = _summarize(data, cap, penalty)
    report["contaminated_gain_m"] = {
        t: tuple(fsum(w*by_pass[p]["contaminated_gain_m"][t][j] for p, w in weights.items())
                 for j in (0, 1)) for t in ("latent", "service")}
    return report


def _decompose(groups, cap, cost):
    # Preserve the *unconditional* weights in each stratum contribution.
    # No new contamination budget is assigned within subgroups.
    levels = defaultdict(list)
    for rows in groups.values():
        for r in rows:
            levels[r["stratum"]].append((r, 1/(len(groups)*len(rows))))
    result = {}
    for level, data in levels.items():
        mass = fsum(w for _, w in data)
        conditional = _summarize([(r, w/mass) for r, w in data], cap, cost)
        contribution = {t: tuple(mass*x for x in conditional[t]["gain_m"])
                        for t in ("latent", "service")}
        within = {}
        for p, rows in groups.items():
            selected = [r for r in rows if r["stratum"] == level]
            summary = _summarize([(r, 1/len(selected)) for r in selected], cap, cost)
            within[p] = dict(n=len(selected), summary=summary)
        result[level] = dict(mass=mass, conditional=conditional, by_pass=within,
                             contribution_m=contribution)
    return result


def compare(plan, reference, baseline, candidate, *, cap_m, penalty_m, k_per_pass=0):
    """Pairwise fixed-plan review. Use e007_plan(locked_strata) for E007.

    All three inputs map every planned key to Reading. The plan must be
    independent of method outputs. k_per_pass is an extra, not fitted, budget
    of unbounded reference errors per pass for sensitivity of gain endpoints.
    """
    _parameters(cap_m, penalty_m, k_per_pass)
    cap, cost = float(cap_m), float(penalty_m)
    _require(plan, "empty plan")
    index(plan.items())
    for mapping in (reference, baseline, candidate):
        index(mapping.items())
        _require(set(mapping) == set(plan), "key mismatch; retain failed addresses")
    groups = defaultdict(list)
    ledger = []
    for key in sorted(plan):
        label = plan[key]
        _require(isinstance(label, str) and label.strip() == label and label, "invalid stratum")
        r = _site(key, label, reference[key], baseline[key], candidate[key], cap, cost)
        groups[key[0]].append(r)
        ledger.append(dict(key=key, stratum=label, reference=r["reference"].status,
                           base=r["base"].status, candidate=r["candidate"].status,
                           eb_m=r["eb"], ec_m=r["ec"], bounds=r["main"]))
    by_pass = {p: _pass_report(rows, cap, cost, k_per_pass) for p, rows in groups.items()}
    equal = _combine(groups, by_pass, cap, cost)
    paired = [q["raw"]["common_gain_m"] for q in by_pass.values()]
    equal["strict_common_gain_m"] = None if None in paired else fsum(paired)/len(paired)
    omitted = {p: _combine({g: rows for g, rows in groups.items() if g != p}, by_pass, cap, cost)
               for p in groups}
    return dict(cap_m=cap, penalty_m=cost, k_per_pass=k_per_pass, by_pass=by_pass,
                equal_pass=equal, pooled=_combine(groups, by_pass, cap, cost, pooled=True),
                omit_pass=omitted, strata=_decompose(groups, cap, cost), ledger=ledger)


def horizontal(plan, reference, scenarios, *, cap_m, penalty_m, k_per_pass=0):
    """Evaluate a prelocked finite set of shared rereads, no registration.

    scenarios[name] is (baseline, candidate) under the SAME displacement
    over the full plan. Hold reference fixed. Envelopes include the k budget.
    """
    _require(scenarios, "no shifts supplied")
    reports = {}
    for name, pair in scenarios.items():
        _require(isinstance(name, str) and name.strip(), "invalid shift name")
        b, c = pair
        reports[name] = compare(plan, reference, b, c, cap_m=cap_m, penalty_m=penalty_m,
                                k_per_pass=k_per_pass)
    passes = next(iter(reports.values()))["by_pass"].keys()

    def envelope(items, target):
        bounds_list = [q["contaminated_gain_m"][target] for q in items]
        return min(a for a, _ in bounds_list), max(b for _, b in bounds_list)

    global_gain, separate = {}, {}
    for t in ("latent", "service"):
        global_gain[t] = envelope([r["equal_pass"] for r in reports.values()], t)
        per_pass = [envelope([r["by_pass"][p] for r in reports.values()], t) for p in passes]
        separate[t] = tuple(fsum(x[j] for x in per_pass)/len(per_pass) for j in (0, 1))
    return dict(scenarios=reports, global_gain_m=global_gain, per_pass_gain_m=separate)


def three_way(plan, reference, stereo, regularized, gs, *, cap_m, penalty_m, k_per_pass=0):
    """Matched S, N, G review with a single shared reference and locked denominator.

    Joint status keys are four bits (reference, S, N, G). The 1111 subset is
    reported only to diagnose switching survivor sets across comparisons.
    """
    kwargs = dict(cap_m=cap_m, penalty_m=penalty_m, k_per_pass=k_per_pass)
    comparisons = {
        "G_vs_N": compare(plan, reference, regularized, gs, **kwargs),
        "N_vs_S": compare(plan, reference, stereo, regularized, **kwargs),
        "G_vs_S": compare(plan, reference, stereo, gs, **kwargs),
    }
    sizes = Counter(p for p, i in plan)
    inputs = (reference, stereo, regularized, gs)

    def table(keys):
        cells = {format(i, "04b"): [] for i in range(16)}
        for key in keys:
            bits = "".join("1" if series[key].ok else "0" for series in inputs)
            cells[bits].append(key)
        norm = fsum(1/sizes[key[0]] for key in keys)

        def weight(key):
            return 1/sizes[key[0]]/norm

        joint = {bits: dict(n=len(cell), mass=fsum(weight(k) for k in cell))
                 for bits, cell in cells.items()}
        common, mass = cells["1111"], joint["1111"]["mass"]
        mae = {name: fsum(weight(k)*abs(z[k].value_m-reference[k].value_m) for k in common)/mass
               if common else None for name, z in zip("SNG", inputs[1:], strict=True)}
        return dict(joint=joint, common_mae_m=mae)

    keys = sorted(plan)
    return dict(comparisons=comparisons, equal_pass=table(keys),
                by_pass={p: table([k for k in keys if k[0] == p]) for p in sorted(sizes)})
