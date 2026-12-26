"""Independent orbit ledgers. Fractions are constructed before endpoint subtraction."""
from collections import defaultdict
from fractions import Fraction as Q
from math import fsum, sqrt

from .public import CAPS, DOMAINS, EDGES, ORBITS, PAIRS, check

N = len(ORBITS)


def _render(obj, scalar=float):
    if isinstance(obj, dict):
        return {k: _render(v, scalar) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_render(v, scalar) for v in obj]
    return scalar(obj) if type(obj) is Q else obj


def decision(gains, covers):
    """Each input is an orbit-normalized value, including all original missing weight."""
    check(len(gains) == len(covers) == N, "orbit count")
    total = sum(gains)
    coverage = sum(covers) / N
    leave = [(total - x) / (N - 1) for x in gains]
    ready = coverage >= Q(1, 2) and min(covers) > 0
    return dict(coverage=coverage, net_m=total / N, orbits=sum(v > 0 for v in covers),
                orbit_gain_m=gains, orbit_coverage=covers, leave_one_m=leave,
                leave_one_min_m=min(leave), leave_one_max_m=max(leave),
                passes=ready and 100*total > N and min(leave) > 0,
                reverse_passes=ready and 100*total < -N and max(leave) < 0)


class Bucket:
    """All edges of one denominator in one orbit. Costs include non-service."""
    def __init__(self, size, pairs):
        self.all = self.pred = self.valid = 0
        # signed, absolute, squared and the three capped costs
        self.method = [[0]*6 for _ in range(size)]
        # prediction change, then positive and negative contributions per cap
        self.changes = [[0]*7 for _ in pairs]

    def add(self, err, caps, pairs):
        self.valid += 1
        charges = []
        for row, x in zip(self.method, err, strict=True):
            y = abs(x)
            row[0] += x
            row[1] += y
            row[2] += x*x
            c = tuple(min(y, cap) for cap in caps)
            charges.append(c)
            for i, fee in enumerate(c):
                row[3+i] += fee
        for row, (a, b) in zip(self.changes, pairs, strict=True):
            row[0] += abs(err[a] - err[b])
            for i in range(3):
                delta = charges[a][i] - charges[b][i]
                row[1 + 2*i + (delta < 0)] += delta


class Ledger:
    """Fold distinct equal-weight buckets by exact weight. No global integer grid."""
    def __init__(self, size, pairs):
        self.counts = [0]*3
        self.mass = [Q()]*3
        self.method = [[Q()]*6 for _ in range(size)]
        self.changes = [[Q()]*7 for _ in pairs]

    def take(self, bucket, den, unit):
        for i, n in enumerate((bucket.all, bucket.pred, bucket.valid)):
            self.counts[i] += n
            self.mass[i] += Q(n, den)
        for out, src in zip(self.method, bucket.method, strict=True):
            for i, v in enumerate(src):
                out[i] += Q(v, den*unit*(unit if i == 2 else 1))
            for i, cap in enumerate(CAPS):
                out[i+3] += Q(cap * (bucket.all - bucket.valid), den)
        for out, src in zip(self.changes, bucket.changes, strict=True):
            for i, v in enumerate(src):
                out[i] += Q(v, den*unit)

    def details(self, names):
        mass, pred, known = self.mass
        original, predicted, available = self.counts
        stats = dict(original=original, predicted=predicted, available=available,
                     original_mass=mass, prediction_mass=pred, available_mass=known,
                     rejection=1-pred/mass, coverage=known/mass, identified=mass == known)
        result = {}
        for name, values in zip(names, self.method, strict=True):
            bias, absolute, square, *fees = values
            row = dict(bias_m=bias/known if known else None, mae_m=absolute/known if known else None,
                       rmse_m=sqrt(square/known) if known else None)
            for cap, fee in zip(CAPS, fees, strict=True):
                row[f"observed{cap}"] = (fee - cap*(mass-known))/mass
                row[f"service{cap}"] = fee/mass
            result[name] = row
        return stats, result


def _orbit(edges, raw, corrected, refs, names, pairs, total):
    # Correct the endpoint in millimeters before differencing. Each orbit uses
    # only its own dyadic denominator. No rounded decimal or reference float.
    power = max((v.denominator for k in {k for a, b, _ in edges for k in (a, b)}
                 if k in corrected for v in corrected[k]), default=1)
    unit = power * 1000
    caps = [c*unit for c in CAPS]
    account = Ledger(len(names), pairs)
    groups = defaultdict(lambda: Bucket(len(names), pairs))
    terms = [[[] for _ in CAPS] for _ in pairs]
    max_delta = 0.
    local = {}
    for a, b, den in edges:
        group = groups[den]
        group.all += 1
        if a not in raw or b not in raw:
            continue
        group.pred += 1
        if a not in corrected or b not in corrected:
            continue
        for k in (a, b):
            if k not in local:
                local[k] = [v.numerator*(power//v.denominator) for v in corrected[k]]
        diff = [t-s for s, t in zip(local[a], local[b], strict=True)]
        group.add(diff, caps, pairs)
        # Diagnostic binary64 path is deliberately separate.
        offset = (refs[b]-refs[a])*.001
        fp = [(float(t)-float(s))-offset for s, t in zip(raw[a], raw[b], strict=True)]
        max_delta = max(max_delta, *(abs(x/unit-y) for x, y in zip(diff, fp, strict=True)))
        for dest, (i, j) in zip(terms, pairs, strict=True):
            for series, cap in zip(dest, CAPS, strict=True):
                series.append((min(cap, abs(fp[i])) - min(cap, abs(fp[j]))) / den)
    for den, bucket in groups.items():
        for ledger in (account, total):
            ledger.take(bucket, den, unit)
    check(account.mass[0] == Q(1, N), "incomplete orbit")
    return account, [[fsum(t) for t in c] for c in terms], max_delta


def _binary(totals, exact, cap, audit):
    fp = fsum(totals)
    err = float(abs(Q(fp) - exact["net_m"]))
    record = dict(net_m=fp, abs_delta_m=err)
    audit["comparisons"] += 1
    audit["max_abs_delta_m"] = max(audit["max_abs_delta_m"], err)
    if cap == 5:
        kept = [fsum(x for j, x in enumerate(totals) if j != i)*N/(N-1) for i in range(N)]
        ready = exact["coverage"] >= Q(1, 2) and exact["orbits"] == N
        pos = ready and fp > .01 and min(kept) > 0
        neg = ready and fp < -.01 and max(kept) < 0
        differs = (pos, neg) != (exact["passes"], exact["reverse_passes"])
        audit["decision_differences"] += int(differs)
        record.update(passes=pos, reverse_passes=neg, decision_differs=differs)
    return record


def _contrasts(total, accounts, sums, names, pairs, audit):
    out = {}
    known = total.mass[2]
    for h, (a, b) in enumerate(pairs):
        name = names[a] + "_vs_" + names[b]
        record = out[name] = {}
        effects = total.changes[h]
        for i, cap in enumerate(CAPS):
            pos, neg = effects[1+2*i:3+2*i]
            size = pos-neg
            net = pos+neg
            check(net == total.method[a][i+3]-total.method[b][i+3], "cost identity")
            missing = (1-known)*cap
            exact = dict(net_m=net, positive_m=pos, negative_m=neg,
                         absolute_contribution_m=size, conditional_absolute_m=size/known if known else None,
                         conditional_raw_m=(total.method[a][1]-total.method[b][1])/known if known else None,
                         conditional_prediction_difference_m=effects[0]/known if known else None,
                         cancellation=1-abs(net)/size if size else None,
                         potential_low_m=net-missing, potential_high_m=net+missing)
            if cap == 5:
                gains = [(v.method[a][4]-v.method[b][4])/v.mass[0] for v in accounts]
                coverage = [v.mass[2]/v.mass[0] for v in accounts]
                gate = decision(gains, coverage)
                check(gate["net_m"] == net and gate["coverage"] == known, "orbit identity")
                exact.update(gate)
            fp = _binary([s[h][i] for s in sums], exact, cap, audit)
            record[str(cap)] = dict(**_render(exact), exact=_render(exact, str), binary64=fp)
    return out


def _domain(spots, refs, kind, field, mask, names, audit):
    raw = {k: s[mask][field+"_m"] for k, s in spots.items() if s[mask][field+"_full"]}
    corrected = {k: [Q(v)*1000 - refs[k] for v in vv] for k, vv in raw.items() if refs[k] is not None}
    pairs = [(names.index(a), names.index(b)) for d, a, b in PAIRS if mask == d]
    total = Ledger(len(names), pairs)
    accounts, sums, strata = [], [], {}
    for orbit in ORBITS:
        account, parts, diff = _orbit(EDGES[kind, orbit], raw, corrected, refs, names, pairs, total)
        audit["max_edge_residual_delta_m"] = max(audit["max_edge_residual_delta_m"], diff)
        accounts.append(account)
        sums.append(parts)
        strata[orbit] = account.details(names)
    check(total.mass[0] == 1, "original mass")
    stats, methods = total.details(names)
    exact = dict(**_render(stats, str), service5={m: str(v["service5"]) for m, v in methods.items()})
    results = _contrasts(total, accounts, sums, names, pairs, audit)
    return dict(**_render(stats), methods=_render(methods), pairs=results, exact=exact), strata, stats


def _drop(six, ten):
    return {k: float(six[k] - ten[k]) if k.endswith("_mass") else six[k] - ten[k]
            for k in ("predicted", "available", "available_mass")} | {
                "predicted_mass": float(six["prediction_mass"] - ten["prediction_mass"])}


def recount_costs(spots, refs):
    groups, strata = {}, []
    audit = dict(comparisons=0, max_abs_delta_m=0., max_edge_residual_delta_m=0.,
                 decision_differences=0, strict_pairs=10)
    for kind in ("same", "cross"):
        for field in ("disc", "point"):
            group = groups[kind + "_" + field] = {}
            detail, stats = {}, {}
            for mask, names in DOMAINS.items():
                group[mask], detail[mask], stats[mask] = _domain(
                    spots, refs, kind, field, mask, names, audit)
            group["loss_to_common"] = _drop(stats["common6"], stats["common"])
            for orbit in ORBITS:
                lost = _drop(detail["common6"][orbit][0], detail["common"][orbit][0])
                for mask in DOMAINS:
                    counts, prices = detail[mask][orbit]
                    for method, amounts in prices.items():
                        strata.append(dict(kind=kind, readout=field, orbit=orbit, mask=mask, method=method,
                                           **_render(counts), **_render(amounts),
                                           predicted_loss=lost["predicted"],
                                           predicted_drop_mass=lost["predicted_mass"],
                                           available_loss=lost["available"],
                                           available_drop_mass=lost["available_mass"]))
    check(len(strata) == 1352 and audit["comparisons"] == 120, "account count")
    return groups, strata, audit
