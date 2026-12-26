"""Second settlement: exact credits against a uniform 5 m charge on signed same-frame edges."""
from fractions import Fraction as F

from .population import METHODS, ORBITS, PAIRINGS, require


def _domain(rows, records, mask):
    # Use the receipts' own directed edge lists, already checked against the CSV.
    # Unlike the main scorer, no scaled lattice, edge state or price array is shared.
    names = METHODS[:6] if mask == "common6" else METHODS
    labels = {r["local_id"]: r["relative_mm"] for r in records}
    credit = {name: dict.fromkeys(ORBITS, F()) for name in names}
    available = dict.fromkeys(ORBITS, F())
    n, p, predicted = 0, 0, F()
    for r in rows:
        orbit = r["binding"]["position"]["orbit"]
        by = {s["key"]: s[mask]["disc_m"] for s in r["spots"] if s[mask]["disc_full"]}
        for edge in r["same_edges"]:
            a, b = edge["key_a"], edge["key_b"]
            if a not in by or b not in by:
                continue
            weight = F(1, edge["inv_weight"])
            p += 1
            predicted += weight
            if labels[a] is None or labels[b] is None:
                continue
            n += 1
            available[orbit] += weight
            reference = F(labels[b]-labels[a], 1000)
            for name, x, y in zip(names, by[a], by[b], strict=True):
                error = abs(F(y)-F(x)-reference)
                if error < 5:
                    credit[name][orbit] += weight*(5-error)
    return available, credit, predicted, p, n


def _check_pair(out, available, before, after):
    values = {o: after[o]-before[o] for o in ORBITS}
    gain, mass = sum(values.values()), sum(available.values())
    omit = [sum(v for o, v in values.items() if o != i)*F(13, 12) for i in ORBITS]
    enough = mass >= F(1, 2) and all(available.values())
    decision = dict(passes=enough and gain > F(1, 100) and all(x > 0 for x in omit),
                    reverse_passes=enough and gain < F(-1, 100) and all(x < 0 for x in omit))
    expected = dict(net_m=str(gain), coverage=str(mass), orbits=sum(bool(x) for x in available.values()),
                    orbit_gain_m=[str(13*x) for x in values.values()],
                    orbit_coverage=[str(13*x) for x in available.values()],
                    leave_one_m=list(map(str, omit)), leave_one_min_m=str(min(omit)),
                    leave_one_max_m=str(max(omit)), potential_low_m=str(gain-5*(1-mass)),
                    potential_high_m=str(gain+5*(1-mass)), **decision)
    require(all(out["exact"][k] == v for k, v in expected.items())
            and all(out[k] == v for k, v in decision.items()), "strict rational disagreement")
    fp = out["binary64"]
    return dict(net_error_m=float(F(fp["net_m"])-gain),
                changed=[k for k in decision if decision[k] != fp[k]],
                passes=fp["passes"], reverse_passes=fp["reverse_passes"])


def verify_exact(rows, records, summary):
    """Require independent agreement of all ten same-frame D5 gates and both joint decisions."""
    comparisons = {}
    for domain in ("common6", "common"):
        info = summary["groups"]["same_disc"][domain]
        available, credit, predicted, p, n = _domain(rows, records, domain)
        require(info["available"] == n and info["predicted"] == p and
                info["exact"]["prediction_mass"] == str(predicted) and
                info["exact"]["available_mass"] == str(sum(available.values())) and
                info["exact"]["service5"] == {k: str(5-sum(v.values())) for k, v in credit.items()},
                "independent domain or risk mismatch")
        for mask, before, after in PAIRINGS:
            if domain != mask:
                continue
            key = before+"_vs_"+after
            comparisons[key] = _check_pair(info["pairs"][key]["5"], available, credit[before], credit[after])
    same = summary["groups"]["same_disc"]
    p = same["common"]["pairs"]
    secondary = {n: v["5"]["passes"] for n, v in p.items() if n.endswith("_vs_p_gs")}
    traditional = {key: p[key]["5"][field] for key, field in (
        ("traditional_vs_gs", "reverse_passes"), ("prior_vs_traditional", "passes"),
        ("traditional_vs_stereo", "reverse_passes"), ("traditional_vs_p_gs", "reverse_passes"))}
    require(len(secondary) == 6 and len(comparisons) == 10
            and summary["primary"] == same["common6"]["pairs"]["prior_vs_gs"]["5"],
            "wrong primary or pair count")
    for field, wanted in (("secondary", secondary), ("traditional", traditional)):
        obj = summary[field]
        require(obj["flags"] == wanted and obj["all_pass"] == (obj["extension"] and all(wanted.values())),
                "joint decision disagreement")
    return comparisons
