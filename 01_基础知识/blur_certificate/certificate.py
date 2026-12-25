"""AB02 reproducible interface. Observations and calibration are independent of witnesses."""
from gate import Gate
from optical import num
from scene import read


def exclude(spec, data):
    """Use observations only. No ground profiles or fitted point heights are accepted."""
    return Gate(spec, data).search()


def verify(spec, data, exclusions, witnesses=()):
    """Verify each exclusion and independently re-render optional physical witnesses."""
    gate = Gate(spec, data)
    bands = gate.verify(exclusions)
    heights = []
    for item in witnesses:
        image, z = read(item, spec)
        if [[num(t) for t in view] for view in image] != gate.values:
            raise ValueError("physical witness does not render the observation")
        if not any(num(a) <= z <= num(b) for a, b in bands):
            raise ValueError("contradiction: physical witness outside proved enclosure")
        heights.append(str(z))
    return dict(bands=bands, witness_heights=heights, excluded=len(exclusions),
                status="empty_model" if not bands else "witnessed" if heights else "outer_only")


def decide(report, initial, updated):
    """Pointwise squared gain; never declare a safe update from an empty or unattested model."""
    a, b = num(initial), num(updated)
    if not report["bands"]:
        return dict(status="empty_model", gain_outer=None)
    def gain(z):
        return 2*(b-a)*num(z)+a*a-b*b
    lo, hi = sorted((gain(report["bands"][0][0]), gain(report["bands"][-1][1])))
    feasible = list(map(gain, report["witness_heights"]))
    status = "unresolved"
    if feasible:
        if lo > 0:
            status = "improves"
        elif lo >= 0:
            status = "no_worse"
        elif hi < 0:
            status = "worse"
        elif min(feasible) < 0 < max(feasible):
            status = "reversible"
        elif min(feasible) < 0:
            status = "can_harm"
    return dict(status=status, gain_outer=[str(lo), str(hi)],
                witness_gains=list(map(str, feasible)))


def headroom(spec, data, exclusions, witnesses, initial, updated):
    """Sufficient open margins for the saved contrasts only, one new error source at a time."""
    a, b = num(initial), num(updated)
    exclusions = tuple(exclusions)
    report = verify(spec, data, exclusions, witnesses)
    if decide(report, a, b)["status"] != "improves":
        return None
    gate = Gate(spec, data)
    budget = []
    for r in exclusions:
        k = r["cell"]
        if min(2*(b-a)*z+a*a-b*b for z in gate.limits(k)) > 0:
            continue
        _, _, size, raw, _ = r["test"]
        coeff = num(raw)
        margin = num(r["lower"])-num(r["upper"])
        budget.append((margin/(1+size*coeff), margin/(1+coeff)))
    if not budget:
        return dict(cells=0, note="the height prior suffices")
    return dict(cells=len(budget), brightness_extra_open=str(min(d for d, _ in budget)),
                psf_w1_extra_open=str(min(e for _, e in budget)))
