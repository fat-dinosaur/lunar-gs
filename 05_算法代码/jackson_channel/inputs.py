"""Checked compact projection of an already signed E014 receipt list."""
from collections import Counter
import hashlib
import json
from math import isfinite, lcm
from typing import NamedTuple


METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint",
           "traditional", "p_direct", "p_gs", "p_inverse")
CONTRASTS = (("common6", "prior", "gs"),)+tuple(
    ("common", b, "p_gs") for b in ("prior", "p_direct", "p_inverse", "gs", "traditional", "stereo"))
ORBITS = (876, 1216, 1911, 2432, 2954, 3475, 3997, 4518, 5388, 5561, 6431, 7474,
          8169, 10079, 10254, 10949)
LAYOUT = "8993a1b60b07f3d43416b4290377d5fa42cf0ece339a438986abb6aa45f81b74"


class Edge(NamedTuple):
    orbit: int
    record: int
    i: int
    j: int
    weight: int
    b: int  # comparator residual in scaled metres
    a: int  # candidate residual


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(rows, refs):
    """No files. Verify all identities and denominators against the public layout hash."""
    require(type(rows) is list and len(rows) == 436 and type(refs) is dict, "expected full E014 inputs")
    require(all(v is None or type(v) is int for v in refs.values()), "relative millimetres or None")
    domains = {"common6": {}, "common": {}}
    inventory, pairs, frames = [], [], set()
    den, unit = 1, 1000
    for row in rows:
        bind = row["binding"]
        pos = bind["position"]
        orbit = pos["orbit"]
        require(tuple(bind["methods"]) == METHODS and bind["diameter_m"] == 5
                and bind["height_unit"] == "m" and type(orbit) is int, "method, D5, units or orbit")
        keys = []
        before = len(frames)
        for spot in row["spots"]:
            key, record, ch = spot["key"], spot["record"], spot["spot"]
            require(type(record) is int and type(ch) is int and 1 <= ch <= 5
                    and key == f"{orbit}/{record}/{ch}" and key not in domains["common"],
                    "inconsistent or duplicate beam")
            keys.append(key)
            frames.add((orbit, record))
            for mask, data in domains.items():
                source = spot[mask]
                values, full = source["disc_m"], source["disc_full"]
                require(type(full) is bool and len(values) == (6 if mask == "common6" else 10),
                        "wrong D5 layout")
                if full:
                    require(row["result"]["status"] == "ok", "prediction on rejected site")
                    for value in values:
                        require(type(value) is int or type(value) is float and isfinite(value),
                                "missing or nonfinite disc value")
                        unit = lcm(unit, value.as_integer_ratio()[1])
                    data[key] = values
                else:
                    require(all(v is None for v in values), "substitution on a missing disc")
                    data[key] = None
            require(domains["common"][key] is None or domains["common6"][key] is not None,
                    "non-nested disc support")
        require(keys == pos["point_keys"] and len(frames)-before == pos["frames"],
                "changed beam or frame list")
        group = []
        for edge in row["same_edges"]:
            a, b, inv = edge["key_a"], edge["key_b"], edge["inv_weight"]
            require(type(inv) is int and inv > 0 and a in keys and b in keys and a < b
                    and a.rsplit("/", 1)[0] == b.rsplit("/", 1)[0], "edge or weight")
            group.append((a, b, inv))
            den = lcm(den, inv)
        require(len(group) == pos["same_edges"], "edge count")
        pairs.extend(group)
        inventory.append((pos["key"], pos["site"], orbit, keys, sorted(group)))
    require(set(refs) == set(domains["common"]) and len(refs) == 3148, "reference key mismatch")
    digest = hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()
    require(digest == LAYOUT and len(frames) == 1015 and len(pairs) == 4202, "changed E014 design")

    def scaled(v):
        n, d = v.as_integer_ratio()
        return n*(unit//d)

    design = Counter()
    observed, stats = {}, {}
    for mask, points in domains.items():
        active = {k: tuple(map(scaled, v)) for k, v in points.items()
                  if v is not None and refs[k] is not None}
        terms, coverage = [], Counter()
        for a, b, inv in pairs:
            orbit, rec, ch = map(int, a.split("/"))
            w = den//inv
            if mask == "common6":
                design[orbit] += w
            if a not in active or b not in active:
                continue
            dy = (refs[b]-refs[a])*(unit//1000)
            r = tuple(zb-za-dy for za, zb in zip(active[a], active[b], strict=True))
            terms.append((orbit, rec, ch-1, int(b.split("/")[-1])-1, w, r))
            coverage[orbit] += w
        mass = sum(coverage.values())
        stats[mask] = dict(evaluated=len(terms), unevaluated=len(pairs)-len(terms),
                           coverage=mass/den, unavailable_mass=(den-mass)/den,
                           coverage_numerator=mass, by_orbit_numerator=[coverage[o] for o in ORBITS])
        observed[mask] = terms
    require(set(design) == set(ORBITS) and all(w*16 == den for w in design.values()), "orbit weights")
    return unit, den, stats, observed


def edges(terms, comparator, candidate):
    b, a = METHODS.index(comparator), METHODS.index(candidate)
    return [Edge(o, f, i, j, w, r[b], r[a]) for o, f, i, j, w, r in terms]
