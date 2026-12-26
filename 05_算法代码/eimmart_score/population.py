"""E020 score inputs. Only the three public horizontal tables are read from disk."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGION = ROOT/"04_月球数据"/"eimmart_region"
PINS = {
    "centers": "592e08df1cb39a1a1a31487e7901b7d8d4d0624aac31e0ff59b6e6bc2b95bfc7",
    "spots": "a244f99296a0fb6f1d729201419d725e36a215158b52bdaa08ebb044e27093cd",
    "edges": "fe33ea86a1cff78953f6080ab89c4e39379ca5eba420d49935c824535f43d414",
}
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint",
           "traditional", "p_direct", "p_gs", "p_inverse")
ORBITS = (1168, 1863, 2038, 3081, 4124, 4992, 6730, 7601, 7773, 8296, 8468, 8991, 9686)
DOMAINS = ("common6", "common", "fixed")
SIZES = dict(common6=6, common=10, fixed=10)
READOUTS = ("disc", "point")
CATEGORIES = ("same", "cross")
CAPS = (1, 5, 20)
PRIMARY = ("common6", "prior", "gs")
SECONDARY = tuple(("common", m, "p_gs") for m in
                  ("prior", "p_direct", "p_inverse", "gs", "traditional", "stereo"))
ADDITIONAL = (("common", "traditional", "gs"), ("common", "prior", "traditional"),
              ("common", "traditional", "stereo"))
PAIRINGS = (PRIMARY, *SECONDARY, *ADDITIONAL)
PIDS = ("M1098408548RC", "M1098422839RC")
N = len(ORBITS)


def require(test, why):
    if not test:
        raise ValueError(why)


def protocol_fields():
    """Required scoring subset only. Caller owns E020.json and authorization."""
    return dict(id="E020", location="EIMMARTA", methods=list(METHODS), orbits=list(ORBITS),
                required_orbits=N, sites=364, frames=883, beams=3374, same=5648, cross=8179,
                minimum_coverage=.5, gain_gt_m=.01, leave_one_gt_m=0, cap_m=list(CAPS),
                nominal_disk_m=5, pressure_radius_m=[3, 6], channel_m=[.5, 1],
                grid=[129, 129], step_m=1.5, independent=False,
                contrasts=[dict(mask=d, comparator=b, candidate=a) for d, b, a in PAIRINGS])


def validate_protocol(spec):
    def matches(a, b):
        if type(b) is list:
            return type(a) is list and len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
        if type(b) is dict:
            return type(a) is dict and a.keys() == b.keys() and all(matches(a[k], v) for k, v in b.items())
        return a == b and (type(a) is type(b) or {type(a), type(b)} == {int, float})

    require(type(spec) is dict, "E020 protocol object required")
    for k, v in protocol_fields().items():
        require(matches(spec.get(k), v), "wrong protocol "+k)
    return True


@dataclass(frozen=True, slots=True)
class Edge:
    kind: str
    window: str
    a: str
    b: str
    denominator: int
    orbit: int
    bin15: int

    @property
    def weight(self):
        return Fraction(1, self.denominator)


def _read(name):
    blob = (REGION/(name+".csv")).read_bytes()
    require(sha256(blob).hexdigest() == PINS[name], "changed public design "+name)
    return list(csv.DictReader(StringIO(blob.decode("ascii")), strict=True))


def design():
    centers = _read("centers")
    order = [(s["window"], s["local_id"]) for s in _read("spots")]
    by_site = {c["window"]: int(c["orbit"]) for c in centers}
    require(len(centers) == len(by_site) == 364 and
            Counter(by_site.values()) == {o: 28 for o in ORBITS}, "site population")
    blocks = defaultdict(list)
    keys = {}
    frames = set()
    for w, k in order:
        o, seq, slot = map(int, k.split("/"))
        require(k not in keys and w in by_site and o == by_site[w] and 1 <= slot <= 5, "point")
        keys[k] = w
        frames.add((o, seq))
        blocks[w].append(k)
    require(len(keys) == 3374 and len(frames) == 883 and list(blocks) == list(by_site), "layout")
    totals, seen, counts, edges = Counter(), set(), Counter(), []
    for r in _read("edges"):
        w, a, b, kind = (r[k] for k in ("window", "a", "b", "kind"))
        u, v = [tuple(map(int, k.split("/"))) for k in (a, b)]
        require(u < v and (a, b) not in seen and keys[a] == keys[b] == w and
                kind == ("same" if u[:2] == v[:2] else "cross"), "wrong directed pair")
        seen.add((a, b))
        e = Edge(kind, w, a, b, int(r["weight_denominator"]), by_site[w], int(r["bin15"]))
        require(e.denominator > 0 and 0 <= e.bin15 < 12, "edge")
        totals[kind, e.orbit] += e.weight
        counts[kind] += 1
        edges.append(e)
    require(counts == {"same": 5648, "cross": 8179} and len(totals) == 2*N and
            set(totals.values()) == {Fraction(1, N)}, "denominators")
    return centers, order, dict(blocks), edges


def _number(v):
    return type(v) is float and isfinite(v) or type(v) is int and abs(v) <= 2**53


def _point(s, w, ok):
    k = s["key"]
    _, seq, slot = map(int, k.split("/"))
    require(type(s["record"]) is int and type(s["spot"]) is int and
            (s["record"], s["spot"]) == (seq, slot), "wrong frame or channel "+w)
    for d in DOMAINS:
        x = s[d]
        for field in READOUTS:
            valid, v = x[field+"_full"], x[field+"_m"]
            require(type(valid) is bool and type(v) is list and len(v) == SIZES[d] and
                    all(_number(y) if valid else y is None for y in v), "bad readout "+d)
        require(x["disc_full"] <= x["point_full"] <= ok, "unsupported point/disc "+w)
        if "reason" in x:
            require(type(x["reason"]) is str and (x["reason"] == "") == x["disc_full"], "reason")
    for field in READOUTS:
        core, ten, fixed = (s[d][field+"_full"] for d in DOMAINS)
        require(ten <= core <= fixed, "non-nested support "+k)


def _observations(rows):
    centers, order, blocks, edges = design()
    require(type(rows) is list and len(rows) == len(centers), "expected all 364 stations")
    beams, same = {}, defaultdict(set)
    for e in edges:
        if e.kind == "same":
            same[e.window].add((e.a, e.b, e.denominator, e.bin15))
    for i, (c, r) in enumerate(zip(centers, rows, strict=True), 1):
        w = c["window"]
        binding = r["binding"]
        p = binding["position"]
        require(type(r) is dict and binding["methods"] == list(METHODS)
                and p["key"] == f"{i:03}" and p["site"] == w and type(p["orbit"]) is int
                and p["orbit"] == int(c["orbit"]) and type(p["frames"]) is int
                and p["frames"] == int(c["frames"]) and p["point_keys"] == blocks[w]
                and type(p["same_edges"]) is int and p["same_edges"] == len(same[w]), "station "+w)
        for name, value in (("pids", list(PIDS)), ("diameter_m", 5), ("shape", [129, 129]),
                            ("step_m", 1.5), ("masks", ["common", "fixed", "common6"])):
            require(binding.get(name, value) == value, "unexpected "+name)
        status = r["result"]["status"]
        require(type(status) is str and status and type(r["spots"]) is list and
                [s["key"] for s in r["spots"]] == blocks[w], "station order/status")
        for s in r["spots"]:
            _point(s, w, status == "ok")
            beams[s["key"]] = s
        actual = set()
        require(type(r["same_edges"]) is list and len(r["same_edges"]) == len(same[w]), "edges "+w)
        for e in r["same_edges"]:
            require(type(e["inv_weight"]) is int and type(e["bin15"]) is int, "edge metadata")
            actual.add((e["key_a"], e["key_b"], e["inv_weight"], e["bin15"]))
        require(actual == same[w], "incorrect same-frame edge "+w)
    eligible = {k: beams[k]["fixed"]["point_full"] for w, k in order}
    return beams, eligible, order, edges


def observations(rows):
    """Validate already authenticated score fields. No authority to accept a seal."""
    try:
        return _observations(rows)
    except (TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError("malformed E020 rows") from exc


def references(order, eligible, records):
    """Validate per-window relative integers in the original spot order."""
    require(type(records) is list and type(eligible) is dict and
            len(records) == len(order) == len(eligible) == 3374, "incomplete records")
    refs, limits, counts = {}, {}, Counter()
    for (w, k), r in zip(order, records, strict=True):
        require(type(r) is dict and set(r) == {"window", "local_id", "relative_mm", "reason"}
                and (r["window"], r["local_id"]) == (w, k) and k not in refs
                and type(eligible.get(k)) is bool, "reference identity")
        n, why = r["relative_mm"], r["reason"]
        if not eligible[k]:
            require(n is None and why == "prediction_missing", "ineligible reference")
        elif n is None:
            require(why in ("radius_missing", "radius_nonpositive"), "reason code")
        else:
            require(type(n) is int and why == "", "expected integer millimeters")
            if w not in limits:
                require(n == 0, "window origin")
            low, high = limits.get(w, (0, 0))
            limits[w] = min(n, low), max(n, high)
            require(limits[w][1]-limits[w][0] <= 2**31-2, "impossible relative span")
        counts[why or "valid"] += 1
        refs[k] = n
    return refs, dict(counts)
