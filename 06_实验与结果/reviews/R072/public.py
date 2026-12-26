"""Only immutable public inputs, loaded before receipt of any observations."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def compact(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def seal(data):
    return sha((json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2,
                           allow_nan=False) + "\n").encode("utf-8"))


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "7efe2ffbcc5785b95712a94ae094f09c54fae246785adfd22ff5f6f7d707a02f"
PINS = {
    "centers": "592e08df1cb39a1a1a31487e7901b7d8d4d0624aac31e0ff59b6e6bc2b95bfc7",
    "spots": "a244f99296a0fb6f1d729201419d725e36a215158b52bdaa08ebb044e27093cd",
    "edges": "fe33ea86a1cff78953f6080ab89c4e39379ca5eba420d49935c824535f43d414",
}


def _load():
    raw = (ROOT / "06_实验与结果/protocols/E022.json").read_bytes()
    check(sha(raw) == PROTOCOL, "protocol")
    trial = json.loads(raw)
    tables = []
    for name, pin in PINS.items():
        data = (ROOT / "04_月球数据/eimmart_region" / (name + ".csv")).read_bytes()
        check(sha(data) == pin, "public design")
        tables.append(list(csv.DictReader(StringIO(data.decode("ascii")), strict=True)))
    return trial, tables


def _derive(trial, centers, spots, edges):
    # Each parent shares its mass uniformly among its occupied children.
    # Derive the denominator without consuming either stated denominator.
    by_window = {}
    for i, w in enumerate(centers, 1):
        key = w["window"]
        by_window[key] = dict(key=f"{i:03d}", site=key, orbit=int(w["orbit"]),
                              frames=int(w["frames"]), point_keys=[], same_edges=int(w["same"]),
                              lon_E=float(w["lon_e"]), lat_N=float(w["lat_n"]))
    orbits = trial["orbits"]
    check(len(orbits) == 13 and len(by_window) == len(centers) == 364 and
          Counter(w["orbit"] for w in by_window.values()) == dict.fromkeys(orbits, 28), "stations")
    order, locations, frames = [], {}, set()
    for point in spots:
        w, k = point["window"], point["local_id"]
        orbit, frame, slot = map(int, k.split("/"))
        check(k not in locations and orbit == by_window[w]["orbit"] and 1 <= slot <= 5, "spot")
        locations[k] = w
        frames.add((orbit, frame))
        by_window[w]["point_keys"].append(k)
        order.append((w, k))
    check(len(order) == 3374 and len(frames) == 883, "census")
    paths, children, pairs = {}, defaultdict(set), set()
    for e in edges:
        a, b, w = e["a"], e["b"], e["window"]
        pa, pb = [tuple(map(int, k.split("/"))) for k in (a, b)]
        kind = "same" if pa[1] == pb[1] else "cross"
        sector = int(e["bin15"])
        check(locations[a] == locations[b] == w and pa < pb and (a, b) not in pairs
              and kind == e["kind"] and 20 <= float(e["distance_m"]) <= 100 and
              0 <= sector < 12, "directed design")
        pairs.add((a, b))
        path = (kind, pa[0], w, (pa[1], pb[1]), sector, (a, b))
        for i in range(1, 6):
            children[path[:i]].add(path[i])
        paths[path] = int(e["weight_denominator"])
    by_orbit, inventory, counts, weight = defaultdict(list), defaultdict(set), Counter(), Counter()
    for path, stated in paths.items():
        den = 1
        for i in range(1, 6):
            den *= len(children[path[:i]])
        check(den == stated, "hierarchical denominator")
        kind, orbit, site, _, sector, (a, b) = path
        by_orbit[kind, orbit].append((a, b, den))
        if kind == "same":
            inventory[site].add((a, b, sector, den))
        counts[kind, site] += 1
        weight[kind, orbit] += Fraction(1, den)
    for kind, n in (("same", 5648), ("cross", 8179)):
        check(sum(len(by_orbit[kind, o]) for o in orbits) == n and
              all(weight[kind, o] == Fraction(1, 13) for o in orbits), "population")
        for w in centers:
            site = w["window"]
            check(counts[kind, site] == int(w[kind]) and len({k.split("/")[1] for k in
                  by_window[site]["point_keys"]}) == int(w["frames"]), "station census")
    return (tuple(by_window.values()), tuple(order), {w: frozenset(v) for w, v in inventory.items()},
            {k: tuple(v) for k, v in by_orbit.items()})


def _constants():
    trial, tables = _load()
    comparisons = tuple((p["mask"], p["comparator"], p["candidate"]) for p in trial["contrasts"])
    return (tuple(trial["methods"]), tuple(trial["orbits"]), comparisons, *_derive(trial, *tables))


METHODS, ORBITS, PAIRS, POSITIONS, ORDER, INVENTORY, EDGES = _constants()
DOMAINS = {"common6": METHODS[:6], "common": METHODS, "fixed": METHODS}
CAPS = (1, 5, 20)
