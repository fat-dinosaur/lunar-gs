"""公开复核。无地图入口，核对逐边接表、端点、几何秩条件与三种分母。"""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import combinations
import json
import math

from pairs import CONTROLS, GS, METHODS, require
from public_api import ORBITS, sha
from signed_maps import HERE, public


def read(name, audit):
    path = HERE/name
    require(sha(path.read_bytes()) == audit["sha256"][name], name)
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    require(abs(float(x)-y) <= 1.e-11, f"复算不合 {x} {y}")


def check_keys(beams, edges, points, pairs):
    xy = defaultdict(list)
    for b, r in zip(beams, points, strict=True):
        require(r["key"] == b.key and (r["disc_ok"], r["reason"]) ==
                (str(b.disc is not None), b.reason), "束序或资格")
        xy[b.site].append(b.es)
        for k in CONTROLS:
            if b.disc is None:
                require(all(not r[k+"_"+q] for q in ("A", "C", "d", "t", "lower")), "缺束填值")
                continue
            j = METHODS.index(k)
            d = b.disc[GS]-b.disc[j]
            close(r[k+"_d"], d)
            close(r[k+"_C"], abs(d))
            close(r[k+"_t"], b.point[GS]-b.point[j])
            require(float(r[k+"_A"]) >= abs(d) and float(r[k+"_A"])+1e-8 >=
                    float(r[k+"_lower"]) >= abs(d), "幅度或对偶下界")
    distances = [math.dist(x, y) for group in xy.values() for x, y in combinations(group, 2)]
    span = 2*(2.5+1.5*math.sqrt(2))
    require(min(distances) > span, "同站支撑可能重叠")
    print("within_site_pairs", len(distances), "min_distance_m", min(distances), "support_span_m", span)
    by_key = {p["key"]: p for p in points}
    degree, used = Counter(), Counter()
    for i, (e, r) in enumerate(zip(edges, pairs, strict=True), 1):
        a, b = by_key[e.a], by_key[e.b]
        require((r["id"], r["a"], r["b"], int(r["bin15"]), int(r["inv_weight"])) ==
                (f"same_{i:04d}", e.a, e.b, e.bin15, e.inv_weight), "接表键")
        for side, q in (("a", a), ("b", b)):
            require(all(q[k] == r[k] for k in ("site", "orbit", "frame")) and
                    (q["reason"], q["spot"]) == (r["reason_"+side], r["spot_"+side]), "端点不合")
        ok = a["disc_ok"] == b["disc_ok"] == "True"
        require(r["active"] == str(ok), "边资格")
        degree.update((e.a, e.b))
        if not ok:
            require(not any(v for col, v in r.items() if col.split("_")[0] in CONTROLS), "缺边填值")
            continue
        used.update((e.a, e.b))
        for k in CONTROLS:
            def delta(field):
                return float(b[k+"_"+field])-float(a[k+"_"+field])

            def add(field):
                return float(a[k+"_"+field])+float(b[k+"_"+field])

            A, C, D = add("A"), add("C"), abs(delta("d"))
            for name, val in dict(A=A, C=C, D=D, signed=delta("d"), disc_loss=A-C, move_loss=C-D,
                                  D_point=abs(delta("t")), A_lower=add("lower")).items():
                close(r[k+"_"+name], val)
    require(all(int(p["degree"]) == degree[p["key"]] and int(p["active_degree"]) == used[p["key"]]
                for p in points), "度或有效度")


def weight(r):
    return Fraction(1, int(r["inv_weight"]))


def check_totals(pairs, sums):
    use = [r for r in pairs if r["active"] == "True"]
    mass = {str(o): sum(weight(r) for r in use if int(r["orbit"]) == o) for o in ORBITS}
    retained = sum(mass.values())
    expected = {(k, str(o), m) for k in CONTROLS for o in ("all", *ORBITS)
                for m in ("fixed", "conditional", "equal_orbit_conditional")
                if o == "all" or m != "equal_orbit_conditional"}
    for s in sums:
        key, o, m = s["control"], s["orbit"], s["mode"]
        expected.remove((key, o, m))
        original = [r for r in pairs if o == "all" or r["orbit"] == o]
        active = [r for r in original if r["active"] == "True"]
        planned, live = sum(map(weight, original)), sum(map(weight, active))
        require(Fraction(s["planned_mass"]) == planned and Fraction(s["active_mass"]) == live and
                len(original) == int(s["n"]) and len(active) == int(s["usable"]) and
                bool(s["full_cap_m"]) == (live == planned), "分母")
        close(s["coverage"], float(live/planned))
        for name in ("A", "C", "D", "disc_loss", "move_loss", "D_point", "A_lower"):
            parts = []
            for r in active:
                denom = {"fixed": 1, "conditional": live,
                         "equal_orbit_conditional": len(ORBITS)*mass[r["orbit"]]}[m]
                parts.append(float(weight(r)/denom)*float(r[key+"_"+name]))
            close(s[name], math.fsum(parts))
    require(not expected, "缺汇总层")
    for k in CONTROLS:
        for sign in (1, -1, 0):
            vals = []
            for r in use:
                diff = float(r[k+"_disc_loss"])-float(r[k+"_move_loss"])
                if (1 if diff > 1e-8 else -1 if diff < -1e-8 else 0) == sign:
                    vals.append((weight(r), diff))
            w = sum(x for x, _ in vals)
            amount = math.fsum(float(x/retained)*d for x, d in vals)
            print(k, sign, "edges", len(vals), "share", float(w/retained), "contribution_m", amount)


if __name__ == "__main__":
    _, beams, edges, identity = public()
    audit = json.loads((HERE/"audit.json").read_bytes())
    require(all(audit[k] == v for k, v in identity.items() if not k.startswith("max_")), "公开索引")
    points, pairs, sums = [read(name+".csv", audit) for name in ("endpoints", "edges", "totals")]
    check_keys(beams, edges, points, pairs)
    check_totals(pairs, sums)
    print("OK", len(points), len(pairs), len(sums))
