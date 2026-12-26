"""Optional post-hoc primal search. Exact integer difference constraints on an affine terrain.
Only candidate generation is restricted. No affine assumption enters the outer LP.
"""
import csv
from fractions import Fraction as F
import io
import json
from math import lcm
import sys
from time import perf_counter

from api import Functional, replay
from capacity import strengthened
from check import HERE, verify, pack, unpack
from model import physical_check, require, dot


def potential(n, arcs):
    """Super-source of distance 0 to every node, integer Bellman-Ford."""
    unit = lcm(*(v.denominator for _, _, v in arcs))
    costs = [(i, j, int(v*unit)) for i, j, v in arcs]
    d = [0]*n
    for _ in range(n):
        changed = False
        for i, j, penalty in costs:
            if d[j] > d[i]+penalty:
                d[j] = d[i]+penalty
                changed = True
        if not changed:
            return [F(v, unit) for v in d]
    return None


def affine_point(m, h, p, translations):
    L = m.case.L
    require(abs(p) <= L and len(translations) == len(m.case.views), "affine parameters")
    t = {i: translations[k] for k, path in enumerate(m.routes) for i in path}
    xs = [(u+s*h-t.get(i, 0))/(1-s*p) for i, (u, s, _) in enumerate(m.events)]
    nodes = sorted(set(xs))
    number = {x: i for i, x in enumerate(nodes)}
    arcs = []
    for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
        arcs.extend(((i, i+1, b-a), (i+1, i, F())))
    for r, view in zip(m.routes, m.case.views):
        jac = 1-view.slope*p
        for i, j, (lo, hi) in zip(r, r[1:], view.mass):
            a, b = number[xs[i]], number[xs[j]]
            arcs.extend(((a, b, hi/jac), (b, a, -lo/jac)))
    light = potential(len(nodes), arcs)
    if light is None:
        return None
    f = F(1) if L == 0 else (1+p/L)/2
    out = [h, *translations]
    for x in xs:
        a = light[number[x]]-light[number[0]]
        out.extend((f*a, (1-f)*a, f*(x-a), (1-f)*(x-a)))
    physical_check(m, out)
    return tuple(out)


def augment(inst, queries, cert):
    """Return an augmented proof, retaining every original outer certificate."""
    status = verify(strengthened(inst), cert["anchor"])
    if status["status"] == "empty":
        return cert, 0, 0
    lo, hi = status["bounds"]["anchor"]
    m = Functional(strengthened(inst, (lo, hi)), queries)
    probes = {}
    attempts = accepted = 0
    for h in dict.fromkeys(((lo+hi)/2, lo, hi, (3*lo+hi)/4, (lo+3*hi)/4)):
        for p in dict.fromkeys((F(), -inst.L, inst.L)):
            for frac in (F(1, 2), F(0), F(1)):
                shifts = [a+frac*(b-a) for a, b in (v.shift for v in inst.views)]
                key = h, p, tuple(shifts)
                if key in probes:
                    continue
                attempts += 1
                w = affine_point(m, h, p, shifts)
                probes[key] = w
                if w is not None:
                    accepted += 1
    all_points = {dot(m.objective(), w): w for w in probes.values() if w is not None}
    objective = dict(cert["objective"])
    for point in objective["witnesses"]:
        x = tuple(map(F, point))
        all_points[dot(m.objective(), x)] = x
    keys = sorted(all_points)
    if len(keys) > 2:
        keys = [keys[0], keys[-1]]
    objective["witnesses"] = [list(map(str, all_points[k])) for k in keys]
    return dict(anchor=cert["anchor"], objective=objective), attempts, accepted


def trial(create):
    from decide import items
    original = json.loads((HERE/"decisions.json").read_bytes())
    updated, rows, times = {}, [], []
    for name, case, qs in items():
        cert = unpack(original[name])
        before = replay(case, qs, cert)
        t = perf_counter()
        extended, n, found = augment(case, qs, cert)
        elapsed = perf_counter()-t
        # Only store the new witness list. Restoring it cannot alter the bound.
        updated[name] = pack(extended.get("objective", {}).get("witnesses", []))
        if "objective" in cert:
            cert["objective"]["witnesses"] = unpack(updated[name])
        after = replay(case, qs, cert)
        require(before.get("risk_outer") == after.get("risk_outer"), "outer changed")
        rows.append((name, n, found, before["action"], after["action"], *after.get("attained", ("", ""))))
        times.append((name, round(elapsed, 6)))
        print(*rows[-1])
    def data(header, body):
        f = io.StringIO()
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(body)
        return f.getvalue().encode()
    files = {"affine.json": (json.dumps(updated, indent=2, sort_keys=True)+"\n").encode(),
             "affine.csv": data("example tested feasible previous updated witness_low_m2 witness_high_m2", rows)}
    if create:
        files["affine_time.csv"] = data("example augment_s", times)
    for name, blob in files.items():
        if create:
            with (HERE/name).open("xb") as f:
                f.write(blob)
        else:
            require((HERE/name).read_bytes() == blob, name)


if __name__ == "__main__":
    trial(sys.argv[1:] == ["--create"])
