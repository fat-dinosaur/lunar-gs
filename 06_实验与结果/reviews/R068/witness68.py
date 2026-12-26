"""Forward validation of published integer differences. No optimization or file inputs elsewhere."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
import json
import numpy as np

from audit68 import (REP, HERE, LEVELS, read_csv, data, sha, dump, ticks, infer,
                     movement, check, measures, worst, member, T)
from geometry68 import X, Y
from contacts68 import contact
from inverse68 import matrix
from paired_relief import _components
from paired_relief.sensor import observe


def patch(base, runs):
    v = base.ravel().copy()
    stop = 0
    for pos, count, val in runs:
        check(all(type(q) is int for q in (pos, count, val)) and
              stop <= pos < pos+count <= len(v), "replacement range")
        v[pos:pos+count] = val
        stop = pos+count
    return v.reshape(base.shape)


def soft_direct(f, x, y):
    # Do not reuse the optimization graph. Directly check every edge, orbit and support.
    h = f.reshape(33, 33)
    d = np.maximum(abs(X-x), abs(Y-y))
    check(f.min() >= 0 and not f[d >= 13].any(), "support")
    for a, c in ((h, x), (h.T, y)):
        step = np.diff(a, axis=1)
        check(abs(step) <= 56, "slope")
        check((step[:, :c] >= -16).all() and (step[:, c:] <= 16).all(), "trend")
    part = h[y-12:y+13, x-12:x+13]
    orbit = np.stack([a for k in range(4) for a in (np.rot90(part, k), np.rot90(part, k).T)])
    radius = np.max(abs(np.indices(part.shape)-12), axis=0)
    check(np.ptp(orbit, axis=0) <= 4*np.clip(36-4*radius, 8, 24), "D4")


def replay(scene, base, witness, z, worlds, v, u, details):
    plane, relief, mats, shifts, noise, meta = base
    sign = -1 if scene["level"].endswith("pit") else 1
    key = sign, *meta["center_xy"]
    h = plane+sign*relief
    h[:, 8:41] = patch(h[:, 8:41], witness["h64"])
    radiance = patch(mats[1], witness["light"])
    eps = patch(noise, witness["noise"])
    codes, _ = observe(h, radiance, shifts, eps)
    check(codes == scene["codes"], "sensor")
    for y in range(33):
        raw = (matrix(h[y], shifts)@radiance[y]).reshape(2, 33)
        calc = np.clip((raw+2048*eps[:, y]+8192)//16384, 0, 4096)
        check(calc == scene["codes"][:, y], "independent forward code")
    r = h[:, 8:41].ravel()*4-z
    soft_direct(sign*r, *key[1:])
    for choices in worlds.values():
        check(any(b.key == key and member(sign*r, b.x, b.y, b.a, b.c) for b in choices),
              "missing alternative")
    delta = (shifts[1]-shifts[0])*2
    check((details["low"] <= r+delta) & (r+delta <= details["high"]), "alternative shift")
    def ratio(action, choices):
        stats = measures(action, z, r, key, worst(action, choices)[0])
        return F(stats["recovery_num"], stats["recovery_den"])
    return dict(alt=ratio(v, worlds["box"]), alt_shift_action=ratio(u, worlds["shift"]),
                changed_cells=int(np.count_nonzero(h-plane-sign*relief)),
                changed_material=int(np.count_nonzero(mats[1]-radiance)),
                changed_noise=int(np.count_nonzero(noise-eps)))


def run():
    scenes, _ = data()
    master = bytes.fromhex(json.loads((REP/"reveal.json").read_bytes())["seed_hex"])
    examples = json.loads((HERE/"alternatives.json").read_bytes())
    gap = {int(r["group"]) for r in read_csv(HERE/"groups.csv") if r["actual"] > r["box"]}
    rows, proofs, solved = [], {}, set()
    for row in read_csv(HERE/"scenes.csv"):
        g, case, level = int(row["group"]), row["case"], row["level"]
        scene = scenes[g, level]
        z = ticks(scene["initial_m"])
        details = {}
        worlds, _ = infer(scene["codes"], z, details=details)
        v = movement(z, worlds["box"])
        u = movement(z, worlds["shift"])
        fixed = worst(v, worlds["shift"])[0]
        old = worst(v, worlds["box"])[0]
        check((old, fixed, worst(u, worlds["shift"])[0]) ==
              tuple(F(row[k]) for k in ("box", "shift_fixed", "shift")), "replay")
        check(sha(v.astype("<i2").tobytes()) == row["action_sha256"], "action")
        ratios = []
        for b in worlds["box"]:
            n, den = b.s*int(v[b.inner].sum()), b.cap()
            check(den > 0, "strong nonzero")
            # Only ties at the original worst score require a separating plane.
            if F(n, den) == old:
                cut = contact(b, z, details["radiance"])
                if cut:
                    drop, proof = cut
                    den -= drop
                    if fixed == old:
                        proofs.setdefault(case, []).append(dict(branch=b.key, drop=str(drop), **proof))
            ratios.append(F(n, den))
        strict = max(min(ratios), fixed)
        check(strict > old and strict <= F(row["recovery"]), "no exact separation "+case)
        shifts = scene["metadata"]["shifts_128"]
        effective = ticks(scene["truth_m"])-z+2*(shifts[1]-shifts[0])
        check((details["low"] <= effective) & (effective <= details["high"]), "true shift")
        result = dict(case=case, group=g, level=level, box=old, contact=min(ratios), fixed=strict,
                      shift_action=F(row["shift"]))
        if g in gap and old < F(1, 4):
            check(level in ("b_pit", "b_hill"), "B scene")
            revised = replay(scene, _components(master, g), examples[case], z, worlds, v, u, details)
            check(strict <= revised["alt"] < F(row["recovery"]), "alternative ratio")
            solved.add(case)
            result.update(revised)
        rows.append(result)
        if len(rows) % 64 == 0:
            print(len(rows), flush=True)
    check(solved == set(examples) and len(rows) == 256 and len(solved) == 22, "case counts")
    for r in rows:
        for k in ("alt", "alt_shift_action", "changed_cells", "changed_material", "changed_noise"):
            r.setdefault(k, "")
    return rows, proofs


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    rows, proofs = run()
    for name, raw in (("bounds.csv", dump(rows)), ("contacts.json",
            (json.dumps(proofs, indent=2, sort_keys=True)+"\n").encode())):
        path = HERE/name
        if args.save and not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        check(path.read_bytes() == raw, "archive mismatch")
        print(name, sha(raw))
    print("contact strict", sum(q["contact"] > q["box"] for q in rows))
    print("fixed passes", sum(q["fixed"] >= F(1,4) for q in rows))
    print("crossings", [q["case"] for q in rows if q["alt"] and q["alt"] < F(1,4)])
