"""Independent standard-library check of public edge maps and decisions. No raw inputs."""
from pathlib import Path
from statistics import mean
import csv
import hashlib
import json
import math
import struct


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/"records/E039"


def demand(ok, *why):
    if not ok:
        raise ValueError(why)


def table(name):
    with (OUT/name).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    d = {(int(x["k"]), x["relation"]):x for x in rows}
    demand(len(d) == len(rows) == 930, name)
    return d


def quadrants(ids):
    return [sum((i % 64 >= 32)+2*(i >= 2048) == q for i in ids) for q in range(4)]


def check(k, tag, edges, maps, rows, moments):
    m, r = maps[k, tag], rows[k, tag]
    packed = b"".join(struct.pack("<ii", a, b) for a, b in sorted(edges.items()))
    demand(m["sha256"] == hashlib.sha256(packed).hexdigest(), "edge digest", k, tag)
    demand(len(edges) == len(set(edges.values())) == int(m["n"]) == int(r["n"]), "bijection")
    src, dst = quadrants(edges), quadrants(edges.values())
    demand(src+dst == list(map(int, (m["src"]+" "+m["dst"]).split())), "quadrants")
    ok = len(edges) >= 128 and min(src+dst) >= 16
    demand(int(r["space"]) == ok, "space", k, tag)
    corr = []
    for t in moments[tag] or [None]*8:
        if not ok or min(t[:2]) < 9e-6:
            corr.append(None)
        else:
            corr.append(max(-1, min(1, t[2]/math.sqrt(t[0]*t[1]))))
    for j, f in enumerate("FTGP"):
        val = corr[j*2:j*2+2]
        demand(int(r[f+"_ok"]) == (None not in val) and
               float(r[f]) == (-1 if None in val else min(val)), "score", k, tag, f)


def rotate(a, b, axis):
    def order(i):
        return (i % 64, i//64) if axis == "E" else (i//64, i % 64)
    arr = sorted(b, key=order)
    return dict(zip(sorted(a, key=order), arr[len(a)//2:]+arr[:len(a)//2], strict=True))


def window(k, maps, rows):
    p = json.loads((HERE/f"panels/k{k+7:02}.json").read_bytes())
    support = {s:{i for i in range(4096) if mask >> i & 1} for s, h in p["masks"].items()
               for mask in [int.from_bytes(bytes.fromhex(h), "little")]}
    for s, points in support.items():
        check(k, s+"I", {i:i for i in points}, maps, rows, p["moments"])
    for axis in ("E", "N"):
        full = {s:rotate(a, a, axis) for s, a in support.items()}
        for s, z in full.items():
            check(k, s+axis, z, maps, rows, p["moments"])
        for x, y in ("CH", "CJ", "CK", "HK", "JK"):
            tag = x+y+axis+"."
            old = {i:j for i, j in full[x].items() if i in support[y] and j in support[y]}
            for name, z in (("old", old), ("swap", {i:full[y][i] for i in old}),
                            ("bridge", rotate(old, old.values(), axis)),
                            ("D", {i:i for i in old}), ("R", {j:j for j in old.values()})):
                check(k, tag+name, z, maps, rows, p["moments"])


def verify(rows, pair, report):
    a, b = pair
    def delta(s, k):
        r = rows[k, s]
        return float(r[a])-float(r[b])

    def valid(s):
        return {k for k in range(-7, 8) if rows[k, s][a+"_ok"] == rows[k, s][b+"_ok"] == "1"}

    def avg(s, ks=range(-7, 8)):
        return mean(delta(s, k) for k in ks)

    def positive(s):
        return (sum(delta(s, k) > 0 for k in valid(s)) >= 9 and
                avg(s) > 0 and avg(s, valid(s)) > 0)

    for s in "CHJK":
        i = s+"I"
        good = positive(i) and avg(i) > max(avg(s+"E"), avg(s+"N"))
        tag = "insufficient" if len(valid(i)) < 9 else "pass" if good else "fail"
        demand(report["reordered"][s]["gate"] == tag, s, pair)
    for c in ("CH", "CJ", "CK", "HK", "JK"):
        for axis in "EN":
            old, d, r = [c+axis+"."+v for v in ("old", "D", "R")]
            joint = valid(old) & valid(d) & valid(r)
            good = joint and all(positive(t) and avg(t) > avg(old) and avg(t, joint) > avg(old, joint)
                                 for t in (d, r))
            tag = "insufficient" if len(joint) < 9 else "pass" if good else "fail"
            demand(report["fixed"][c][axis]["gate"] == tag, c, axis, pair)


if __name__ == "__main__":
    maps, rows = table("maps.csv"), table("trials.csv")
    for k in range(-7, 8):
        window(k, maps, rows)
    report = json.loads((OUT/"summary.json").read_bytes())
    for pair in ("TF", "GT", "PT", "GP"):
        verify(rows, pair, report["pairs"][pair])
    print("E039 independent public check PASS: 930 maps and scores, 56 decisions")
