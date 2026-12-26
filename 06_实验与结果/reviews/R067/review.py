"""In-memory auditor for four PUBLIC E021 development groups. No formal-data option."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import b_check as B
from b_check import need, ref
import a_check as A

sys.path.insert(0, str(ROOT/"04_月球数据"))
from psf_affine_worlds.custody import _group
sys.path.pop(0)


def encode(item):
    return (json.dumps(item, ensure_ascii=True, allow_nan=False, separators=(",", ":"),
                       sort_keys=True)+"\n").encode("ascii")


def key(item):
    return sha256(encode(item)).hexdigest()


def worlds(stats):
    for g in range(4):
        cache = {}
        for case, r in enumerate(_group(bytes(range(32)), g)):
            need((r["group"], r["case"], r["arm"]) == (g, case, case % 3), "world key")
            gain, bias, eps, d = [F(r[k]) for k in ("g", "b", "eps", "d")]
            need(F(3, 4) <= gain <= F(5, 4) and abs(bias) <= F(1, 8)
                 and abs(d) <= F(1, 2), "physical parameters")
            need(case < 216 and (64*d).denominator == 1 and len(r["y"]) == len(r["z"]) == 17,
                 "development population or phase grid")
            scene = r["metadata"]["scene"]
            amp = sum(abs(a) for a, _, _ in scene["modes"])
            need(all(amp <= x <= 2**18-amp for x in scene["values262144"]), "radiance")
            y, z = r["y"].tolist(), r["z"].tolist()
            for frame, shift, a, b in ((y, 0, F(1), F(0)), (z, int(64*d), gain, bias)):
                ident = (key(scene), shift)
                if ident not in cache:
                    cache[ident] = ref.ideal(scene, shift)
                for value, raw in zip(frame, cache[ident], strict=True):
                    delta = abs(F(value)-a*F(raw, ref.W)-b)+a*F(1, 2**34)
                    need(delta < eps, "independent analytic envelope")
                    stats["max_budget"] = max(stats["max_budget"], delta/eps)
                    stats["samples"] += 1
            for m in (4, 8):
                part = slice(8-m, 9+m)
                yield [g, case, m], y[part], z[part], r


def literal(c, tick):
    n = len(c)//2
    k = ref.kernels()[0].tolist()
    mid = len(k)//2
    radius = n//2+9
    t = 0
    sites = [ref.D*i+h for h in (0, tick) for i in range(-(n//2), n//2+1)]
    for x in range(-radius*ref.D, radius*ref.D+1, ref.D//ref.H):
        field = sum(w*k[mid+i-x] for i, w in zip(sites, c, strict=True) if abs(i-x) <= mid)
        t += max(field, 0)
    return t


def scalar(packet):
    data, cut, index, sums, expected = packet
    c = cut["column"]
    y, z = data["y"], data["z"]
    n = len(y)
    p, q, e = c[:n], c[n:], F(data["eps"])
    u, v = sum(map(abs, p)), sum(map(abs, q))
    m = u+v
    obs = sum(F(t)*w for t, w in zip(y, p, strict=True))-e*u
    if cut["kind"] == "inflated":
        obs += sum(F(t)*w for t, w in zip(z, q, strict=True))-(e+F(3, 8))*v
    else:
        obs += min(sum((F(t)-offset)*w for t, w in zip(z, q, strict=True))/gain-e*v/gain
                   for gain in (F(3, 4), F(5, 4)) for offset in (F(-1, 8), F(1, 8)))
    l, h = cut["ticks"][index:index+2]
    exact = [literal(c, d) for d in (l, h)]
    need(sums == exact, "scalar supports")
    cost = m*(F(2*(n//2+9), ref.S)+F(1, 2**56)+F(9, 32*ref.H**2))
    motion = F(9*u*v*(h-l)**2, 32*m*ref.D**2)
    support = F(max(exact), ref.S*ref.H)
    need((obs-cost-motion-support)/m == expected > 0, "literal margin")
    return dict(normalized=float(expected), ratio=str(expected), ticks=[l, h], sums=sums,
                id=data["id"], kind=cut["kind"], column0=data["cert"]["cuts"].index(cut),
                segment0=index, literal_check=True)


def public_record(item):
    y, z, e = item["y"], item["z"], item["eps"]
    raw = struct.pack("<"+"d"*(len(y)+len(z)+1), *y, *z, e)
    base, pair, a = item["a"]
    dual = item["cert"]
    lo, hi = dual["interval"]
    joint = [max(a[0], lo), min(a[1], hi)]
    payload = dict(a_inflated=base, a_pair=pair, a_shared=a, dual=dual, joint=joint)
    return encode(dict(input_sha256=sha256(raw).hexdigest(), v=payload))


def run(lines):
    stats, certs, aproof, status = Counter(), Counter(), Counter(), Counter()
    trace, data_hash = sha256(), sha256()
    methods = ("a_inflated", "a_pair", "a_shared", "b_inflated", "b_main", "joint")
    facts = {k: Counter() for k in methods}
    minimum, examples, fingerprints = {}, {}, {}
    for raw, (ident, y, z, r) in zip(lines, worlds(stats), strict=True):
        item = B.decode(raw)
        eps, d = r["eps"], F(r["d"])
        need(set(item) == {"id", "y", "z", "eps", "a", "cert"}
             and (item["id"], item["y"], item["z"], item["eps"]) == (ident, y, z, eps), "request")
        if min(z) < 0 or max(z) > 1:
            stats["outside_z"] += 1
        stats["requests"] += 1
        stats["flat"] += int(r["level"] == "flat")
        data_hash.update(encode(item))
        wire = public_record(item)
        host = B.decode(wire)
        pin = sha256(wire).hexdigest()
        need(fingerprints.setdefault(host["input_sha256"], pin) == pin, "inconsistent duplicate")

        def observe(j, cut, sums, gaps, den):
            c, ticks, name = cut["column"], cut["ticks"], cut["kind"]
            certs[name+"_columns"] += 1
            certs[name+"_segments"] += len(gaps)
            certs["entries"] += len(c)
            certs["ticks"] += len(ticks)
            certs["max_mass"] = max(certs["max_mass"], sum(map(abs, c)))
            certs["max_node_sum"] = max(certs["max_node_sum"], max(sums))
            need(not ticks[0] <= d*ref.D <= ticks[-1], "deleted true endpoint")
            margin = F(min(gaps), den)
            if name not in minimum or margin < minimum[name]:
                ix = gaps.index(min(gaps))
                examples[name] = item, cut, ix, sums[ix:ix+2], margin
                minimum[name] = margin
            trace.update(encode([ident, j, name, ticks, sums, gaps, den]))

        try:
            b = B.check_record(y, z, eps, wire, pin, observe=observe)
            need(b["gain"][0] <= F(r["g"]) <= b["gain"][1], "gain truth")
            status[b["status"]] += 1
            stats["gain_narrowed"] += int(b["gain"][1]-b["gain"][0] < F(1, 2))
            proof = A.audit(y, z, eps, item["a"])
            for method, (whole, part) in proof.items():
                aproof[method+"_cells"] += whole
                aproof[method+"_subcells"] += part
            boxes = [*item["a"], b["inflated"], b["interval"], host["v"]["joint"]]
            for k, pair in zip(methods, boxes, strict=True):
                l, h = map(F, pair)
                need(-F(1, 2) <= l <= d <= h <= F(1, 2), "lost true d in "+k)
                need(r["level"] != "flat" or h-l == 1, "narrow flat "+k)
                facts[k]["narrow"] += int(h-l < 1)
                facts[k]["direction"] += int(l > 0 or h < 0)
                facts[k]["width"] += h-l
            for k, (l, h) in zip(("A", "B"), (boxes[2], boxes[4]), strict=True):
                stats["joint_better_than_"+k] += int(boxes[5][0] > l or boxes[5][1] < h)
        except Exception as error:
            raise ValueError(("failed", ident, str(error))) from error
        if stats["requests"] % 432 == 0:
            print("audited", stats["requests"], file=sys.stderr)
    need(stats["requests"] == 1728, "population")
    stats["max_budget"] = float(stats["max_budget"])
    stats["distinct"] = len(fingerprints)
    for x in facts.values():
        x["width"] = float(x["width"]/1728)
    need(not any(n.startswith(("psf_affine_cone", "psf_affine_dual", "psf_displacement", "scipy"))
                 for n in sys.modules), "independence")
    return dict(revision="c8a010568de41a1ceeb856d626c64158cdbf4bf5",
                development_sha256=data_hash.hexdigest(), integer_trace_sha256=trace.hexdigest(),
                facts=facts, stats=stats, a_rejections=aproof, b_counts=certs, b_status=status,
                weakest={k: scalar(example) for k, example in examples.items()})


if __name__ == "__main__":
    print(json.dumps(run(sys.stdin.buffer), allow_nan=False, indent=2, sort_keys=True))
