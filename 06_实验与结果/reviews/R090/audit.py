"""Public E024 replay via R074 sweeps. No E024 predictor or scoring imports."""
import csv
import hmac
import io
import json
import sys
import time
from collections import defaultdict
from math import fsum
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]/"replication"/"E024"
R = E/"receipts"
sys.path.insert(0, str(HERE.parent/"R074"))
from model import (ROOT, C, D, DISK, RING, SIDE, ANCHOR, F, Q, np, must, ticks, dif, sha256,
                   _inverse, scan, hull, prune, pivot, solve)
from witness import live
from paired_relief import LEVELS, generate
from paired_batch.public import archive, encode, sha

ARMS = ("initial", "soft", "shift_fixed", "shift")
GATES = ("height", "motion", "contrast", "recovered", "actual", "certified", "joint")
METRICS = GATES[-3:]
EXTRA = ("holes_fixed", "holes")
LABELS = ARMS+EXTRA


def obj(name):
    return json.loads((E/(name+".json")).read_bytes())


def ledger():
    tok = {k: sha((E/(k+".json")).read_bytes()) for k in
           ("freeze", "commitment", "input", "prediction")}
    tok["job"] = obj("input")["job"]
    for name in ("commitment", "input", "prediction", "reveal", "receipts/manifest", "receipts/summary"):
        for k, val in obj(name).items():
            if k.endswith("_sha256") and k[:-7] in tok:
                must(val == tok[k[:-7]], name+" chain "+k)
    for name, val in obj("freeze")["inputs"].items():
        path = ROOT/name
        must(path.resolve().is_relative_to(ROOT) and name.startswith(("01_", "04_", "05_", "06_")), name)
        must(val == sha(path.read_bytes()), "source changed "+name)
    for name, val in obj("receipts/manifest")["files"].items():
        must(name in ("groups.csv", "trials.csv", "propagation.csv", "summary.json"), name)
        must(val == sha((R/name).read_bytes()), name+" digest")
    seed = bytes.fromhex(obj("reveal")["seed_hex"])
    must(len(seed) == 32 and sha(seed) == obj("commitment")["master_sha256"], "disclosed draw")
    def rank(k):
        i, level = k
        return hmac.digest(seed, b"E016/paired_batch/v1/formal/"+i.to_bytes(8, "big")+b"/"+
                           level.encode("ascii"), "sha256")
    labels = [(g, level) for level in LEVELS for g in range(64)]
    return seed, {key: f"{n:04}" for n, key in enumerate(sorted(labels, key=rank), 1)}


def caps(b):
    return {(int(s), *C[k]): int(c[DISK[k]].sum()) for s, k, c in zip(b.sign, b.k, b.c, strict=True)}


def pack(z, sets, moves, scores, scans, gaps):
    # Match the published byte contract including unattained outward bounds.
    cert = dict(schema="E024.cert.1", unit=256, domains={}, methods={}, n_gaps=len(gaps))
    maps = dict(initial=z.reshape(33, 33)/256)
    for prefix, tag, scanned in zip(("", "zero_"), ("linked", "zero"), scans, strict=True):
        cert[tag+"_sha256"] = sha(encode(scanned.rows))
        maps[prefix+"lower"], maps[prefix+"upper"] = scanned.envelope_m()
    for label in ("soft", "holes", "shift"):
        b = sets[label]
        m = sha256()
        for i, key in enumerate(caps(b)):
            m.update(encode(key))
            for f in (b.a, b.c, b.lower, b.upper):
                m.update(f[i].astype("<i4").tobytes())
        cert["domains"][label] = dict(n=len(b.k), sha256=m.hexdigest())
    for arm in ARMS[1:]:
        b = sets[arm]
        table = caps(b)
        key = min(key for key, den in table.items() if den and
                  key[0]*int(moves[arm][DISK[C.index(key[1:])]].sum()) == scores[arm]*den)
        cert["methods"][arm] = dict(caps=[[*k, d] for k, d in table.items()], worst=key,
                                    fraction=scores[arm].as_integer_ratio())
        maps[arm] = (z+moves[arm]).reshape(33, 33)/256
    must(maps["soft"].tobytes() == maps["shift_fixed"].tobytes(), "fixed motion")
    return archive(cert=np.frombuffer(encode(cert), np.uint8), **maps)


def exact_max(b, v, z, optimal):
    # Any valid upper graph with a tight path to each vertex is a dual proof.
    s = b.sign[:, None]
    u = s*v
    must((0 <= u) & (u <= b.a), "branch point")
    must((np.minimum(0, b.upper) <= dif(u)) & (dif(u) <= np.maximum(0, b.lower)), "branch contrast")
    must(np.where(D[b.k] >= 13, v, 0) == 0, "outer cells")
    if not optimal or np.ptp(s):
        return
    a = u[0]
    linked = a == b.a.min(0)
    x = (z+v)*s[0, 0]
    i = np.arange(1089).reshape(33, 33)[:, :-1].ravel()
    src = np.r_[i, i+1, ANCHOR, SIDE]
    dst = np.r_[i+1, i, SIDE, ANCHOR]
    active = np.r_[x[i+1]-x[i] == 64, x[i]-x[i+1] == 64,
                   dif(a) == np.maximum(0, b.lower.min(0)), -dif(a) == np.maximum(0, -b.upper.max(0))]
    for _ in range(33):
        if linked.all():
            return
        linked[dst[active & linked[src]]] = True
    must(linked, "missing dual path")


def blind(codes, plane):
    z = ticks(plane)
    _, tight = _inverse()(codes)
    link, zero = scan(*tight, shift_m=("1/16", "1/16")), scan(*tight, cap_m=5)
    gaps = [(j, p[1]-int(z[j]), q[0]-int(z[j]))
            for j, a in enumerate(sum((list(line) for line in link.rows), []))
            for p, q in zip(a, a[1:])]
    old = hull(*(ticks(x)-z for x in link.envelope_m()))
    middle = prune(old, gaps)
    left, right = (ticks(x)-z for x in zero.envelope_m())
    new = pivot(middle, left-4, right+4)
    sets = dict(soft=old, holes=middle, holes_fixed=middle, shift_fixed=new, shift=new)
    moves = {name: solve(z, sets[name]) for name in ("soft", "holes", "shift")}
    moves.update(initial=z*0, shift_fixed=moves["soft"], holes_fixed=moves["soft"])
    scores = dict(initial=None)
    for name, b in sets.items():
        v = moves[name]
        exact_max(b, v, z, not name.endswith("_fixed"))
        scores[name] = min(b.ratios(v).values())
        if 0 in caps(b).values():
            must(not v.any(), "zero denominator")
    must(scores["soft"] <= scores["holes_fixed"] <= scores["shift_fixed"] <= scores["shift"]
         and scores["holes_fixed"] <= scores["holes"] <= scores["shift"], "certificate ordering")
    raw = pack(z, sets, moves, scores, (link, zero), gaps)
    proof = z, (old, middle, middle, new, new), None, None, (gaps, left-4, right+4, tight)
    return raw, sets, moves, scores, proof


def measure(tag, name, v, cert, b, k, t, z):
    # Recompute by absolute travel, after verifying exact telescoping per feature.
    count = int(np.count_nonzero(v))
    x = (v+z).reshape(33, 33)
    must((abs(x) <= 1024).all() and (abs(np.diff(x, axis=1)) <= 64).all(), "geometry")
    def travel(a, truth):
        after = abs(truth-a)
        must(after+abs(a) == abs(truth), "overshoot")
        return F(int(after.sum()), len(a)*256), F(int(abs(a).sum()), len(a)*256)
    hm, gain = travel(v, t)
    cm, cgain = travel(dif(v), dif(t))
    def sym(r):
        return abs(dif(r).reshape(99, 2).sum(1))
    def center(r):
        must(not r[RING[k]].any(), "ring")
        return F(int(r[DISK[k]].sum()), 13*256)
    must(216*z[DISK[k]].sum() == 13*z[RING[k]].sum(), "affine plane")
    value, truth = center(v), center(t)
    ratio = value/truth
    must(0 <= (cert or 0) <= ratio <= 1 and abs(truth) >= F(5, 4), "recovery")
    if tag["level"].startswith("null"):
        must(not count and not cert, "null")
    flags = [int(q) for q in (gain >= F(1, 50), count >= 55, cgain >= F(1, 100), ratio >= Q)]
    flags += [int(all(flags)), None if cert is None else int(cert >= Q)]
    flags.append(None if cert is None else flags[-2]*flags[-1])
    return dict(**tag, method=name, moved=count, mae_m=float(hm), height_gain_m=float(gain),
                contrast_mae_m=float(cm), contrast_gain_m=float(cgain), sym_mae_m=int(sym(t-v).sum())/(198*256),
                truth_m=float(truth), center_m=float(value), center_error_m=float(abs(truth-value)),
                height_worse=0, contrast_worse=0, sym_worse=int((sym(t-v)>sym(t)).sum()),
                recovery_num=ratio.numerator, recovery_den=ratio.denominator,
                cert_num=None if cert is None else cert.numerator, cert_den=None if cert is None else cert.denominator,
                **dict(zip(GATES, flags, strict=True)), signs=None if not b else len(set(b.sign)),
                centers=None if not b else len(set(b.k)), branches=None if not b else len(b.k))


def detail(tag, truth, sets, moves, scores, proof):
    z, *_, (gaps, l, h, _) = proof
    t = ticks(truth["truth_m"])-z
    s = 1 if t.sum() > 0 else -1
    x, y = truth["metadata"]["center_xy"]
    k = C.index((x, y))
    shifts = truth["metadata"]["shifts_128"]
    live(proof, s, k, t, shifts)
    rows = {a: measure(tag, a, moves[a], scores[a], sets.get(a), k, t, z) for a in LABELS}
    post = sets["shift"]
    dl, dh = post.delta[post.index(s, k)]
    rec = dict(**tag, n_gaps=len(gaps), sign=s, cx=x, cy=y, true_s_delta_256=2*s*(shifts[1]-shifts[0]),
               min_s_delta_256=-dh, max_s_delta_256=-dl)
    prev = None
    for a, name in zip(("soft", "holes", "shift"), ("", "holes", "shared"), strict=True):
        new = caps(sets[a])
        rec["n_"+a] = len(new)
        rec["cap_"+a+"_256"] = new[s, x, y]
        if prev:
            must(all(key in prev and val <= prev[key] for key, val in new.items()), "expanded")
            rec[name+"_removed"] = len(prev)-len(new)
            rec[name+"_reduced"] = sum(val < prev[key] for key, val in new.items())
        prev = new
    v, u = moves["soft"], moves["shift"]
    dv, du = dif(v), dif(u)
    lost = [[int(j//33), int(j%33), int(p), int(q)] for j, p, q in zip(SIDE, dv, du) if abs(p)>abs(q)]
    r = scores["holes_fixed"]
    rec.update(holes_fixed_num=r.numerator, holes_fixed_den=r.denominator,
               increased_points=int((abs(u)>abs(v)).sum()), decreased_points=int((abs(u)<abs(v)).sum()),
               increased_contrasts=int((abs(du)>abs(dv)).sum()), decreased_contrasts=len(lost),
               lost_y_x_old_new_256=json.dumps(lost, separators=(",", ":")))
    must(not rec["decreased_points"], "point regression")
    return rows, rec


def compare(name, rows, key):
    expected = list(csv.DictReader(io.StringIO((R/(name+".csv")).read_text("utf8"))))
    must(len(rows) == len(expected) == len({tuple(row[k] for k in key) for row in expected}), "inventory")
    data = {tuple(str(row[k]) for k in key): row for row in rows}
    for ref in expected:
        v = data[tuple(ref[k] for k in key)]
        actual = {k: "" if q is None else str(q) for k, q in v.items()}
        if actual != ref:
            raise ValueError((name, ref, actual))


def replay():
    seed, ids = ledger()
    seals = obj("prediction")["predictions"]
    must(set(seals) == set(ids.values()) and len(seals) == 512, "prediction keys")
    images, seen, trials, groups, prop = {}, {}, [], [], []
    for g in range(64):
        bank = {}
        for w in generate(seed, g):
            plane, codes = w["initial_m"], w["codes"]
            inp = archive(codes=codes, initial_m=plane)
            raw, *run = blind(codes, plane)
            level = w["level"]
            case = ids[g, level]
            must(sha(raw) == seals[case], "prediction "+case)
            must(inp == archive(codes=codes, initial_m=plane), "mutated input")
            must(seen.setdefault(inp, raw) == raw, "duplicate")
            images[case] = sha(inp)
            rows, diag = detail(dict(case=case, group=g, level=level), w, *run)
            trials.extend(rows.values())
            prop.append(diag)
            bank[level] = rows
        must(images[ids[g, LEVELS[6]]] == images[ids[g, LEVELS[7]]], "null pair")
        grouped = dict(group=g)
        for a in LABELS:
            for gate in GATES:
                flags = [bank[l][a][gate] for l in LEVELS[:4]]
                grouped[a+"_"+gate] = None if flags == [None]*4 else int(sum(flags) == 4)
        groups.append(grouped)
        if g%8 == 7:
            print("recomputed groups", g+1, flush=True)
    must(sha(encode(images)) == obj("input")["images"] == obj("prediction")["image_sha256"], "input SHA")
    compare("trials", [r for r in trials if r["method"] in ARMS], ("case", "method"))
    compare("groups", [{k: v for k, v in r.items() if not k.startswith("holes")} for r in groups], ("group",))
    compare("propagation", prop, ("case",))
    return trials, groups, prop, len(seen)


def summarize(trials, groups, prop, unique):
    doc = obj("receipts/summary")
    summary = dict(inputs=unique, identical_extra=512-unique, counts={}, paired={})
    for a in LABELS:
        total = {t: (None if groups[0][a+"_"+t] is None else sum(g[a+"_"+t] for g in groups)) for t in GATES}
        if a in ARMS:
            must(total == doc["counts"][a], "group gates")
        summary["counts"][a] = total
    for a, ref in (("shift", "soft"), ("shift", "shift_fixed"), ("shift_fixed", "soft"),
                   ("holes_fixed", "soft"), ("holes", "soft"), ("shift", "holes")):
        name = a+"_minus_"+ref
        pair = {}
        for metric in METRICS:
            result = defaultdict(list)
            for g in groups:
                result[g[a+"_"+metric]-g[ref+"_"+metric]].append(g["group"])
            wins, ties, losses = (len(result[i]) for i in (1, 0, -1))
            pair[metric] = dict(wins=wins, ties=ties, losses=losses, net=wins-losses,
                                gained=result[1], lost=result[-1])
        if a in ARMS and ref in ARMS:
            must(pair == doc["paired"][name], "paired gains")
        summary["paired"][name] = pair
    n, o, f = [summary["counts"][a]["joint"] for a in ("shift", "soft", "shift_fixed")]
    for i, (v, base) in enumerate(((n, 48), (n-o, 8), (n-f, 4)), 1):
        must(doc["h"+str(i)] == (v >= base), "H")
        summary["H"+str(i)] = [v, base]
    cuts = defaultdict(list)
    for row in trials:
        label = row["level"]
        for tag in (label, *label.split("_"), "all", "strong" if label in LEVELS[:4] else "controls"):
            cuts[tag, row["method"]].append(row)
    detail = []
    for (tag, name), records in sorted(cuts.items()):
        n = len(records)
        data = dict(n=n)
        for key in (*GATES, "moved", "height_worse", "contrast_worse", "sym_worse"):
            data[key] = None if records[0][key] is None else sum(r[key] for r in records)
        for key in ("mae_m", "height_gain_m", "contrast_mae_m", "contrast_gain_m", "sym_mae_m", "center_error_m"):
            data[key] = fsum(r[key] for r in records)/n
        data["fraction_moved"] = data["moved"]/(1089*n)
        if name in ARMS and tag != "controls":
            must(data == doc["outcomes"][tag][name], "stratum "+tag+" "+name)
        detail.append(dict(level=tag, arm=name, **data))
    summary["propagation"] = {k: sum(r[k] for r in prop) for k in doc["propagation_totals"]}
    must(summary["propagation"] == doc["propagation_totals"], "propagation totals")
    summary["strong_failures"] = {name: {r["case"]: [k for k in GATES[:4]+("certified",) if not r[k]]
        for r in cuts["strong", name] if not r["joint"]} for name in ARMS[1:]}
    by = defaultdict(list)
    for g in groups:
        if g["shift_joint"] > g["soft_joint"]:
            key = ("fixed" if g["shift_fixed_joint"] else
                   "already_actual" if g["soft_actual"] else "also_actual")
            by[key].append(g["group"])
    summary["gain_partition"] = dict(by)
    must(doc["hard_gate"] and doc["scenes"] == 512 and doc["n"] == 64, "scope")
    return summary, detail, groups


def as_csv(data):
    f = io.StringIO()
    w = csv.DictWriter(f, list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    return f.getvalue()


def check(name, data):
    must(sys.argv[1:] in ([], ["--record"]), "use no options for verification")
    path = HERE/name
    if sys.argv[1:] and not path.exists():
        with path.open("xb") as fp:
            fp.write(data.encode("utf8"))
    must(path.read_bytes() == data.encode("utf8"), "changed result "+name)


if __name__ == "__main__":
    start = time.perf_counter()
    summary, strata, table = summarize(*replay())
    check("audit.json", json.dumps(summary, sort_keys=True, indent=2)+"\n")
    check("strata.csv", as_csv(strata))
    check("groups.csv", as_csv(table))
    print("E024 all 512 sealed outputs and tables match", summary["gain_partition"],
          "elapsed seconds", round(time.perf_counter()-start, 2))
