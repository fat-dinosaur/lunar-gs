"""R175: independent summary-only reconstruction. No image or project-code imports."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import io
from itertools import combinations, product
import json
from math import cos, degrees, fsum, hypot, isfinite, radians
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]/"replication/E034"
WIDTHS = (128, 64)
K = tuple(range(-7, 8))
OFF = tuple(range(-48, 49))
MAPS = ("I", "R90", "R180", "R270", "M", "R90M", "R180M", "R270M")
SCHEMES = ("zero", "loo", "all", "free", "oracle", "buffer2", "half")
HIGH = .96


def need(ok, note):
    if not ok:
        raise ValueError(note)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(file):
    def unique(pairs):
        obj = dict(pairs)
        need(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    return json.loads(file.read_bytes(), object_pairs_hook=unique)


def check_interval(x):
    need(len(x) == 2 and all(type(y) is int for y in x) and 0 <= x[0] <= x[1], x)


def joint(p):
    return p[0][2] if p[0] else -1.


def valid(x):
    return x is not None and isfinite(x) and -1 <= x <= 1


def transfer(p):
    return min(p[1][3], p[2][3]) if all(r and r[3] is not None for r in p[1:]) else None


def floor_score(x):
    return -1. if x is None else x


def decision(p):
    j = joint(p)
    a, b = p[1:]
    h7, h6 = [int(bool(r) and r[3] is not None and min(r[2:]) >= HIGH) for r in (a, b)]
    gap = abs(a[0] - b[0]) if a and b else None
    both = int(h7 and h6 and gap <= 4)
    need(not both or j >= HIGH, "witness > joint")
    vals = dict(joint=j, joint_label=p[0][0] if p[0] else None, joint_high=int(j >= HIGH),
                joint_strict=int(j > HIGH), gap_m=gap, hit7=h7, hit6=h6, both=both)
    for name, row in (("7", a), ("6", b)):
        label, ties, score, test = row or [None]*4
        vals.update({key+name: value for key, value in zip(("label", "ties", "score", "test"),
                                                           (label, ties, score, test), strict=True)})
    return vals


def check_peaks(peaks, counts):
    need(len(peaks) == 3, "three peaks")
    for i, n in enumerate((counts[2], counts[0], counts[1])):
        a = peaks[i]
        need(bool(a) == bool(n), "peak existence")
        if not a:
            continue
        need(len(a) == (3 if i == 0 else 4) and -11000 <= a[0] <= 11000 and
             type(a[1]) is int and 1 <= a[1] <= n and valid(a[2]), "peak")
        if i:
            need(joint(peaks) <= a[2]+1e-12, "joint ordering")
            if a[3] is not None:
                other = peaks[3-i]
                need(peaks[0] and other and valid(a[3]) and a[3] <= other[2]+1e-12
                     and min(a[2:]) <= joint(peaks)+1e-12, "transfer ordering")
            if peaks[3-i] and peaks[3-i][0] == a[0]:
                need(a[3] == peaks[3-i][2], "same-label inconsistency")


def load():
    data = {}
    seals = {}
    q, r = .786419187, -.038006218
    direction = (-r*cos(radians(-50.94))/cos(radians(-50.804545))/hypot(q, r), q/hypot(q, r))
    names = {f"k{k+7:02d}_w{w:03d}.json" for k, w in product(K, WIDTHS)}
    for sub in ("panels", "support"):
        need({p.name for p in (SRC/sub).glob("*.json")} == names, sub)
    for w, k in product(WIDTHS, K):
        name = f"k{k+7:02d}_w{w:03d}.json"
        for sub in ("panels", "support"):
            seals[sub+"/"+name] = sha((SRC/sub/name).read_bytes())
        panel, aux = (read(SRC/sub/name) for sub in ("panels", "support"))
        for rec in (panel, aux):
            need((rec["k"], rec["width"]) == (k, w), "panel ID")
        n = panel["n"]
        need(type(n) is int and n > 0 and len(panel["rows"]) == len(OFF), "panel size")
        need(max(abs(a-b) for a, b in zip(direction, panel["direction"], strict=True)) < 1e-14,
             "direction")
        check_interval(panel["lines"])
        rows = {}
        for row in panel["rows"]:
            t = row["t"]
            need(type(t) is int and t in OFF and t not in rows, "offset")
            check_interval(row["lines"])
            a, b, c = row["counts"]
            need(all(type(z) is int for z in row["counts"]) and
                 max(0, a+b-n) <= c <= min(a,b) <= max(a,b) <= n, "coverage")
            need(len(bytes.fromhex(row["signature"])) == 32, "signature syntax")
            need(len(row["peak"]) == 8, "D4")
            for p in row["peak"]:
                check_peaks(p, row["counts"])
            rows[t] = row
        data[w, k] = dict(n=n, a=panel["lines"], rows=rows, support=aux["support"])
    for w in WIDTHS:
        need(sum(data[w,k]["n"] for k in K) == 188813, "n")
    need(all(data[128,k]["n"] == data[64,k]["n"] for k in K), "grid mismatch")
    return data, sha(json.dumps(seals, sort_keys=True).encode())


def train(mode, k):
    if mode == "half":
        need(k != 0, "central buffer")
        return tuple(j for j in K if j*k < 0)
    if mode in ("loo", "buffer2"):
        return tuple(j for j in K if abs(j-k) > (1 if mode == "loo" else 2))
    return K if mode == "all" else (k,) if mode in ("free", "oracle") else ()


def pick(values):
    best = max(values.values())
    tied = [t for t, v in values.items() if v == best]
    choice = min(tied, key=lambda t: (abs(t), t))
    return choice, best, len(tied), best-max(v for t, v in values.items() if t != choice)


def interval_gap(a, b):
    # Number of unused integer lines between closed intervals. Negative = overlap.
    return max(a[0], b[0]) - min(a[1], b[1]) - 1


def envelopes(data):
    out = []
    for w in WIDTHS:
        for i, j in combinations(K, 2):
            a, b = (data[w,k] for k in (i,j))
            cover = lambda d: (min(z["lines"][0] for z in d["rows"].values()),
                               max(z["lines"][1] for z in d["rows"].values()))
            d1 = interval_gap(a["a"], b["a"])
            d2 = interval_gap(a["rows"][0]["lines"], b["rows"][0]["lines"])
            d3 = interval_gap(cover(a), cover(b))
            need(d3 <= d2, "union")
            out.append(dict(width=w, i=i, j=j, sep=j-i, A1=d1, A2_zero=d2, A2_full=d3,
                            used_loo=int(j-i >= 2), used_buffer2=int(j-i >= 3),
                            used_half=int(i*j < 0)))
    return out


def support(data):
    results = {}
    for (w,k), panel in data.items():
        for tz, obj in panel["support"].items():
            t = int(tz)
            need(t in OFF and str(t) == tz and set(obj) == {"7", "6"}, "support key")
            for side in (7, 6):
                arr = obj[str(side)]
                need(len(arr) == 8, "D4 support")
                seen = {}
                for m, pair in enumerate(arr):
                    peak = panel["rows"][t]["peak"][m][1 if side == 7 else 2]
                    need(bool(peak) == bool(pair) and len(pair) == 2, "support coverage")
                    need(seen.setdefault(peak[0], pair) == pair, "same-label support")
                    for track, fields in enumerate(pair, 1):
                        size = (13-side)**2
                        need(set(fields) == {"n","here_native","here_points","any_native","any_points"}
                             and all(type(x) is int for x in fields.values()), "support columns")
                        n = fields["n"]
                        need(0 < n <= 4*size and fields["here_native"] <= fields["any_native"]
                             and fields["here_points"] <= fields["any_points"], "support nesting")
                        for flag in ("here", "any"):
                            u, p = fields[flag+"_native"], fields[flag+"_points"]
                            need(0 <= u <= min(n,4*p) and p <= size and bool(u)==bool(p)
                                 and n-u <= 4*size-p, "support incidence")
                        results[w,k,t,m,side,track] = fields
    return results


def get_summary(data, supp, lines):
    @lru_cache(None)
    def peak(w, k, m, t):
        return data[w,k]["rows"][t]["peak"][m]

    @lru_cache(None)
    def choose(w, m, training, oracle):
        if not training:
            return (0, None, None, None)
        z = {}
        for t in OFF:
            peaks = [peak(w,j,m,t) for j in training]
            z[t] = (floor_score(transfer(peaks[0])) if oracle else median(list(map(joint, peaks))))
        return pick(z)

    results = []
    for w, mode, k, m in product(WIDTHS, SCHEMES, K, range(8)):
        if mode == "half" and not k:
            continue
        group = train(mode, k)
        t, train_best, ties, gap = choose(w, m, group, mode == "oracle")
        p = peak(w,k,m,t)
        v, v0 = transfer(p), transfer(peak(w,k,m,0))
        marks = [supp.get((w,k,t,m,j,u)) for j,u in product((7,6),(1,2))]
        need(all(marks) or not any(marks), "incomplete support")
        native = sum(x["any_native"] for x in marks) if all(marks) else None
        eligible = [x for x in lines if x["width"] == w and
                    (x["i"] == k and x["j"] in group or x["j"] == k and x["i"] in group)]
        if mode in ("loo", "half", "buffer2"):
            need(len(eligible) == len(group) and all(min(x["A1"],x["A2_full"]) >= 0 for x in eligible),
                 ("line isolation", w, mode, k))
        results.append(dict(width=w, scheme=mode, k=k, code=MAPS[m], training=" ".join(map(str,group)),
                            tau=t, edge=int(abs(t)==48), train_best=train_best, ties=ties, runner_gap=gap,
                            zero=v0, value=v, delta=floor_score(v)-floor_score(v0),
                            common=int(v is not None and v0 is not None), support_any=native,
                            **decision(p)))
    return results


def mean(v):
    return fsum(v)/len(v) if v else None


def gain(pairs):
    before = [floor_score(b) for b, _ in pairs]
    after = [floor_score(a) for _, a in pairs]
    v = [a-b for a,b in zip(after, before)]
    return dict(n=len(v), before=mean(before), after=mean(after), delta=mean(v),
                median=median(v) if v else None, up=sum(x > 0 for x in v),
                tie=v.count(0), down=sum(x < 0 for x in v))


def block(rows, name):
    bykey = {(r["k"],r["code"]): r for r in rows}
    keys = sorted({r["k"] for r in rows})
    w = rows[0]["width"]
    need(len(rows) == len(bykey) == len(keys)*8, "coverage")
    methods = []
    controls = []
    labels = []
    for k in keys:
        phys, *wrong = [bykey[k,m] for m in MAPS]
        largest = max(wrong, key=lambda r: r["delta"])
        best = max(wrong, key=lambda r: floor_score(r["value"]))
        old = max(wrong, key=lambda r: floor_score(r["zero"]))
        common = all(r["common"] for r in [phys, *wrong])
        current_good = all(r["value"] is not None for r in [phys, *wrong])
        controls.append(dict(width=w, scheme=name, k=k, common8=int(common),
                             valid8=int(current_good), I_delta=phys["delta"], I_value=phys["value"],
                             delta_code=largest["code"], max_delta=largest["delta"],
                             delta_zero=largest["zero"], delta_value=largest["value"],
                             best_code=best["code"], best_value=best["value"],
                             best_same_delta=best["delta"], old_code=old["code"], old_value=old["zero"],
                             envelope_gain=floor_score(best["value"])-floor_score(old["zero"]),
                             vs_max_gain=phys["delta"]-largest["delta"],
                             vs_best=floor_score(phys["value"])-floor_score(best["value"]),
                             any_wrong_high=int(any(r["joint_high"] for r in wrong)),
                             any_wrong_both=int(any(r["both"] for r in wrong))))
        labels.append(set(phys["training"].split()))
    common_keys = {v["k"] for v in controls if v["common8"]}
    for m in MAPS:
        selected = [bykey[k,m] for k in keys]
        pairs = [(x["zero"],x["value"]) for x in selected]
        counts = gain(pairs)
        common = gain([p for p in pairs if None not in p])
        shared = gain([p for k,p in zip(keys,pairs) if k in common_keys])
        stats = dict(width=w, scheme=name, code=m, **counts)
        for tag, view in (("pair_",common),("all8_",shared)):
            stats.update({tag+key: v for key,v in view.items()})
        stats.update(missing_zero=sum(b is None for b,_ in pairs),
                     missing_after=sum(a is None for _,a in pairs),
                     missing_to_valid=sum(b is None and a is not None for b,a in pairs),
                     valid_to_missing=sum(b is not None and a is None for b,a in pairs),
                     tau_distinct=len({r["tau"] for r in selected}),
                     support=sum(r["support_any"] is not None for r in selected),
                     reuse=sum(bool(r["support_any"]) for r in selected))
        for key in ("edge","joint_high","joint_strict","hit7","hit6","both"):
            stats[key] = sum(r[key] for r in selected)
        for tag in ("7","6"):
            tested = [r["test"+tag] for r in selected if r["test"+tag] is not None]
            stats["available"+tag] = len(tested)
            stats["mean_test"+tag] = mean(tested)
        methods.append(stats)
    best = max(methods[1:],key=lambda m:m["delta"])
    primary = methods[0]
    sub = [r for r in controls if r["common8"]]
    reused = [len(a & b) for a,b in combinations(labels,2)]
    note = dict(n=len(keys), fixed=best["code"], fixed_delta=best["delta"],
                I_delta=primary["delta"], I_pair_n=primary["pair_n"], I_pair_delta=primary["pair_delta"],
                common8=len(sub), valid8=sum(r["valid8"] for r in controls),
                largest_delta_mean=mean([r["max_delta"] for r in controls]),
                highest_same_delta_mean=mean([r["best_same_delta"] for r in controls]),
                envelope_delta_mean=mean([r["envelope_gain"] for r in controls]),
                common8_largest_delta=mean([r["max_delta"] for r in sub]),
                common8_I=primary["all8_delta"], common8_envelope=mean([r["envelope_gain"] for r in sub]),
                I_above_best_gain=sum(r["vs_max_gain"]>0 for r in controls),
                I_above_best_value=sum(r["vs_best"]>0 for r in controls),
                common8_I_above_gain=sum(r["vs_max_gain"]>0 for r in sub),
                common8_I_above_value=sum(r["vs_best"]>0 for r in sub),
                valid8_I_above_value=sum(r["valid8"] and r["vs_best"]>0 for r in controls),
                any_wrong_joint=sum(r["any_wrong_high"] for r in controls),
                any_wrong_witness=sum(r["any_wrong_both"] for r in controls),
                training_intersections=[min(reused),max(reused)])
    if name == "loo":
        note["registered_condition"] = (primary["delta"] > 0 and primary["pair_n"] > 0
            and primary["pair_delta"] > 0 and primary["delta"] > best["delta"])
    return methods, controls, note


def full_grid(data):
    peaks, hi = [], []
    for (w,k), panel in data.items():
        for m, code in enumerate(MAPS):
            x = {t: r["peak"][m] for t,r in panel["rows"].items()}
            decisions = {t: decision(p) for t,p in x.items()}
            h = dict(width=w,k=k,code=code,n=panel["n"],valid_joint=sum(bool(p[0]) for p in x.values()),
                     valid_transfer=sum(transfer(p) is not None for p in x.values()))
            for name, idx in (("joint",0),("from7",1),("from6",2)):
                scores = {t:p[idx][2] if p[idx] else -1 for t,p in x.items()}
                t,b,ties,_ = pick(scores)
                h[name+"_t"] = t
                h[name+"_max"] = b
                h[name+"_tied_offsets"] = ties
                h[name+"_radial_ties"] = sum(bool(p[idx]) and p[idx][1]>1 for p in x.values())
            for key in ("joint_high","joint_strict","hit7","hit6","both"):
                h[key] = sum(a[key] for a in decisions.values())
            for t,p in x.items():
                if any(a and a[2] >= HIGH for a in p):
                    hi.append(dict(width=w,k=k,code=code,tau=t,**decisions[t]))
            peaks.append(h)
    return peaks, hi


def support_counts(data, supp, rows):
    out = []
    for (w,k),panel in data.items():
        expected = {r["tau"] for r in rows if r["width"]==w and r["k"]==k
                    and r["scheme"] in ("zero","loo")}
        need(expected == {int(x) for x in panel["support"]}, ("support coverage", w,k))
        for t in sorted(expected):
            trace = dict(width=w,k=k,tau=t)
            for side, track in product((7,6), (1,2)):
                fields = [supp[w,k,t,m,side,track] for m in range(8)]
                trace[f"n{side}_A{track}"] = sum(x["n"] for x in fields)
                for kind in ("here_native","here_points","any_native","any_points"):
                    trace[f"{kind}{side}_A{track}"] = sum(x[kind] for x in fields)
            out.append(trace)
    return out


def table(rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def reports():
    data, digest = load()
    intervals = envelopes(data)
    supp = support(data)
    rows = get_summary(data, supp, intervals)
    methods, controls = [], []
    peaks, hi = full_grid(data)
    sums = dict(source_list_sha256=digest, support_tracks=len(supp),
                critical_peaks=hi, widths={})
    for w in WIDTHS:
        notes = {}
        for mode in SCHEMES + ("loo14","north_to_south","south_to_north"):
            original = {"loo14":"loo", "north_to_south":"half","south_to_north":"half"}.get(mode,mode)
            selected = [r for r in rows if r["width"]==w and r["scheme"]==original]
            if mode not in SCHEMES:
                sign = {"loo14":0,"north_to_south":-1,"south_to_north":1}[mode]
                selected = [r for r in selected if (r["k"] != 0 if not sign else r["k"]*sign > 0)]
            stats, ctrl, notes[mode] = block(selected,mode)
            methods.extend(stats)
            controls.extend(ctrl)
        gaps = {}
        for kind in ("all","loo","buffer2","half"):
            hits = [r for r in intervals if r["width"]==w and (kind=="all" or r["used_"+kind])]
            gaps[kind] = dict(n=len(hits),**{tag:min(r[tag] for r in hits)
                                            for tag in ("A1","A2_zero","A2_full")})
        rr = [r for r in peaks if r["width"]==w]
        notes["intervals"] = gaps
        notes["grid"] = dict(positions=97*sum(data[w,k]["n"] for k in K),
                             **{key:sum(r[key] for r in rr) for key in
                                ("valid_joint","valid_transfer","joint_high","hit7","hit6","both")})
        sums["widths"][w] = notes
    return {"summary.json":json.dumps(sums,sort_keys=True,indent=2,allow_nan=False)+"\n",
            "scores.csv":table(methods), "selection.csv":table(rows), "lines.csv":table(intervals),
            "controls.csv":table(controls), "peaks.csv":table(peaks),
            "support.csv":table(support_counts(data,supp,rows))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    output = reports()
    if args.create:
        need(not any((HERE/name).exists() for name in output), "refusing to overwrite")
    for name, text in output.items():
        path = HERE/name
        if args.create:
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        need(path.read_text(encoding="utf-8") == text, name)
        print(name,len(text.splitlines()),sha(text.encode()))
