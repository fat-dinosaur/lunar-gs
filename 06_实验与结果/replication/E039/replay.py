"""E039 default: public masks and centered moments only. Never opens an observation."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

from core import (AXES, BASE, CHANGES, FACES, KS, PAIRS, decisions, digest,
                  graph, np, places, quad, require, score)

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1]
ROOT = PUB.parent
OUT = PUB/"records/E039"
PROTOCOL = PUB/"protocols/E039_联合地址复核.md"
PINS = {
    PROTOCOL:"f8953986991e92e1429cb5d30afa2e7371e843c95b928c838c29ccb983c79fe1",
    PUB/"reviews/R189/audit.json":"2bf6b4c2c3698e1de4da586810d8375337789db79b3912414b685f653ca9f1b9",
    PUB/"reviews/R189/cross.json":"5d015596817c16988aca8628eff29e6a21553499d1fb950b8f77d3a1224d3eab",
    PUB/"reviews/R192/pairing.csv":"64f6a8026d9f828fee7d7715f03dc9a00596d392d0e7087d8a40d423ef9819d5",
}
TAGS = dict(C="clean", H="guard")
LABELS = dict(I="identity", E="east", N="north")


def panel_path(k, w):
    return PUB/f"replication/E038/panels/k{k+7:02d}_w{w:03d}.json"


def inputs():
    for file, expected in PINS.items():
        require(sha256(file.read_bytes()).hexdigest() == expected, "source", file.name)
    stamp = json.loads((PUB/"reviews/R189/audit.json").read_bytes())
    checks = dict(PINS)
    for exp, h in stamp["published"].items():
        path = PUB/f"records/E0{exp}/manifest.json"
        require(sha256(path.read_bytes()).hexdigest() == h, "manifest", exp)
        checks[path] = h
        if exp == "38":
            spec = json.loads(path.read_bytes())
            for f in ("trials.csv", "summary.json"):
                checks[path.parent/f] = spec["outputs"][f]
            for k in KS:
                for w in (64, 128):
                    p = panel_path(k, w)
                    checks[p] = spec["inputs"][p.relative_to(ROOT).as_posix()]
    for file, h in checks.items():
        require(sha256(file.read_bytes()).hexdigest() == h, "digest", file.name)
    return checks, stamp


def references():
    checks, stamp = inputs()
    cross = json.loads((PUB/"reviews/R189/cross.json").read_bytes())
    with (PUB/"reviews/R192/pairing.csv").open(encoding="utf8", newline="") as f:
        pairs = {(int(r["k"]), r["axis"]):r for r in csv.DictReader(f) if
                 (r["width_m"], r["outer"], r["inner"]) == ("128", "clean", "guard")}
    with (PUB/"records/E038/trials.csv").open(encoding="utf8", newline="") as f:
        rows = {(int(r["k"]), r["mask"], r["method"]):r for r in csv.DictReader(f)
                if r["width_m"] == "128" and r["mask"] in TAGS.values()}
    require(len(pairs) == 30 and len(rows) == 120, "reference coverage")
    return dict(checks=checks, published=stamp["published"], pairs=pairs, rows=rows,
                audit={(p["k"], p["w"]):p for p in stamp["panels"]},
                cross={(p["k"], p["width"]):p for p in cross["results"]})


def old_masks(k, w, masks, refs):
    doc = json.loads(panel_path(k, w).read_bytes())
    ref = refs["cross"][k, w]
    require((k, w) == (doc["k"], doc["width"]), "E038 window")
    for s, tag in TAGS.items():
        ix = places(masks[s])
        rec = next(g["mask"] for g in doc["groups"] if g["tag"] == tag)
        require(dict(n=len(ix), quadrants=quad(ix), digest=digest(ix), bits=masks[s]) == rec,
                "published mask", k, w, s)
    require(ref["n"] == len(places(masks["C"])) and ref["common"] == len(places(masks["J"]))
            == refs["audit"][k, w]["diagnostics"]["cross_width"] and (w == 128 or not ref["common"]),
            "cross-width count", k, w)
    return doc


def validate(data, refs):
    k = data["k"]
    require(k in KS and set(data) == {"k", "w64", "w128", "anchor_n", "anchor_error",
                                     "masks", "moments"}, "panel schema")
    for w in (64, 128):
        ref = refs["audit"][k, w]
        require(data["w"+str(w)] == dict(tau=ref["fold"]["t"], history_gap=ref["history_gap"],
                    dense_gap=ref["gaps"], lines=ref["lines"], joint=refs["cross"][k, w]["common"])
                and min(ref["gaps"]+ref["history_gap"]) >= 0, "geometry receipt", k, w)
    require(data["w64"]["joint"] == 0 and data["anchor_n"] == ref["old_tested"] and
            0 <= data["anchor_error"] < 1e-9, "anchor receipt", k)
    doc = old_masks(k, 128, data["masks"], refs)
    edges, counts = graph(data["masks"])
    require(set(edges) == set(data["moments"]), "edge labels")
    for axis in AXES:
        rec = refs["pairs"][k, LABELS[axis]]
        vals = counts["CH"+axis]
        require([vals[x] for x in ("outer", "inner", "D", "shared")] ==
                [int(rec[y]) for y in ("n1", "n2", "eligible_pair_sites", "shared")],
                "R192 old edges", k, axis)
    scores = {t:score(e, data["moments"][t]) for t, e in edges.items()}
    errs = dict(anchor=data["anchor_error"], moment=0., corr=0.)
    for s, tag in TAGS.items():
        g = next(g for g in doc["groups"] if g["tag"] == tag)
        for j, face in enumerate(FACES):
            u, v, *c = g["moments"][face]
            row = refs["rows"][k, tag, face[0]]
            for i, (axis, label) in enumerate(LABELS.items()):
                t = s+axis
                z = scores[t]
                cur = data["moments"][t][j]
                err = max(abs(cur[0]-u), abs(cur[1]-v), abs(cur[2]-c[i]))
                errs["moment"] = max(errs["moment"], err)
                require(err <= 1e-12 and z["n"] == int(row["n"]) and z["space"] == int(row["eligible"])
                        and z[face[0]+"_ok"] == int(row[label+"_ok"])
                        and (min(u, v)**.5 >= .003) == (min(cur[:2])**.5 >= .003), "E038", k, t, face)
                for actual, name in ((z[face], face[1]+"_"+label), (z[face[0]], label)):
                    require((actual is None) == (row[name] == "NA"), "E038 missing", k, t, name)
                    if actual is not None:
                        errs["corr"] = max(errs["corr"], abs(actual-float(row[name])))
    require(errs["corr"] <= 1e-9, "E038 scores", k)
    return scores, errs


def text_json(o):
    return (json.dumps(o, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:"NA" if v is None else v for k, v in row.items()})
    return buf.getvalue().encode()


def fraction(a, b):
    return a/b if b else None


def exposure(c):
    return dict(**c, kept_of_old=fraction(c["D"], c["outer"]),
                kept_of_inner=fraction(c["D"], c["inner"]),
                unchanged_of_inner=fraction(c["shared"], c["inner"]))


def bundle(records, refs):
    require(sorted(records) == list(KS), "window set")
    tab, checks, out = {}, {}, {}
    counts, trials, maps = [], [], []
    for k in KS:
        data = records[k]
        require(data["k"] == k, "order")
        tab[k], checks[k] = validate(data, refs)
        edges, m = graph(data["masks"])
        for key, val in m.items():
            counts.append(dict(k=k, change=key[:2], axis=key[2], **exposure(val)))
        for name, (a, b) in edges.items():
            attr = dict(k=k, relation=name)
            maps.append(dict(**attr, n=len(a), src=" ".join(map(str, quad(a))),
                             dst=" ".join(map(str, quad(b))), sha256=digest(np.column_stack((a, b)))))
            trials.append(dict(**attr, **tab[k][name]))
        out[HERE/f"panels/k{k+7:02d}.json"] = text_json(data)
    result = {p:decisions(tab, p) for p in PAIRS}
    baseline = json.loads((PUB/"records/E038/summary.json").read_bytes())["w128"]
    support = {}
    for s in BASE:
        z = [tab[k][s+"I"] for k in KS]
        ns = [i["n"] for i in z]
        support[s] = dict(total=sum(ns), n_min=min(ns), n_max=max(ns), space=sum(i["space"] for i in z))
        if s in TAGS:
            old = baseline[TAGS[s]]
            require(old["total"] == support[s]["total"], "old total")
            for pair in PAIRS:
                a, b = result[pair]["reordered"][s], old["pairs"][pair]
                require((a["gate"] == "pass") == b["carry"], "old conclusion")
                for t in LABELS.values():
                    require(a[t]["common"] == b[t]["common"] and a[t]["up_all"] == b[t]["up"]
                            and abs(a[t]["all"]-b[t]["all"]) <= 1e-9, "old contrast", s, t, pair)
    require(support["J"]["total"] == 4899, "R189 total")
    pooled = {}
    for change in CHANGES:
        for axis in AXES:
            group = [r for r in counts if r["change"] == change and r["axis"] == axis]
            pooled[change+axis] = exposure({s:sum(r[s] for r in group) for s in
                                         ("outer", "inner", "D", "R", "xor", "shared", "bridge_self")})
    summary = dict(role="posthoc_primary_A", faces=FACES, windows=15, support=support, pooled=pooled,
                   w64_joint=0, anchors=sum(r["anchor_n"] for r in records.values()),
                   max_error={s:max(v[s] for v in checks.values()) for s in checks[0]},
                   pairs=result)
    out.update({OUT/"summary.json":text_json(summary), OUT/"edges.csv":csv_bytes(counts),
                OUT/"maps.csv":csv_bytes(maps), OUT/"trials.csv":csv_bytes(trials)})
    def names(d):
        return {p.relative_to(ROOT).as_posix():h for p, h in d.items()}
    code = {HERE/f:sha256((HERE/f).read_bytes()).hexdigest()
            for f in ("core.py", "measure.py", "replay.py", "test_core.py")}
    out[OUT/"manifest.json"] = text_json(dict(base="8e470a51b", protocol_commit="c87432b",
        inputs=names(refs["checks"] | code), outputs=names({p:sha256(o).hexdigest() for p,o in out.items()})))
    return out


if __name__ == "__main__":
    docs = {k:json.loads((HERE/f"panels/k{k+7:02d}.json").read_bytes()) for k in KS}
    products = bundle(docs, references())
    for file, body in products.items():
        require(file.read_bytes() == body, "archive differs", file.name)
    print("E039 public replay PASS", len(products), "files", sha256(products[OUT/"manifest.json"]).hexdigest())
