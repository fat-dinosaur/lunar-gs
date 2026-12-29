"""R320. Entry requires a committed seal. No fitting or generation."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import (HERE, ROOT, LABELS, READ, CAM, CROP, files, hashes, lock, read, sha)
from check.recount import recount

OUT = ROOT / "score"
ZONES = ("all", "one", "both", "neither", "edge")
SOURCES = {"seed": "seed", "none": "seed", "panel": "panel", "pure": "panel",
           "witness": "witness", **{a: "witness" for a in READ}}
ORACLES = ("seed", "panel", "witness")


def committed(name, revision="HEAD"):
    raw = subprocess.check_output(["git", "show", f"{revision}:06_实验与结果/reviews/R320/{name}"],
                                  cwd=HERE)
    assert raw == (HERE/name).read_bytes().replace(b"\r\n", b"\n"), name
    return hashlib.sha256(raw).hexdigest()


def opened():
    assert __debug__
    committed("predict.py", "8525d637b0650dfd57d8fc3117d5f73cde3b78b5")
    committed("recovered.json", "8525d637b0650dfd57d8fc3117d5f73cde3b78b5")
    for name in ("PLAN.md", "identity.json", "seal.py"):
        committed(name, "d424db242e015636b69eaf0048bdf4fc6d0999bf")
    for name in ("predictions.json", "intake.json", "score.py", "check/recount.py"):
        committed(name)
    seals = json.loads((HERE/"predictions.json").read_text(encoding="ascii"))
    assert seals["donors"] == json.loads((HERE/"recovered.json").read_text(encoding="ascii"))
    assert seals["identity"] == lock() and seals["program"] == sha(HERE/"predict.py")
    assert seals["intake"] == sha(HERE/"intake.json")
    rows = json.loads((HERE/"intake.json").read_text(encoding="utf8"))["cases"]
    assert rows.keys() == seals["pred"].keys() == seals["donors"].keys()
    for sub in ("input", "ref", "donors", "pred"):
        assert sorted(rows) == [p.stem for p in files(sub)]
    for i in sorted(rows):
        def path(sub):
            return ROOT / sub / (i + ".npz")

        rec = seals["pred"][i]
        assert sha(path("input")) == rows[i]["input"] == rec["input"]
        assert sha(path("ref")) == rows[i]["ref"]
        assert sha(path("pred")) == rec["archive"]
        assert sha(path("donors")) == seals["donors"][i]["archive"]
        pred, obs, ref = (read(path(s)) for s in ("pred", "input", "ref"))
        assert hashes(pred) == rec["fields"]
        cam = {k: float(obs[k]) for k in CAM}
        assert set(ref) <= {"disparity", "visible", "edge"}
        if ("disparity" not in ref or ref["disparity"].shape != (56, 104)
                or not (np.isfinite(ref["disparity"]) & (ref["disparity"] > 0)).all()):
            raise ValueError("Unscorable complete reference: no partial substitute")
        yield i, pred, cam, ref


def cross(d, truth):
    p = np.pad(d, 1, mode="edge")
    labels = np.array([d, p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
    return np.take_along_axis(labels, abs(labels-truth).argmin(0)[None], axis=0)[0]


def pack(pred, cam, ref):
    d = {name: pred[name][CROP] for name in LABELS}
    truth = ref["disparity"][CROP]
    for name in ORACLES:
        d["oracle_"+name] = cross(d[name], truth)
    masks = {"all": np.ones_like(truth, bool)}
    if "visible" in ref:
        counts = ref["visible"].sum(axis=0)[CROP]
        for k, n in (("one", 1), ("both", 2), ("neither", 0)):
            masks[k] = counts == n
        assert sum(int(masks[k].sum()) for k in ("one", "both", "neither")) == 3264
    if "edge" in ref:
        masks["edge"] = ref["edge"][CROP].astype(bool)
    return d, masks, truth, np.full(truth.shape, cam["f"]*cam["b"])


def count(mask):
    return int(mask.sum())


def mean(a):
    return float(a.mean()) if a.size else None


def table(scene, cases):
    true, fb = (np.stack([c[j] for c in cases]) for j in (2, 3))
    maps = {key: np.stack([c[0][key] for c in cases]) for key in cases[0][0]}
    err = {k: abs(v-true) for k, v in maps.items()}
    fine, wrong, wbad = err["seed"] <= .5, err["seed"] > 1, err["witness"] > 1
    for zone in ZONES:
        if not all(zone in c[1] for c in cases):
            continue
        mask = np.stack([c[1][zone] for c in cases])
        good = fine & mask
        for a, d in maps.items():
            bad = err[a] > 1
            fixed, lost = count(mask & wrong & ~bad), count(mask & ~wrong & bad)
            assert count(mask & bad) == count(mask & wrong) - fixed + lost
            src = SOURCES.get(a, a.removeprefix("oracle_") if a.startswith("oracle_") else None)
            attrib = dict(source=src, unavailable=None, missed=None, broken=None,
                          donor_fixed=None, available_bad=None, donor_change=None, donor_near=None)
            if src:
                before, avail = err[src] > 1, err["oracle_"+src] <= 1
                assert (avail | bad).all()
                attrib.update(unavailable=count(mask & ~avail), missed=count(mask & before & avail & bad),
                              broken=count(mask & ~before & bad), donor_fixed=count(mask & before & ~bad),
                              available_bad=count(mask & before & avail), donor_change=count(mask & (d != maps[src])),
                              donor_near=count(mask & (d > maps[src])))
                assert count(mask & bad) == attrib["unavailable"]+attrib["missed"]+attrib["broken"]
            depth = abs(fb/d-fb/true)
            yield dict(scene=scene, area=zone, arm=a, n=count(mask), bad=count(mask & bad),
                       mae_px=mean(err[a][mask]), mae_m=mean(depth[mask]),
                       fixed=fixed, lost=lost, fine_n=count(good), fine_px=mean(err[a][good]),
                       fine_m=mean(depth[good]), fine_bad=count(good & bad),
                       fine_lost=count(good & (err[a] > .5)), changed=count(mask & (d != maps["seed"])),
                       nearer=count(mask & (d > maps["seed"])), w_fixed=count(mask & wbad & ~bad),
                       w_lost=count(mask & ~wbad & bad), **attrib)


def decision(rows, ids):
    index = {(r["scene"], r["area"], r["arm"]): r for r in rows}
    assert len(rows) == len(index)

    def val(a, key, zone="all", scene="pool"):
        return index.get((scene, zone, a), {}).get(key)

    def one(a, scene="pool"):
        return val(a, "mae_px", "one", scene)

    def fine(a):
        return val(a, "fine_px")

    def diff(a, b):
        return None if a is None or b is None else a-b

    def both(*criteria):
        return None if None in criteria else all(criteria)

    def lower(a, other, strict):
        if one(a) is None:
            return None
        x, y = ([val(b, "bad"), one(b), val(b, "bad", "one")] for b in (a, other))
        return all((i < j if strict else i <= j) for i, j in zip(x, y, strict=True))

    gates = []
    for a in READ:
        delta = diff(fine(a), fine("seed"))
        protect = delta <= .02 if delta is not None else None
        correct = lower(a, "reverse", False)
        transfer = both(protect, lower(a, "witness", True))
        strict = fine(a) <= fine("witness") if delta is not None else None
        integrated = rival = None
        if a == "main" and one("point") and delta is not None:
            integrated = (one(a) <= .95*one("point") and val(a, "bad") <= val("point", "bad")
                          and fine(a) <= fine("point"))
        if a == "rival" and delta is not None and one(a) is not None:
            rival = (val(a, "bad", "one") < val("witness", "bad", "one")
                     and val(a, "fine_bad") <= val("witness", "fine_bad"))
        gates.append(dict(arm=a, delta_fine=delta, protect=protect, stricter=strict, correction=correct,
                          joint=both(protect, correct), transfer=transfer, integration=integrated, rival_goal=rival))

    occluded = [s for s in ids if one("none", s) is not None]
    layout = len(occluded) == len(ids)-2 and len(occluded) >= 2 and one("none") is not None
    kernel, w = [], "witness"
    for other in ("none", "box2", "panel", "unseen"):
        wins = sum(one(w, i) < one(other, i) for i in occluded)
        delta = val(w, "bad")-val(other, "bad")
        df = diff(fine(w), fine(other))
        da = val(w, "mae_px")-val(other, "mae_px")
        ratio = one(w)/one(other) if one(other) else None
        raw = None
        if ratio is not None and df is not None:
            if other == "none":
                raw = ratio <= .90 and delta < 0 and df <= .02
            elif other == "box2":
                raw = ratio < 1 and delta < 0 and da < 0 and df <= 0
            else:
                raw = ratio <= .95 and delta < 0 and df <= 0
        single = both(raw, wins >= len(ids)-3 if layout else None) if other == "none" else raw
        kernel.append(dict(opponent=other, delta_bad=delta, delta_px=da, delta_fine=df, one_ratio=ratio,
                           wins=wins, one_scenes=len(occluded), layout_ok=layout, raw_pooled=raw, passed=single))
    return gates, kernel, both(*(r["passed"] for r in kernel))


def dump(name, rows):
    with (OUT/name).open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f"{v:.12f}" if isinstance(v, float) else v for k, v in r.items()})


def main():
    rows, ids, cases, audit = [], [], [], []
    for scene, pred, cam, ref in opened():
        ids.append(scene)
        c = pack(pred, cam, ref)
        cases.append(c)
        batch = list(table(scene, [c]))
        original = {(r["area"], r["arm"]): r for r in batch}
        independent = recount(pred, cam, ref)
        assert len(independent) == len(LABELS)*len(c[1])
        max_error = 0.
        for r in independent:
            row = original[r["area"], r["arm"]]
            for field, value in r.items():
                if isinstance(value, float):
                    gap = abs(value-row[field])
                    assert gap < 1e-12, (scene, field)
                    max_error = max(max_error, gap)
                else:
                    assert row[field] == value, (scene, field)
        rows.extend(batch)
        audit.append(dict(scene=scene, verified=len(independent), max_abs_difference=max_error,
                          arm_maps=len(LABELS), geometry_pixels=56*104))
    pooled = list(table("pool", cases))
    for r in pooled:
        per = [x for x in rows if (x["area"], x["arm"]) == (r["area"], r["arm"])]
        assert len(per) == len(cases)
        for key, v in r.items():
            if isinstance(v, int):
                assert sum(x[key] for x in per) == v
    rows.extend(pooled)
    gates, kernel, passed = decision(rows, ids)
    OUT.mkdir(exist_ok=False)
    dump("scores.csv", rows)
    dump("gates.csv", gates)
    dump("kernel.csv", kernel)
    result = dict(cases=len(ids), independent=audit, n=len(ids)*3264, rows=len(rows),
                  seal=sha(HERE/"predictions.json"), kernel_joint=passed,
                  nonempty={area: [r["scene"] for r in rows if r["arm"] == "seed" and r["area"] == area
                                   and r["scene"] != "pool" and r["n"]] for area in ZONES},
                  absent={s: sorted(set(ZONES)-set(c[1])) for s, c in zip(ids, cases, strict=True)})
    (OUT/"audit.json").write_text(json.dumps(result, sort_keys=True, indent=2)+"\n", encoding="ascii")
    print("verified", len(ids), len(rows), sum(a["verified"] for a in audit))
    print("main", gates[0], "kernel", passed)


if __name__ == "__main__":
    main()
