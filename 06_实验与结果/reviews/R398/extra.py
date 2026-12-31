"""Frozen extra evaluation. Sufficient statistics, no retinal arrays written."""
from pathlib import Path
import runpy
import sys
from time import perf_counter
import numpy as np
from scipy.ndimage import label

HERE = Path(__file__).resolve().parent
score = runpy.run_path(str(HERE/"evaluate.py"))
lab = score["prediction"]
core = lab["gs"]
import gap82_carve as carve


def solve(pair):
    start = perf_counter()
    dense, routes = carve.reconstruct(pair, lab["classic"])
    t1 = perf_counter()
    dense["wide_classic"] = carve._pack(pair, dense["classic"]["d"], .55)
    for name, d in core.interpolation(pair.old).items():
        dense[name] = core._pack(pair, d)
    dense["old"] = core._pack(pair, pair.old)
    initial = core.candidates(pair, lab["classic"])
    for arm in ("group", "pin", "group_sparse", "vab", "v2"):
        dense[arm] = initial[arm]
    rows = {}
    for name, entry in dense.items():
        left, right, gap, eig, n, size = lab["readback"](pair, entry["state"])
        rows[name] = dict(arm=name, raw=entry["d"], state=left[2], image=left[0], alpha=left[1],
                          right=right[0], ra=right[1], gap=gap, eig=eig, kernels=n, stored=size)
    print("additional candidates incl. 2 stereo calls / all incl. old routes and replay",
          round(t1-start, 3), round(perf_counter()-start, 3), flush=True)
    return rows, routes


def masks(pair, data, routes, old):
    d, visible = data["d"], data["visible"]
    base = score["regions"](pair, d, visible)
    occluded = base["occluded"]
    wide = np.zeros_like(occluded, bool)
    for y, pixels in enumerate(occluded):
        labels, _ = label(pixels)
        size = np.bincount(labels)
        wide[y] = (labels > 0) & (size[labels] >= 4)
    a, b = d[:, 1:-1]-d[:, :-2], d[:, 2:]-d[:, 1:-1]
    steep = np.zeros_like(wide)
    steep[:, 1:-1] = (abs((a+b)/2.) >= .15) & (abs(a) <= 1) & (abs(b) <= 1)
    flat = np.zeros_like(wide)
    flat[:, 1:-1] = (abs(a) < 1e-6) & (abs(b) < 1e-6)
    fail = ~(abs(old-pair.k/d) <= .010)
    keep = ("O", "O_good", "H", "all", "near", "far", "occluded", "step", "shared", "hidden")
    table = {k: base[k] for k in keep}
    table.update(steep=wide & steep, level=flat & occluded, failed_free=fail & base["step"] & routes["free"],
                 outside=base["H"] & ~base["step"], kept=base["H"] & ~fail)
    table.update({k: t & base["H"] for k, t in routes.items()})
    for key in ("take_b", "bridge"):
        table[key+"_steep"] = table[key] & table["steep"]
        table[key+"_flat"] = table[key] & table["level"]
    return table


def analyze(records, answers):
    tables = {n: [] for n in ("extra", "heights", "images", "actions", "zones")}
    for serial, (name, (rows, routes)) in enumerate(answers.items(), 1):
        data = records[name]
        key = f"T{serial}"
        pair = lab["inputs"](data)
        d, tag = data["d"], data["tag"]
        truth = pair.k/d
        assert truth.shape == pair.left.shape == tag.shape and np.all((d >= 2-1e-8) & (d <= 18+1e-8))
        old = rows["classic"]["state"]
        regions = masks(pair, data, routes, old)
        tables["images"].extend(score["optics"](pair, rows, key))
        for arm, entry in rows.items():
            z = entry["state"]
            prior = pair.k/old
            new = pair.k/z
            error = abs(z-truth)
            lost = (abs(old-truth) <= .010) & ~(error <= .010)
            gained = ~(abs(old-truth) <= .010) & (error <= .010)
            degrade = (abs(prior-d) <= 1.) & ~(abs(new-d) <= 1.)
            H = regions["H"]
            numer = H & (abs(new-prior) > 1e-6)
            outside = regions["outside"]
            tables["actions"].append(dict(case=key, arm=arm,
                changed=numer.sum(), helped=(H & gained).sum(), hurt=(H & lost).sum(),
                lost_old=(regions["O_good"] & ~(error <= .010)).sum(),
                off_fail=(outside & degrade).sum(), off_n=outside.sum(),
                hidden_change=(regions["occluded"] & numer).sum(),
                safe_change=(numer & routes["certified"]).sum()))
            for block, mask in regions.items():
                tables["extra"].append(score["point"](dict(case=key, arm=arm, region=block),
                                                       mask, z, truth, pair.k))
            for code in np.unique(tag):
                tables["zones"].append(score["point"](dict(case=key, arm=arm, region=int(code)),
                                                       H & (tag == code), z, truth, pair.k))
            for axis, dim, gap in (("x4", 1, 4), ("y1", 0, 1)):
                a = (slice(None), slice(None, -gap)) if dim else (slice(None, -gap), slice(None))
                b = (slice(None), slice(gap, None)) if dim else (slice(gap, None), slice(None))
                for label1 in ("all", "H", "O", "O_good"):
                    mask = regions[label1][a] & regions[label1][b]
                    tables["heights"].append(score["edge"](
                        dict(case=key, arm=arm, region=label1, axis=axis), mask,
                        1000*(truth[b]-truth[a]), 1000*(z[b]-z[a])))
        assert np.array_equal(rows["bridge"]["raw"], rows["bridge_screen"]["raw"])
    return tables


def paired(data, results):
    """Independent designer's extra conditions. No change to the solve path."""
    output = []
    a, b, c, d = data.values()
    for r in data.values():
        assert np.isfinite(r["old"]).sum() == 1920
    for k in ("old", "d", "visible", "tag", "cx", "cy", "f", "B"):
        assert np.array_equal(a[k], b[k], equal_nan=True)
    distant = abs(np.indices(a["left"].shape)[0]-a["cy"]) >= 20
    for k in ("left", "right"):
        assert np.array_equal(a[k][distant], b[k][distant])
    for k in lab["INPUTS"]:
        assert np.array_equal(c[k], d[k], equal_nan=True)
    bg = (c["tag"] & 1) == 0
    joint = bg & c["visible"] & d["visible"]
    assert np.max(abs((d["d"]-c["d"])[joint]-4.674)) < 1e-10
    first, second, third, last = (r[0] for r in results.values())
    for method in third:
        for key in ("raw", "state", "alpha", "ra", "right", "image"):
            assert np.array_equal(third[method][key], last[method][key], equal_nan=True)
        estimate = c["f"]*c["B"]/third[method]["state"][joint]
        available = np.isfinite(estimate)
        left = abs(estimate-c["d"][joint])[available]
        right = abs(estimate-d["d"][joint])[available]
        assert (left <= 1.).sum()+(right <= 1.).sum() <= available.sum()
        assert left.sum()+right.sum() >= 4.674*available.sum()-1e-8
    print("unresolvable pair, common background", joint.sum())
    for idx, (r, table) in enumerate(zip(data.values(), (first, second, third, last)), 1):
        ref = r["d"]
        old = r["old"]
        missing = np.isnan(old)
        wrong = abs(old-ref) > 1.
        correct = abs(old-ref) <= 1.
        if idx < 3:
            coremask = ((r["tag"] & 2) > 0) & r["visible"]
            edge = (r["tag"] & 4) > 0
            masks1 = dict(challenge=coremask & (missing | wrong), distant=distant)
            for tag, block in (("void", missing), ("wrong", wrong), ("correct", correct)):
                masks1[tag] = coremask & block
                masks1[tag+"_edge"] = coremask & block & edge
                masks1[tag+"_inside"] = coremask & block & ~edge
        else:
            masks1 = dict(front=~bg, joint=joint, joint_hole=joint & missing,
                          exclusive=r["visible"] & ~(c["visible"] & d["visible"]))
        for name, row in table.items():
            pred = r["f"]*r["B"]/row["state"]
            diff = abs(pred-ref)
            for region, mask in masks1.items():
                ok = mask & np.isfinite(pred)
                output.append(dict(case=f"T{idx}", arm=name, region=region, n=mask.sum(),
                    ans=ok.sum(), px1=(ok & (diff <= 1.)).sum(),
                    prior_lost=(correct & mask & ~(diff <= 1.)).sum(),
                    sum_px=diff[ok].sum()))
    return output


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--freeze"]):
        raise SystemExit("keep assertions on, optional --freeze")
    data = runpy.run_path(str(HERE/"holdout"/"scenes.py"))["make"]()
    results = {k: solve(lab["inputs"](v)) for k, v in data.items()}
    report = analyze(data, results)
    report['extra_pairs'] = paired(data, results)
    for k, table in report.items():
        rows = table
        if k in ("heights", "extra", "actions"):
            rows = score["aggregate"](table)
            rows += [x for x in table if x.get("region", "H") in ("H", "O_good", "occluded")]
        score["compare"](HERE/(k+".csv"), rows, bool(sys.argv[1:]))
        print(k, len(rows))
    import psutil
    mem = psutil.Process().memory_info()
    print("current or peak RSS MiB", getattr(mem, "peak_wset", mem.rss)/1024**2)


if __name__ == "__main__":
    main()
