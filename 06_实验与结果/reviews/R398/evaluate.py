"""Fixed domains, direct and reloaded scores. No input to the predictors."""
import csv
from pathlib import Path
import runpy
import sys

import numpy as np
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
prediction = runpy.run_path(str(HERE/"predict.py"))


def boundaries(mask):
    result = np.zeros_like(mask, bool)
    for a in (0, 1):
        head = np.moveaxis(mask, a, 0)
        used = head[:-1] != head[1:]
        out = np.moveaxis(result, a, 0)
        out[:-1] |= used
        out[1:] |= used
    return expand(result)


def expand(mask):
    return nd.distance_transform_edt(~mask) <= 3 if mask.any() else mask


def regions(pair, d, visible):
    h, w = d.shape
    known = pair.known
    H = ~known
    rows, cols = np.indices(d.shape)
    distance = nd.distance_transform_edt(H) if known.any() else np.full(d.shape, np.inf)
    near = distance <= 4
    jumps = np.zeros_like(H)
    for a in (0, 1):
        z = np.moveaxis(d, a, 0)
        edge = abs(np.diff(z, axis=0)) > 1.
        side = np.moveaxis(jumps, a, 0)
        side[1:] |= edge
        side[:-1] |= edge
    dx = np.diff(d, axis=1)
    slope = np.zeros_like(H)
    slope[:, 1:-1] = ((dx[:, :-1]*dx[:, 1:] > 0)
                      & (np.minimum(abs(dx[:, :-1]), abs(dx[:, 1:])) >= .01)
                      & (np.maximum(abs(dx[:, :-1]), abs(dx[:, 1:])) <= .5))
    # Both jump neighbors must be lower than this point, with a close entry/exit.
    step = []
    for s in (-1, 1):
        inward = np.zeros_like(H)
        for k in range(1, 9):
            other = np.roll(d, s*k, axis=1)
            adjacent = np.roll(d, s*(k-1), axis=1)
            inward |= ((cols-s*k >= 0) & (cols-s*k < w)
                       & (adjacent-other > 1.) & (d-other >= 1.))
        step.append(inward)
    slope_band = step[0] & step[1]
    I = pair.left
    inner = (rows >= 2) & (cols >= 2) & (rows < h-2) & (cols < w-2)
    flat = (nd.uniform_filter(I**2, 5)-nd.uniform_filter(I, 5)**2 < .005**2) & inner
    avg = lambda z: nd.uniform_filter(z, (3, 9))
    a, a2 = avg(I), avg(I**2)
    rep = np.zeros_like(H)
    for k in range(3, 13):
        b, b2 = np.roll(a, k, axis=1), np.roll(a2, k, axis=1)
        num = avg(I*np.roll(I, k, axis=1))-a*b
        va, vb = a2-a*a, b2-b*b
        positive = ((va > .025**2) & (vb > .025**2) &
                    (num > .98*np.sqrt(np.maximum(0., va*vb))))
        positive &= ((cols >= k+4) & (cols < w-4) & (rows > 0) & (rows < h-1))
        rep |= positive | np.roll(positive, -k, axis=1)
    inside = (cols-d >= 0) & (cols-d <= w-1)
    z = pair.k/d
    correct = known & (abs(pair.k/pair.old-z) <= .010)
    risky = known & (abs(pair.old-d) > 2.)
    return dict(all=np.ones_like(H), O=known, O_good=correct, O_bad=risky, H=H,
                near=H & near, far=H & ~near, shared=H & visible, hidden=H & ~visible,
                occluded=H & ~visible & inside, out=H & ~inside,
                border=H & boundaries(visible), jump=H & expand(jumps), slope=H & slope,
                step=H & slope_band, flat=H & flat, repeat=H & rep & (distance <= 10),
                texture=H & visible & ~rep & ~flat)


def point(row, mask, depth, truth, k):
    error = abs(depth[mask]-truth[mask])*1000
    ok = np.isfinite(error)
    dif = abs(k/depth[mask][ok]-k/truth[mask][ok])
    return dict(**row, n=mask.sum(), ans=ok.sum(), mm10=(error <= 10).sum(),
                mm50=(error <= 50).sum(), over100=(error > 100).sum(),
                capped_mm=np.minimum(np.where(ok, error, 100.), 100.).sum(),
                sum_mm=error[ok].sum(), px05=(dif <= .5).sum(),
                px1=(dif <= 1.).sum(), sum_px=dif.sum())


def edge(row, mask, diff, pred):
    truth = diff[mask]
    guess = pred[mask]
    valid = np.isfinite(guess)
    big = abs(truth) > 10
    err = abs(truth-guess)
    return dict(**row, n=mask.sum(), ans=valid.sum(), mm10=(err <= 10).sum(),
                capped_mm=np.minimum(np.where(valid, err, 100.), 100.).sum(),
                big=big.sum(), lost=(big & ~valid).sum(),
                flat_flip=(big & (truth*guess <= 0)).sum(),
                big_cost=np.minimum(np.where(valid, err, 100.), 100.)[big].sum())


def optics(pair, table, name):
    common = {}
    for eye, a in (("left", "alpha"), ("right", "ra")):
        common[eye] = np.logical_and.reduce([e[a] >= .5 for e in table.values()])
    for arm, e in table.items():
        item = dict(case=name, arm=arm, kernels=e["kernels"], bytes=e["stored"],
                    min_eig=e["eig"], reload=e["gap"])
        for eye, frame, alpha in (("left", "image", "alpha"), ("right", "right", "ra")):
            absolute = abs(getattr(pair, eye)-e[frame])
            support = e[alpha] >= .5
            fixed = common[eye]
            shared = support & (table["classic"][alpha] >= .5)
            item.update({eye+"_vs_classic": shared.sum(),
                         eye+"_vs_classic_sum": absolute[shared].sum(),
                         eye+"_ref_sum": abs(getattr(pair, eye)-table["classic"][frame])[shared].sum()})
            item.update({eye+"_n": support.size, eye+"_mae": absolute.mean(),
                         eye+"_covered": support.sum(), eye+"_covered_sum": absolute[support].sum(),
                         eye+"_common": fixed.sum(), eye+"_common_sum": absolute[fixed].sum()})
        yield item


def rows_for_case(name, data, table, tally):
    pair = prediction["inputs"](data)
    d = np.asarray(data["d"], float)
    visible = np.asarray(data["visible"], bool)
    tags = np.asarray(data["tag"])
    assert d.shape == visible.shape == tags.shape == pair.left.shape
    assert np.isfinite(d).all() and np.all((d >= 2-1e-8) & (d <= 18+1e-8))
    truth = pair.k/d
    parts = regions(pair, d, visible)
    H, O = parts["H"], parts["O"]
    tally["photo"].extend(optics(pair, table, name))
    _, x = np.indices(H.shape)
    anchor_test = (np.indices(H.shape)[0] >= 4) & (np.indices(H.shape)[0] < H.shape[0]-4)
    anchor_test &= (x >= 4) & (x < H.shape[1]-4) & (x % 2 == 0)
    anchor_test &= (np.indices(H.shape)[0] % 2 == 0) & parts["O_bad"]
    for arm, result in table.items():
        support = result["support"]
        if support is not None:
            tally["admission"].append(point(dict(case=name, arm=arm, region="evidence"),
                                              support & H, result["state"], truth, pair.k))
        if result["quality"] is not None:
            ind = np.flatnonzero(H)
            rank = np.argsort(-result["quality"].flat[ind], kind="stable")
            top = np.zeros_like(H)
            top.flat[ind[rank[:(len(rank)+1)//2]]] = True
            tally["admission"].append(point(dict(case=name, arm=arm, region="half"),
                                              top, result["state"], truth, pair.k))
        baseline = abs(pair.old[O]-d[O])
        new = abs(pair.k/result["state"][O]-d[O])
        audit = result["audit"]
        old_depth = pair.k/pair.old[O]
        change = abs(old_depth-result["state"][O])
        tally["impact"].append(dict(case=name, arm=arm, O=O.sum(),
            unanswered=np.isnan(new).sum(), worse=((new-baseline) > .5).sum(),
            changed=(change > 1e-8).sum(),
            old_bad_tested=anchor_test.sum() if audit is not None else 0,
            passed_bad=(anchor_test & audit).sum() if audit is not None else 0))
        if result["source"] is not None:
            for group in range(6):
                mask = (result["source"] == group) & H
                tally["admission"].append(point(dict(case=name, arm=arm, region=f"slot{group}"),
                                                  mask, result["state"], truth, pair.k))
        if arm == "group_sparse":
            mask = ~np.isfinite(result["raw"]) & np.isfinite(result["state"]) & H
            tally["admission"].append(point(dict(case=name, arm=arm, region="leak"),
                                              mask, result["state"], truth, pair.k))
        for stage, depth in (("center", pair.k/result["raw"]), ("field", result["state"])):
            key = dict(case=name, arm=arm, stage=stage)
            for tag, mask in parts.items():
                tally["points"].append(point(dict(**key, region=tag), mask, depth, truth, pair.k))
            if stage == "field":
                for tag in np.unique(tags):
                    tally["labels"].append(point(dict(**key, region=int(tag)),
                                                  (tags == tag) & H, depth, truth, pair.k))
            for axis, dy, dx in (("x4", 0, 4), ("y1", 1, 0)):
                a = (slice(None, -dy or None), slice(None, -dx or None))
                b = (slice(dy, None), slice(dx, None))
                real = 1000*(truth[b]-truth[a])
                synthetic = 1000*(depth[b]-depth[a])
                masks = {"all": parts["all"][a],
                         "high": abs(pair.left[b]-pair.left[a]) >= 40/255}
                for tag in ("H", "O", "O_good", "step", "slope"):
                    masks[tag] = parts[tag][a] & parts[tag][b]
                for tag, mask in masks.items():
                    tally["edges"].append(edge(dict(**key, region=tag, axis=axis),
                                               mask, real, synthetic))
    for a, b in (("group", "classic"), ("group", "group_plane"), ("group", "group_open"),
                 ("group", "group_local"), ("group", "group_screen"), ("group", "pin"), ("vab", "clear"),
                 ("v2", "v2plane"), ("v2", "v2wide"), ("v2", "v2small")):
        raw, earlier = table[a]["raw"], table[b]["raw"]
        ca = abs(table[a]["state"]-truth) <= .010
        cb = abs(table[b]["state"]-truth) <= .010
        new = H & np.isfinite(raw) & np.isfinite(earlier)
        tally["paired"].append(dict(case=name, method=a, control=b,
            different_domain=(H & (np.isfinite(raw) != np.isfinite(earlier))).sum(),
            changed=(new & (abs(raw-earlier) > 1e-6)).sum(),
            gained=(H & ca & ~cb).sum(), lost=(H & cb & ~ca).sum()))


def aggregate(rows):
    """Retain sufficient statistics over scenes. No per-scene ratio averaging."""
    totals = {}
    for item in rows:
        if "case" not in item:
            raise AssertionError("missing group")
        labels = {k: v for k, v in item.items() if isinstance(v, str) and k != "case"}
        key = tuple(labels.items())
        result = totals.setdefault(key, dict(case="TOTAL", **labels))
        for k, v in item.items():
            if k != "case" and k not in labels:
                result[k] = result.get(k, 0)+v
    return list(totals.values())


def compare(path, records, freeze):
    clean = [{k: format(v, ".11g") if isinstance(v, (float, np.floating)) else str(v)
              for k, v in row.items()} for row in records]
    if freeze:
        with path.open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(clean[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(clean)
    with path.open(encoding="utf-8", newline="") as f:
        for a, b in zip(csv.DictReader(f), clean, strict=True):
            assert a.keys() == b.keys()
            for key, text in a.items():
                if text == b[key]:
                    continue
                if key not in ("capped_mm", "sum_mm", "sum_px", "big_cost", "min_eig", "mae_px", "p90_px",
                               "reload") and not key.endswith(("_sum", "_mae")):
                    raise AssertionError((path.name, key, text, b[key]))
                assert np.isclose(float(text), float(b[key]), rtol=1e-7, atol=1e-9), (key, a, b)


def designed(name, data, table, tallies, serial):
    """Additional tests previously specified by the generator author."""
    pair = prediction["inputs"](data)
    y, x = np.indices(pair.left.shape)
    d = np.asarray(data["d"])
    valid = np.asarray(data["visible"]) & ~pair.known
    tag = data["tag"]
    Q = (x >= 48) & (x < 96) & (y >= 12) & (y < 52)
    K = (x >= 60) & (x < 84) & (y >= 22) & (y < 42)
    region = dict(U=valid, Q=Q & valid, K=K & valid)
    if name == "fins":
        for k in (3, 4, 5):
            region[f"fin{k}"] = valid & (tag == k)
            region[f"inner{k}"] = region[f"fin{k}"] & (y >= 18) & (y < 46)
    if name in ("tilt", "tilt_shift"):
        region["patch"] = valid & (x >= 27) & (x < 33) & (y >= 27) & (y < 33)
    if name == "tilt_shift":
        region["isolated"] = pair.known & (pair.old < d-2.)
        region["cluster"] = pair.known & (pair.old > d+2.)
    fields = {k: pair.k/r["state"] for k, r in table.items()}
    for width in (9, 1):
        costs = []
        for j in range(2, 19):
            error = (pair.left-np.roll(pair.right, j, axis=1))**2
            value = nd.uniform_filter(error, (5, width), mode="constant")
            value[(x < j+width//2) | (x >= x.shape[1]-width//2)
                  | (y < 2) | (y >= y.shape[0]-2)] = np.inf
            costs.append(value)
        score = np.stack(costs)
        fields[f"ssd{width}"] = np.where(np.isfinite(np.min(score, axis=0)),
                                          np.argmin(score, axis=0)+2., np.nan)
    for branch, pred in fields.items():
        for label, mask in region.items():
            err = abs(pred[mask]-d[mask])
            available = err[np.isfinite(err)]
            tallies.append(dict(case=f"S{serial}", arm=branch, region=label,
                                n=len(err), ans=len(available), px1=(available <= 1.).sum(),
                                mae_px=available.mean() if len(available) else "",
                                p90_px=np.percentile(available, 90) if len(available) else ""))


def indistinguishable(scenes, sealed):
    for first, second in (("matte", "matte_rise"), ("weave", "weave_lip")):
        a, b = scenes[first], scenes[second]
        for key in prediction["INPUTS"]:
            assert np.array_equal(a[key], b[key], equal_nan=True)
        core = a["tag"] == 2
        assert core.sum() == 480 and np.all(a["visible"][core] & b["visible"][core])
        assert np.all(np.isnan(a["old"][core])) and np.all(b["d"][core]-a["d"][core] == 6)
        for method, result in sealed[first].items():
            for key in ("raw", "state", "right", "image", "alpha", "ra"):
                assert np.array_equal(result[key], sealed[second][method][key], equal_nan=True)
            d = a["f"]*a["B"]/result["state"][core]
            ans = np.isfinite(d)
            errors = [abs(d[ans]-obj["d"][core][ans]) for obj in (a, b)]
            assert sum(np.sum(e <= 1) for e in errors) <= ans.sum()
            assert sum(e.sum() for e in errors) >= 6.*ans.sum()-1e-8
        print(first, second, "paired inputs, deterministic outputs and ambiguity verified")


def score(records, sealed, freeze):
    indistinguishable(records, sealed)
    controls = []
    result = {k: [] for k in ("points", "edges", "photo", "labels", "paired", "impact", "admission")}
    for serial, (name, obs) in enumerate(sealed.items(), 1):
        rows_for_case(f"S{serial}", records[name], obs, result)
        designed(name, records[name], obs, controls, serial)
    compare(HERE/"controls.csv", controls, freeze)
    for key, table in result.items():
        rows = table
        if key not in ("photo", "labels"):
            rows = aggregate(table)
            if key == "points":
                rows += [x for x in table if x["region"] in ("H", "O", "O_good")]
            if key == "edges":
                rows += [x for x in table if x["stage"] == "field" and
                         x["region"] in ("H", "O_good") and x["axis"] == "x4"]
            if key in ("paired", "impact"):
                rows += table
        compare(HERE/(key+".csv"), rows, freeze)
        print(key, len(rows), "rows verified")


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--freeze"]):
        raise SystemExit("enable assertions, optional --freeze")
    scenes = runpy.run_path(str(HERE/"independent"/"scenes.py"))["make"]()
    sealed = prediction["seal"](scenes)
    score(scenes, sealed, bool(sys.argv[1:]))
    import psutil
    mem = psutil.Process().memory_info()
    print("current or peak RSS MiB", getattr(mem, "peak_wset", mem.rss)/1024**2, flush=True)


if __name__ == "__main__":
    main()
