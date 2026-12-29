"""Write-once aggregate tables from the sealed E062 artifacts, with no training imports."""
import argparse
import csv
import io
from pathlib import Path

from source338 import HERE, ARMS, np, inputs, lock, verify333, require
from roots338 import STATE, TURNS, near, trace, roots, labels
from photo338 import geometry, audit


def errors(s, views, a):
    i, j = a.pairs
    result = dict(point={}, x4={})
    z = s.z[a.y, a.x]
    for name, v in views.items():
        pos = v.z[a.y, a.x]
        ok = v.ok[a.y, a.x]
        result["point"][name] = np.where(ok, abs(pos-z)*1000, np.nan)
        result["x4"][name] = np.where(ok[i] & ok[j], abs((pos[j]-pos[i])-(z[j]-z[i]))*1000, np.nan)
    return result


def groups(flags, pairs, points):
    i, j = pairs
    at = flags["state"]
    known = at >= 0
    complete = known if points else known[i] & known[j]
    yield "all", "all", np.ones(len(complete), bool), None
    for label, flag in flags.items():
        if label in ("rotation", "state"):
            continue
        exposed = flag if points else flag[i] | flag[j]
        yield label, "yes", exposed, int((flag[i] & flag[j]).sum()) if not points else None
        yield label, "no", complete & ~exposed, None
        yield label, "unknown", ~complete & ~exposed, None
    if points:
        for idx, name in enumerate(("no_root", *STATE)):
            yield "state", name, at == idx-1, None
    rot = flags["rotation"]
    # For an edge, report unsupported or extinct first; otherwise the larger root mean.
    if not points:
        low = np.minimum(rot[i], rot[j])
        rot = np.where(low < 2, low, np.maximum(rot[i], rot[j]))
    for idx, name in enumerate(TURNS):
        yield "angle", name, rot == idx, None


def cap(arr):
    return np.minimum(np.where(np.isfinite(arr), arr, 1000.), 1000.)


def loss(arm, unit, data, flags, pairs):
    for exposure, group, mask, both in groups(flags, pairs, unit == "point"):
        n = int(mask.sum())
        row = dict(arm=arm, unit=unit, exposure=exposure, group=group, n=n, double_hit=both)
        if n:
            a, old, init, fixed = [data[key][mask] for key in (arm, "sgbm", "init", "fixed")]
            live = np.isfinite(a)
            require(np.isfinite(old).all(), "raw")
            row.update(missing=int((~live).sum()), mae_mm=a.mean() if live.all() else None,
                       cap_mm=cap(a).mean(), sgbm_mm=old.mean(),
                       control_bad=int(((fixed > old) | ~np.isfinite(fixed)).sum()),
                       control_change=(cap(fixed)-cap(old)).mean())
            for key, ref in (("raw", old), ("init", init), ("fixed", fixed)):
                valid = np.isfinite(ref)
                # Comparisons need a baseline. A missing target counts as a failure.
                row[key+"_valid"] = int(valid.sum())
                row[key+"_bad"] = int((valid & (~live | (a > ref))).sum())
                row[key+"_better"] = int((valid & live & (a < ref)).sum())
                row[key+"_rate"] = row[key+"_bad"]/n if valid.all() else None
                row[key+"_change"] = (cap(a)-cap(ref)).mean()
        yield row


def examples(flags, data):
    a, fixed = data["adaptive"], data["fixed"]
    known = flags["state"] >= 0
    use = np.isfinite(a) & np.isfinite(fixed)
    for case, mask in (("no_local_event_worse", known & ~flags["near_event"] & use & (a > fixed)),
                       ("near_split_better", flags["any_split"] & use & (a < fixed))):
        row = dict(case=case, count=mask.sum(), ge10mm=int((mask & (abs(a-fixed) >= 10)).sum()))
        if mask.any():
            k = np.flatnonzero(mask)[0]
            row.update(fixed_mm_floor=int(fixed[k]), adaptive_mm_floor=int(a[k]))
        yield row


def encode(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v, ".13g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return buffer.getvalue().encode()


def execute(run, polar, r333):
    seal = lock(run)
    scene, views = inputs(seal, polar)
    if r333:
        verify333(r333, scene, views)
    tables = dict(geometry=geometry(scene, views), roots=[], loss=[])
    print("main fine coarse", int(scene.main.sum()), int(scene.fine.sum()), int(scene.coarse.sum()))
    tables["photo"], tables["cases"] = audit(scene, views)
    for arm in ARMS:
        t = trace(seal, arm)
        if arm == "fixed":
            grid = t.grid.copy()
            a = near(grid, scene.fine, len(t.num))
            e = errors(scene, views, a)
        require(np.array_equal(grid, t.grid), "same initial grid")
        flags = labels(t, a)
        tables["roots"].extend(roots(arm, t, a))
        for unit, data in e.items():
            tables["loss"].extend(loss(arm, unit, data, flags, a.pairs))
        if arm == "adaptive":
            tables["cases"].extend(examples(flags, e["point"]))
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("polar", type=Path)
    p.add_argument("--r333", type=Path, help="Optional geometry333.py at b6797186")
    p.add_argument("--write", action="store_true", help="Only create missing tables")
    opt = p.parse_args()
    result = execute(opt.run.resolve(), opt.polar.resolve(), opt.r333)
    for name, records in result.items():
        file = HERE/(name+".csv")
        contents = encode(records)
        if opt.write and not file.exists():
            with file.open("xb") as f:
                f.write(contents)
        require(file.read_bytes().replace(b"\r\n", b"\n") == contents, name)
        print(name, len(records), "OK")
