"""Independent R253 aggregation. Reads signed NPZs, never runs the matchers."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1] / "records"
ROOT = REC.parents[1]
PAIRS = [f"{site}_{light}" for site in "ABC" for light in (30, 270)]
TOPS = range(80, 1100, 192)
FACTORS = ("gx", "grad", "scan_mm", "resid")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(file):
    return json.loads(file.read_text("utf8"))


def verify(p, digest):
    with p.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, p.name)


def opened(p, digest):
    verify(p, digest)
    return np.load(p, allow_pickle=False)


def locks():
    history = {}
    lock = {}
    for exp, mode in [(49, "raw"), (51, "PC"), (52, "S")]:
        folder = REC / f"E0{exp}"
        m = load(folder / "manifest.json")
        for name, digest in m["inputs"].items():
            if name.endswith(("/scores.json", "/predictions.json", "/trial49.py", "/render41.py")):
                verify(ROOT / name, digest)
        verify(folder / "trials.csv", m["outputs"]["trials.csv"])
        lock[exp] = load(folder / "predictions.json")
        with (folder / "trials.csv").open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                if (row.get("init", "sgbm") == "sgbm" and row.get("view", "center") == "center"
                        and row["mode"] == mode and row["layer"] in ("all", "fine")):
                    history[row["pair"], mode, row["layer"]] = row
    lock[42] = load(REC / "E042/scores.json")
    lock[44] = load(REC / "E044/predictions.json")["views"]
    return history, lock


def photo_fields(photo, vl, vr, y, x, dref):
    left, right = photo
    w = left.shape[1]
    gx = abs(left[y, x+1] - left[y, x-1]) / 2
    gy = abs(left[y+1, x] - left[y-1, x]) / 2
    gx[~(vl[y, x+1] & vl[y, x-1])] = np.nan
    gy[~(vl[y+1, x] & vl[y-1, x])] = np.nan
    u = x - dref
    j = np.floor(u).astype(int).clip(0, w-2)
    keep = (u >= 0) & (u < w-1) & vr[y, j] & vr[y, j+1]
    residual = abs(left[y, x] - ((1-(u-j))*right[y, j] + (u-j)*right[y, j+1]))
    residual[~keep] = np.nan
    return dict(gx=gx, grad=np.hypot(gx, gy), resid=residual)


def read_pair(pair, paths, lock):
    base, e49, e51, e52 = paths
    meta = lock[44][pair]
    name = pair + ".npz"
    with opened(base/"run/inputs"/name, meta["input_sha256"]) as a:
        f, g, b = float(a["K"][0, 0]), float(a["K"][1, 1]), float(a["baseline_m"])
        fb = f*b
        vl, vr = (a["valid_"+k].astype(bool) for k in ("left", "right"))
        photo = np.sqrt(np.stack([a["left"], a["right"]]).astype(np.float32)/4095.).astype(float)
    with opened(base/"run/predictions"/name, meta["sgbm_sha256"]) as a:
        z42, d42 = a["depth_m"].astype(float), a["disparity_px"].astype(float)
    with opened(base/"eval"/(pair[0]+".npz"), lock[42][pair[0]]["reference_sha256"]) as a:
        q, z, dref = a["q"].astype(bool), a["depth_m"].astype(float), a["disparity_px"].astype(float)
    require(min(f, g, b) > 0 and vl.shape == (1216, 1936), "calibration")
    parts = []
    for top in TOPS:
        k = f"{pair}_sgbm_{top}"
        a49, a51 = lock[49]["blocks"][k], lock[51]["records"][k]
        tag = f"{pair}_{top}"
        a52 = lock[52]["blocks"][tag]
        sl = slice(top, top + 96)
        with opened(e49/k/"init.npz", a49["files"]["init.npz"]) as a:
            mask = a["mask"].astype(bool)
            require(np.array_equal(mask, vl[sl] & np.isfinite(d42[sl])) and
                    mask.sum() == a49["kernels"] and np.array_equal(a["start"], d42[sl][mask]), k)
            live = mask.copy()
            live[:16] = live[80:] = False
            scored = live & q[sl]
            require(np.array_equal(scored[16:80], (q[sl] & np.isfinite(z42[sl]))[16:80]), k)
            v, x = np.nonzero(scored)
            y = v + top
            require(np.all((x > 0) & (x < mask.shape[1]-1)), "left boundary")
            raw = a["raw"][scored[mask]].astype(float)
            weight = a["weight"][scored].astype(float)
            counts = np.lib.stride_tricks.sliding_window_view(mask, (3, 3)).sum((-1, -2))
            neighbors = counts[v-1, x-1] - 1
        d, t, ref = d42[y, x], z[y, x], dref[y, x]
        require(np.all(d > .8) and np.all(t > 0) and np.allclose(t*ref, fb, rtol=1e-12, atol=0.) and
                np.allclose(raw*d, fb, rtol=2e-7) and np.allclose(z42[y, x]*d, fb, rtol=2e-7), k)
        take = scored[live]
        require(a51["n"] == a52["n"] == take.size and a52["fb"] == fb, k)
        with opened(e51/k/"PC.npz", a51["files"]["PC.npz"]) as a:
            dx = a["d"][take] - d
            code = a["code"][take]
            require((abs(dx) <= .800000001).all() and ((code % 4 == 0) | (dx == 0)).all(), k)
        with opened(e52/(tag+".npz"), a52["sha256"]) as a:
            step, ok, lo, hi = (a[field][take] for field in ("S", "S_ok", "S_lo", "S_hi"))
            require(ok.dtype == bool and np.all(lo <= hi) and np.all(ok | (step == 0))
                    and np.all(abs(step) <= .80000001), k)
        pc = np.where(dx == 0, raw, fb/(d+dx))
        s = np.where(step == 0, raw, fb/(d+step))
        eligible = abs(raw-t) <= 1
        risk = eligible & ((fb/(d-.8) > t+1) | (fb/(d+.8) < t-1))
        new = eligible & (abs(pc-t) > 1)
        require(not (new & ~risk).any(), "inconsistent reachability")
        local = np.full(scored.shape, np.nan)
        local[scored] = t
        differences = [abs(local[v+i, x+j]-t) for i, j in ((-1,0), (1,0), (0,1), (0,-1))]
        parts.append(dict(
            y=y, x=x, truth=t, raw=raw-t, PC=pc-t, S=s-t, de=d-ref, d=d,
            fine=(abs(z42[y, x]-t) <= 1) & (abs(d-ref) <= 1),
            ok=ok, hit=ok & (lo <= t) & (t <= hi), moved=step != 0,
            risk=risk, new=new, limit=code >= 4, shift=dx,
            scan_mm=1000*np.maximum.reduce(differences), neighbors=neighbors, weight=weight,
            **photo_fields(photo, vl, vr, y, x, ref)))
    return {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}, (f, g, b)


def verify_pair(pair, data, history):
    n = len(data["x"])
    for key, mask in [("all", np.ones(n, bool)), ("fine", data["fine"])]:
        for mode in ("raw", "PC", "S"):
            row = history[pair, mode, key]
            values = data[mode][mask]
            expected = dict(n=len(values), mae=abs(values).mean(), bias=values.mean(),
                            gross=(abs(values) > 1).sum())
            if mode == "PC":
                expected.update(new_gross=data["new"][mask].sum(), limit=data["limit"][mask].sum())
            if mode == "S":
                expected.update(new_gross=((abs(data["raw"][mask]) <= 1) & (abs(values) > 1)).sum(),
                                covered=data["hit"][mask].sum(), eligible=data["ok"][mask].sum(),
                                moved=data["moved"][mask].sum(),
                                covered_moved=(data["moved"] & data["hit"] & mask).sum())
            for field, x in expected.items():
                require(abs(float(row[field])-x) < 1e-11, (pair, mode, key, field))


def quant(v, key):
    return {f"{key}_p{p}": np.percentile(v, p) for p in (10, 50, 90)}


def geometry(pair, a, intr):
    f, g, b = intr
    t = a["truth"]
    fine = a["fine"]
    err, de = a["raw"][fine]*1000, a["de"][fine]
    return dict(pair=pair, n=len(t), fine=fine.sum(), fx=f, fy=g, baseline_m=b,
                **quant(t, "z_m"), **quant(1000*t*t/(f*b), "sens_mm"),
                **quant(1000*f*b/a["d"]**2, "start_sens_mm"),
                **quant(1000*t/f, "x_mm"), **quant(1000*t/g, "y_mm"),
                bias_mm=err.mean(), median_mm=np.median(err), mae_mm=abs(err).mean(),
                bias_px=de.mean(), median_px=np.median(de), mae_px=abs(de).mean(),
                neighbors8_mean=a["neighbors"].mean(), full8=(a["neighbors"] == 8).sum(),
                **quant(a["weight"], "weight"))


def spatial(pair, a):
    grid = np.full((1216, 1936), -1, dtype=int)
    m = a["fine"]
    grid[a["y"][m], a["x"][m]] = np.flatnonzero(m)
    for axis in ("x", "y"):
        z = grid if axis == "x" else grid.T
        for lag in (1, 2, 4, 8, 16):
            first, second = z[:, :-lag], z[:, lag:]
            both = (first >= 0) & (second >= 0)
            i, j = first[both], second[both]
            u, v = a["raw"][i], a["raw"][j]
            yield dict(pair=pair, axis=axis, lag_px=lag, edges=len(i),
                       rho_z=np.corrcoef(u, v)[0, 1],
                       rho_d=np.corrcoef(a["de"][i], a["de"][j])[0, 1],
                       rms_mm=1000*np.sqrt(np.mean((u-v)**2)))


def summary(pair, a, field, label, mask):
    fine = mask & a["fine"]
    new = mask & a["new"]
    out = dict(pair=pair, field=field, group=label, n=mask.sum(), fine=fine.sum(),
               old_le1=(mask & (abs(a["raw"]) <= 1)).sum(), risk=(mask & a["risk"]).sum(),
               new=new.sum(), new_deep=(new & (a["PC"] > 1)).sum(),
               new_limit=(new & a["limit"]).sum(), new_ok=(new & a["ok"]).sum(),
               new_S=(new & (abs(a["S"]) > 1)).sum())
    for prefix, filt in [("", mask), ("fine_", fine)]:
        for key in ("ok", "hit", "moved"):
            out[prefix+key] = (filt & a[key]).sum()
        out[prefix+"moved_hit"] = (filt & a["hit"] & a["moved"]).sum()
    for mode in ("raw", "PC", "S"):
        x = a[mode][fine]
        out[mode+"_mae_mm"] = abs(x).mean()*1000 if len(x) else ""
        out[mode+"_bias_mm"] = x.mean()*1000 if len(x) else ""
    require(out["new"] <= out["risk"] <= out["old_le1"] <= out["n"]
            and out["fine_hit"] <= out["hit"] <= out["ok"] <= out["n"], "nested sets")
    return out


def tails(pair, a, label):
    mask = a[label]
    if not mask.any():
        return
    result = dict(pair=pair, group=label, n=mask.sum())
    for key, v in dict(gx=a["gx"], grad=a["grad"], resid=a["resid"], scan_mm=a["scan_mm"],
                       shift_px=a["shift"], abs_step_px=abs(a["shift"]),
                       gap_mm=1000*(1-abs(a["raw"])), pc_over_mm=1000*(abs(a["PC"])-1),
                       neighbors=a["neighbors"], weight=a["weight"]).items():
        x = v[mask & np.isfinite(v)]
        result[key+"_n"] = len(x)
        for p in (10, 50, 90):
            result[f"{key}_p{p}"] = np.percentile(x, p) if len(x) else ""
    yield result


def groups(pair, a):
    yield summary(pair, a, "all", "all", np.ones_like(a["fine"]))
    for key in FACTORS:
        for group in range(5):
            yield summary(pair, a, key, group or "missing", a["bin_"+key] == group)


def serialize(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(all(isinstance(x, str) or np.isfinite(x) for x in row.values()), "nonfinite")
        writer.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return out.getvalue().encode("utf8")


def audit(args):
    history, lock = locks()
    tables = {k: [] for k in ("geometry", "spatial", "cuts", "strata", "tail")}
    all_views = []
    for pair in PAIRS:
        a, intr = read_pair(pair, args.paths, lock)
        verify_pair(pair, a, history)
        tables["geometry"].append(geometry(pair, a, intr))
        tables["spatial"].extend(spatial(pair, a))
        for key in FACTORS:
            val = a[key]
            finite = np.isfinite(val)
            cuts = np.quantile(val[finite], [.25, .5, .75])
            a["bin_"+key] = np.where(finite, np.searchsorted(cuts, val, side="left")+1, 0)
            tables["cuts"].append(dict(pair=pair, field=key, valid=finite.sum(),
                                       q25=cuts[0], q50=cuts[1], q75=cuts[2]))
        all_views.append(a)
        tables["strata"].extend(groups(pair, a))
        for label in ("risk", "new"):
            tables["tail"].extend(tails(pair, a, label))
        print(pair, "verified", len(a["x"]), flush=True)
    joined = {k: np.concatenate([a[k] for a in all_views]) for k in all_views[0]}
    require(len(joined["x"]) == 1420202 and joined["fine"].sum() == 897069 and
            joined["new"].sum() == 110, "cohort")
    tables["strata"].extend(groups("pooled", joined))
    for label in ("risk", "new"):
        tables["tail"].extend(tails("pooled", joined, label))
    for k, rows in tables.items():
        path = HERE/(k+".csv")
        data = serialize(rows)
        if args.write:
            with path.open("xb") as out:
                out.write(data)
        else:
            require(path.read_bytes() == data, k)
        print(path.name, len(rows), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=4, type=Path, help="E042 base, E049 run, E051 run, E052 run")
    p.add_argument("--write", action="store_true", help="create new CSVs instead of checking")
    audit(p.parse_args())
