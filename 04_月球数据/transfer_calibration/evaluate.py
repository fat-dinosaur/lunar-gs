"""Development replay after the western calibration is locked."""
from collections import Counter
import csv
import json
from pair2010 import (DIGEST, HERE, MODELS, ORDER, PLAN, PREVIOUS, ROLES, SPLIT,
                      correlation, emit, enclose, gb, line_pixels, match_height,
                      mismatch, np, run, sampled, sha, sweep_grid, table)

FIT_HASH = "354cfc8f1472f2d9bb35e7ad236f4265fd5057f383e08e46c9b2ceffc4b1a90c"
METHODS = ("raw", "global", "along")


def read_rows(path):
    return list(csv.DictReader(path.read_text(encoding="utf8").splitlines()))


def load_fit():
    gb.guard_file(HERE/"fit.json", FIT_HASH)
    fit = json.loads((HERE/"fit.json").read_bytes())
    if fit["plan_sha256"] != DIGEST:
        raise ValueError("wrong plan")
    gb.guard_file(HERE/"west.csv", fit["west_sha256"])
    west = read_rows(HERE/"west.csv")
    if [r["site"] for r in west] != SPLIT["west"]:
        raise ValueError("unexpected calibration site")
    return fit, west


def offsets(fit, line2):
    t = (line2-5120)/1000
    return {"raw": 0., "global": fit["global_px"],
            "along": fit["a_px"]+fit["b_px_per_kline"]*t}


def inspect_pair(s, key, fit, diag):
    """One height profile for each fixed shift, reused for every frozen source."""
    profiles = {}
    grid = sweep_grid(s, key, diag)
    shifts = offsets(fit, diag["line2_px"])
    for i, uv in grid.items():
        enclose(diag, i, uv, max(map(abs, shifts.values())))
    for tag, d in shifts.items():
        values = match_height(s, grid, d)
        profiles[tag] = values
        h, ncc, edge = values
        diag.update({tag+"_d_px": d, tag+"_h_med_m": np.median(h),
                     tag+"_edge": int(edge.sum()), tag+"_peak": np.median(ncc)})
    return profiles


def replay_raw(s, key, model, old):
    z = s.sources[key][model] if key in s.sources else None
    row, obs = s.score(key, z, return_observations=True)
    if (row["status"] != old["status"] or row.get("sha256", "") != old["sha256"]
            or (row["ncc23"] is None) != (old["ncc23"] == "")):
        raise ValueError("GB-1 raw status/hash changed")
    error = None
    if row["ncc23"] is not None:
        error = abs(float(old["ncc23"])-row["ncc23"])
        if error > 5.01e-10:
            raise ValueError("GB-1 raw score changed")
    return dict(site=key, split=ROLES[key], model=model, status=row["status"],
                raw_ncc23=row["ncc23"], raw_diff=error), obs, z


def compare(s, out, obs, z, diag, profiles):
    h = sampled(z)[1::2, 1::2]
    uv = obs["native_px"]
    invariant = []
    for tag, (target, _, _) in profiles.items():
        d = diag[tag+"_d_px"]
        for i in (2, 3):
            enclose(diag, i, uv[i], abs(d))
        if tag != "raw":
            ncc = correlation(*(line_pixels(s, i, uv[i], d) for i in (2, 3)))
            if ncc is None:
                raise gb.TileRejected("constant_target")
            out[tag+"_ncc23"] = ncc
        error = mismatch(h, target)
        out[tag+"_mae_m"] = error
        for dz in (-8., 8.):
            invariant.extend([abs(mismatch(h+dz, target)-error),
                              abs(mismatch(h, target+dz)-error)])
    out["invariance_max_m"] = max(invariant)


def check_boxes(train, records):
    gaps = {}
    for view in (2, 3):
        pairs = []
        for a in train:
            if a["status"] != "ok":
                continue
            for b in records:
                if b["split"] != "east" or b["status"] != "ok":
                    continue
                sep = []
                for dim in ("sample", "line"):
                    label = dim+str(view)
                    sep.append(max(int(a[label+"_min"])-b[label+"_max"],
                                   b[label+"_min"]-int(a[label+"_max"]))-1)
                if max(sep) < 0:
                    raise ValueError("east-west pixel overlap")
                pairs.append(max(sep))
        gaps[str(view)] = dict(pairs=len(pairs), min_clear_px=min(pairs) if pairs else None)
    return gaps


def evaluate(s):
    """Replay strict GB-1 alongside exploratory corrections. Never fit here."""
    fit, west = load_fit()
    gb.guard_file(PREVIOUS/"scores.csv", PLAN["raw_sha256"])
    old = {(r["site"], r["model"]): r for r in read_rows(PREVIOUS/"scores.csv")}
    if len(old) != len(ORDER)*len(MODELS):
        raise ValueError("wrong raw denominator")
    rows, sites, heights = [], [], []
    for key in ORDER:
        info = dict(site=key, split=ROLES[key], status="ok")
        sites.append(info)
        profiles = {}
        try:
            profiles = inspect_pair(s, key, fit, info)
        except gb.TileRejected as exc:
            info["status"] = exc.code
        for tag, (h, ncc, edge) in profiles.items():
            for j, k in np.ndindex(5, 5):
                heights.append(dict(site=key, shift=tag, x_m=4.8*(k-2), y_prime_m=4.8*(j-2),
                                    h_m=h[j, k], peak=ncc[j, k], edge=int(edge[j, k])))
        for model in MODELS:
            row, obs, z = replay_raw(s, key, model, old[key, model])
            rows.append(row)
            row["diagnostic_status"] = row["status"] if row["status"] != "ok" else info["status"]
            if row["diagnostic_status"] == "ok":
                try:
                    compare(s, row, obs, z, info, profiles)
                except gb.TileRejected as exc:
                    row["diagnostic_status"] = exc.code
        print(key, info["status"], flush=True)

    gaps = check_boxes(west, sites)
    report = dict(plan_sha256=DIGEST, fit_sha256=FIT_HASH, raw_sha256=PLAN["raw_sha256"],
                  n=len(rows), raw_counts=dict(Counter(r["status"] for r in rows)),
                  diagnostic_counts=dict(Counter(r["diagnostic_status"] for r in rows)),
                  max_abs_raw_diff=max(r["raw_diff"] or 0 for r in rows),
                  max_abs_invariance_m=max(r.get("invariance_max_m", 0) for r in rows),
                  disjoint_2010_boxes=gaps)
    if report["max_abs_invariance_m"] > 1e-10:
        raise ValueError("unexpected sensitivity to constant offsets")
    for row in rows:
        for field in ("raw_diff", "invariance_max_m"):
            if row.get(field) is not None:
                row[field] = f"{row[field]:.8e}"
    result = {"scores.csv": table(rows), "sites.csv": table(sites), "profiles.csv": table(heights)}
    report["hashes"] = {k: sha(v.encode()) for k, v in result.items()}
    print(emit(report))
    return {**result, "checks.json": emit(report)}


if __name__ == "__main__":
    run(evaluate)
