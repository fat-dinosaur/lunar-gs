"""R322 封存后评分。所有窗口都用同一份站内预测，包括原细层和原超米。"""
import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import (ARMS, CACHE, HERE, IMAGE, LIGHT, REC, SEAL, TOPS, digest,
                     indices, locked, old, read, require, verify)


AREAS = ("lower", "upper", "full")
SHARED = ("N0", "N", "M", "H", *ARMS, "LB")
SINGLE = ("raw", "pc")
AXES = {"x": (np.s_[:, :, :-4], np.s_[:, :, 4:]),
        "y": (np.s_[:, :-4, :], np.s_[:, 4:, :])}


def crop(im):
    return np.stack([im[top+16:top+80, 400:1904] for top in TOPS])


def get_data(idx, station, seal):
    out = {}
    for t in TOPS:
        name = f"{station}_{t}.npz"
        with old(idx, 59, station, t) as a, old(idx, 60, station, t) as b, \
                locked(CACHE / name, seal["files"][name]["sha256"]) as c:
            for f, names in ((a, ["d0", "d1", "p0", "p1", "H", "M"]),
                             (b, ["N0", "N"]), (c, [*ARMS, "info"])):
                for k in names:
                    out.setdefault(k, []).append(f[k][..., 400:1904].copy())
            for k in ("M", "H"):
                require(np.array_equal(a[k], b[k], equal_nan=True), "upstream "+k)
    out = {k: np.stack(v, axis=int(k == "info")) for k, v in out.items()}
    for k, stem in (("N", "p"), ("N0", "d")):
        require(np.array_equal(out[k], np.fmax(out[stem+"0"], out[stem+"1"]), equal_nan=True), k)
    for i, light in enumerate(LIGHT):
        key = station+"_"+light
        h = idx[42]["views"][key]["prediction_sha256"]
        with locked(IMAGE / f"predictions/{key}.npz", h) as f:
            require(np.array_equal(out[f"d{i}"], crop(f["disparity_px"]), equal_nan=True), "raw d")
            out[f"z{i}"] = crop(f["depth_m"]).astype(float)
    return out


def mark_roi(station):
    # 只有 verify() 成功后才载入地形分区和 Q。
    sys.path.insert(0, str(HERE.parent / "R278"))
    import terrain278
    lock = read(REC / "E042/scores.json")[station]["reference_sha256"]
    with locked(IMAGE.parent / f"eval/{station}.npz", lock) as f:
        q = crop(f["q"]).astype(bool)
        dt, zt = (crop(f[k]).astype(float) for k in ("disparity_px", "depth_m"))
    require(np.isfinite(dt[q]).all() and np.isfinite(zt[q]).all(), "reference")
    dt[~q] = zt[~q] = np.nan
    area = terrain278.masks(station)
    return dt, zt, dict(lower=q & crop(area["lower"]), upper=q & crop(area["upper"]), full=q)


def metres(h, data, fb):
    z = fb / h
    for k in "01":
        same = h == data["d"+k]
        z[same] = data["z"+k][same]
    return z


def limits(d, data, fb, target):
    # 放宽到所有单点端点误差，纳入精确复用原 d 时封存的舍入深度。
    lo = fb/(d+.8)
    hi = fb/(d-.8)
    for k in "01":
        possible = abs(data["d"+k]-d) <= .8
        z = data["z"+k]
        lo = np.where(possible, np.minimum(lo, z), lo)
        hi = np.where(possible, np.maximum(hi, z), hi)
    # 视差、除法与浮点端点额外向外放宽 10^-10 m。
    return lo-target-1e-10, hi-target+1e-10


def lower_bound(lo, hi, ends=None):
    if ends is not None:
        a, b = ends
        lo, hi = lo[b]-hi[a], hi[b]-lo[a]
    return np.maximum(0., np.maximum(lo, -hi))


def report_metrics(row, a, f, gross0, abs_err, bad, fine, edges):
    row.update(n=int(a.sum()), mae_mm=float(1000*abs_err[a].mean()),
               gross=int(bad[a].sum()), fine=int(fine[a].sum()) if fine is not None else "")
    if f is not None:
        row.update(n_f=int(f.sum()), n_g=int(gross0.sum()), mae_f_mm=float(1000*abs_err[f].mean()),
                   fine_bad=int(bad[f].sum()), keep_bad=int(bad[gross0].sum()),
                   gross_fine=int(fine[gross0].sum()) if fine is not None else "",
                   new_bad=int(bad[a & ~gross0].sum()))
        require(row["gross"] == row["new_bad"]+row["keep_bad"], "gross migration")
    for axis, (l, r) in AXES.items():
        for prefix, mask in (("all_", a), ("", f)):
            if mask is not None:
                valid = mask[l] & mask[r]
                row[prefix+axis+"4_n"] = int(valid.sum())
                row[prefix+axis+"4_mm"] = float(1000*edges[axis][valid].mean())


def breakdown(pair, data, f, errors, lo, hi):
    """T 原细层。每端点须在同一带。按接触双灯窗和原解分歧拆解总误差。"""
    lamp = data["info"][0] == 3
    d0, d1 = data["d0"], data["d1"]
    both = np.isfinite(d0) & np.isfinite(d1)
    split = abs(d0-d1) > 4
    for axis, ends in {"z": None, **AXES}.items():
        if ends is None:
            sel, good, far, double = f, lamp, split, both
        else:
            a, b = ends
            sel = f[a] & f[b]
            good = lamp[a] | lamp[b]
            far = split[a] | split[b]
            double = both[a] & both[b]
        total, done = int(sel.sum()), 0
        vals = {k: abs(e if ends is None else e[b]-e[a]) for k, e in errors.items()}
        vals["LB"] = lower_bound(lo, hi, ends)
        for dual in (0, 1):
            for name, state in (("far", far), ("near", double & ~far),
                                ("missing", ~double & ~far)):
                use = sel & (good == dual) & state
                n = int(use.sum())
                done += n
                rec = dict(pair=pair, axis=axis, dual=dual, split=name, n=n, total=total)
                for k, val in vals.items():
                    rec[k] = float(1000*val[use].sum()/total)
                if not dual:
                    require(rec["E"] == rec["U"] == rec["G"], "weights without competition")
                yield rec
        require(total == done, "partition")


def gates(pair, tag, sel, data):
    mask = data["info"][0]
    for m, arm in enumerate(ARMS):
        code = data["info"][1+m]
        shift = abs(data[arm]-data["N0"])
        row = dict(pair=pair, zone=tag, method=arm, n=int(sel.sum()))
        for k in range(4):
            row["mask"+str(k)] = int((mask[sel] == k).sum())
        for k in range(4):
            row["steps"+str(k)] = int(((code[sel] & 3) == k).sum())
        for flag, name in ((4, "cap"), (8, "rejected_fit"), (16, "nondecrease")):
            row[name] = int(((code[sel] & flag) != 0).sum())
        row.update(moved=int((shift[sel] > 1e-8).sum()),
                   moved_dual=int((shift[sel & (mask == 3)] > 1e-8).sum()),
                   mean_abs_px=float(shift[sel].mean()), max_abs_px=float(shift[sel].max()))
        require(sum(row["mask"+str(k)] for k in range(4)) == row["n"], "lights")
        yield row


def station(site, idx, seal):
    data = get_data(idx, site, seal)
    dt, zt, roi = mark_roi(site)
    fb = idx[59]["stations"][site]["fb"]
    require(fb == idx[60]["stations"][site]["fb"] and fb > 0, "fb")
    union = np.isfinite(data["N0"])
    require((data["N0"][union] > .8).all(), "depth bound")
    lo, hi = limits(data["N0"], data, fb, zt)
    errors = {}
    for method in SHARED[:-1]:
        d = data[method]
        # H 可在原两灯都缺失处另有答案。与 E059/060 同样只评分原并集内的点。
        require(np.isfinite(d[union]).all() and (d[union] > 0).all(), method)
        if method != "H":
            require((np.isfinite(d) == union).all(), method)
        e = errors[method] = metres(d, data, fb)-zt
        if method in (*ARMS, "N0"):
            valid = roi["full"] & union
            require((e[valid] >= lo[valid]).all() and (e[valid] <= hi[valid]).all(), "interval")
    rows, parts, diag = [], [], []
    for i, tag in enumerate((*LIGHT, "U")):
        pair = site+"_"+tag
        if tag == "U":
            live = union
            methods = SHARED
        else:
            d0, p0 = data[f"d{i}"], data[f"p{i}"]
            live = np.isfinite(d0)
            methods = SINGLE + SHARED
            errors["raw"] = err0 = data[f"z{i}"]-zt
            errors["pc"] = metres(p0, data, fb)-zt
            require((np.isfinite(p0) == live).all(), "PC support")
            # E059 同灯原分母，与待测法是否改变无关。
            orig_bad = abs(err0) > 1
            orig_f = (abs(d0-dt) <= 1) & ~orig_bad
            fine_t = live & roi["lower"] & orig_f
            parts.extend(breakdown(pair, data, fine_t, errors, lo, hi))
            diag.extend(gates(pair, "lower_fine", fine_t, data))
        for method in methods:
            if method == "LB":
                ae = lower_bound(lo, hi)
                edges = {k: lower_bound(lo, hi, ends) for k, ends in AXES.items()}
                fine = None
            else:
                e = errors[method]
                ae = abs(e)
                edges = {k: abs(e[b]-e[a]) for k, (a, b) in AXES.items()}
                d = d0 if method == "raw" else (p0 if method == "pc" else data[method])
                fine = (ae <= 1) & (abs(d-dt) <= 1)
            bad = ae > 1
            for area, region in roi.items():
                row = dict(pair=pair, area=area, method=method)
                a = live & region
                f, g = (None, None) if tag == "U" else (orig_f & a, orig_bad & a)
                report_metrics(row, a, f, g, ae, bad, fine, edges)
                rows.append(row)
                if tag == "U" and method == "N0":
                    diag.extend(gates(pair, area, a, data))
    return rows, parts, diag


def crosscheck(rows):
    look = {(r["pair"], r["area"], r["method"]): r for r in rows}
    count, maxdiff = 0, 0.
    for old_id, names in ((59, ("raw", "pc", "M", "H")), (60, ("M", "H", "N", "N0"))):
        p = REC/f"E0{old_id}/trials.csv"
        with p.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["pair"], r["area"], r["method"])
                if r["method"] not in names or key not in look:
                    continue
                count += 1
                for col, value in look[key].items():
                    if col in ("pair", "area", "method") or col.startswith("all_"):
                        continue
                    delta = abs(value-float(r[col]))
                    require(delta <= (1e-9 if col.endswith("_mm") else 0), (key, col, delta))
                    maxdiff = max(maxdiff, delta)
    require(count == 198, "old table coverage")
    return {"rows": count, "max_abs": maxdiff}

def average(rows, col):
    return sum(r[col] for r in rows)/len(rows)


def combine(rows, target, union):
    out = {}
    for method in SHARED if union else SINGLE+SHARED:
        g = [r for r in rows if r["area"] == target and r["method"] == method
             and r["pair"].endswith("_U") == union]
        require(len(g) == (3 if union else 6), "groups")
        cols = ["mae_mm", "all_x4_mm", "all_y4_mm"]
        nums = ["n", "gross", "all_x4_n", "all_y4_n"]
        if method != "LB":
            nums.append("fine")
        if not union:
            cols.extend(("mae_f_mm", "x4_mm", "y4_mm"))
            nums.extend(("n_f", "n_g", "new_bad", "keep_bad", "fine_bad", "x4_n", "y4_n"))
            if method != "LB":
                nums.append("gross_fine")
        a = {k: sum(r[k] for r in g) for k in nums}
        a.update({k: average(g, k) for k in cols})
        a["all_xy_mm"] = (a["all_x4_mm"]+a["all_y4_mm"])/2
        if not union:
            a["xy_mm"] = (a["x4_mm"]+a["y4_mm"])/2
        out[method] = a
    # 独立端点放宽只能使界比实际估计更好；此处核对各臂的每项方向。
    for method in ("N0", *ARMS):
        for k, floor in out["LB"].items():
            require(floor <= out[method][k]+1e-10, "bound "+method+k)
    return out


def result(rows, parts, audit):
    output = dict(seal=digest(SEAL), audit=audit)
    for zone in AREAS:
        pair = combine(rows, zone, False)
        union = combine(rows, zone, True)
        e = pair["E"]
        delta = {k: {col: e[col]-pair[k][col] for col in ("mae_f_mm", "xy_mm", "fine_bad")}
                 for k in ("N0", "U", "G", "pc", "H", "raw")}
        output[zone] = dict(six=pair, union=union, E_minus=delta)
    main = output["lower"]
    base = main["six"]["raw"]
    require((base["n"], base["n_g"], base["n_f"]) == (1348608, 47893, 861420), "T")
    full = output["full"]["six"]["raw"]
    require((full["n"], full["n_g"], full["n_f"]) == (1420202, 60121, 897069), "full")
    require(main["union"]["N0"]["n"] == 815255, "station union")
    d = main["E_minus"]
    output["main_checks"] = {
        "strict_vs_N0_U_z": all(d[k]["mae_f_mm"] < 0 for k in ("N0", "U")),
        "strict_vs_N0_U_xy": all(d[k]["xy_mm"] < 0 for k in ("N0", "U")),
        "fine_bad_le_N0": d["N0"]["fine_bad"] <= 0
    }
    output["primary"] = all(output["main_checks"].values())
    output["both_metrics_vs_pc_H"] = all(
        d[k][col] <= 0 for k in ("pc", "H") for col in ("mae_f_mm", "xy_mm"))
    # 贡献按原分母归一，不能将子集贡献当该子集 MAE。
    for axis, col in (("z", "mae_f_mm"), ("x", "x4_mm"), ("y", "y4_mm")):
        for row in rows:
            if row["area"] != "lower" or row["pair"].endswith("_U"):
                continue
            sub = [b for b in parts if b["axis"] == axis and b["pair"] == row["pair"]]
            require(sum(b["n"] for b in sub) == sub[0]["total"], "parts n")
            require(abs(sum(b[row["method"]] for b in sub)-row[col]) < 1e-9, "parts sum")
    return output


def table(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def main(write):
    t0 = time.perf_counter()
    seal = verify()
    idx = indices()
    rows, parts, diag = [], [], []
    for s in "ABC":
        a, b, c = station(s, idx, seal)
        rows.extend(a)
        parts.extend(b)
        diag.extend(c)
    output = result(rows, parts, crosscheck(rows))
    files = {"trials.csv": table(rows), "contributions.csv": table(parts), "gates.csv": table(diag),
             "summary.json": json.dumps(output, indent=1, allow_nan=False)+"\n"}
    for name, content in files.items():
        path = HERE / name
        if write:
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(content)
        require(path.read_text(encoding="utf-8") == content, "archive drift "+name)
    print("upstream", output["audit"], "primary", output["primary"],
          "vs pc and H", output["both_metrics_vs_pc_H"], round(time.perf_counter()-t0, 3), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
