"""R312 独立计数。入参均已裁为 (带, 行, 列)，深度用米。"""
import math
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def count(region):
    return int(np.count_nonzero(region))


def edges(fine, output, depth):
    """只取同一行两个固定端点。先作高差，再取误差。"""
    _, _, width = fine.shape
    require(width >= 5, "short row")
    b, y, x = np.nonzero(fine[..., :-4] & fine[..., 4:])
    predicted = output[b, y, x+4] - output[b, y, x]
    actual = depth[b, y, x+4] - depth[b, y, x]
    total = math.fsum(np.abs(predicted - actual))
    n = x.size
    return dict(x4_n=n, x4_sum_m=total, x4_mm=total*1000/n if n else None)


def station(q, lower, ref_disp, ref_depth, fb, t, s30, s270):
    """s30 和 s270 分别传入原始视差、原始深度组成的二元组。"""
    require(q.ndim == 3 and q.dtype == lower.dtype == np.bool_, "mask")
    require(np.isfinite(fb) and fb > 0, "fb")
    for arr in (lower, ref_disp, ref_depth, t, *s30, *s270):
        require(arr.shape == q.shape, "addresses")
    require(np.isfinite(ref_disp[q]).all() and np.isfinite(ref_depth[q]).all(), "reference")
    d0, z0 = s30
    d1, z1 = s270
    a, b = np.isfinite(d0), np.isfinite(d1)
    valid = q & (a | b)
    require(np.isfinite(t[valid]).all() and (t[valid] > 0).all(), "invalid T")
    h = np.zeros_like(q, dtype=np.float64)
    np.divide(fb, t, out=h, where=valid)
    for d, z in (s30, s270):
        ok = np.isfinite(d) & q
        require(np.isfinite(z[ok]).all() and (z[ok] > 0).all() and (d[ok] > 0).all(), "raw")
        same = valid & (d == t)
        h[same] = z[same]
    require(np.isfinite(h[valid]).all(), "depth")
    result = {}
    for key, eligible in (("full", q), ("lower", q & lower)):
        u = eligible & valid
        row = dict(q=count(eligible), both=count(eligible & a & b),
                   only30=count(eligible & a & ~b), only270=count(eligible & ~a & b),
                   neither=count(eligible & ~(a | b)), union=count(u),
                   gross=count(np.abs(h[u] - ref_depth[u]) > 1),
                   both_hits_unequal_depth=count(u & (d0 == t) & (d1 == t) & (z0 != z1)))
        require(row["union"] + row["neither"] == row["q"], "partition")
        require(row["both"] + row["only30"] + row["only270"] == row["union"], "union")
        for light, (d, z) in (("30", s30), ("270", s270)):
            live = eligible & np.isfinite(d)
            good = live & (np.abs(z - ref_depth) <= 1)
            fine = good & (np.abs(d - ref_disp) <= 1)
            row[light] = dict(n=count(live), raw_gross=count(live)-count(good),
                              raw_fine=count(fine), **edges(fine, h, ref_depth))
        require(row["30"]["n"] + row["270"]["n"] == row["union"] + row["both"], "pairs")
        result[key] = row
    return result


def totals(rows):
    require(set(rows) == set("ABC"), "stations")
    result = {}
    for area in ("full", "lower"):
        groups = [rows[s][area] for s in "ABC"]
        pairs = [r[k] for r in groups for k in ("30", "270")]
        require(all(r["x4_n"] for r in pairs), "empty edge set")
        sums = {k: sum(p[k] for p in pairs) for k in ("n", "raw_gross", "raw_fine")}
        if area == "full":
            require(sums == dict(n=1420202, raw_gross=60121, raw_fine=897069),
                    f"E059 denominators {sums}")
        sums.update(union=sum(g["union"] for g in groups), gross=sum(g["gross"] for g in groups),
                    x4_mm=math.fsum(p["x4_mm"] for p in pairs) / 6)
        result[area] = sums
    lo = result["lower"]
    result["joint"] = lo["gross"] <= 5500 and lo["x4_mm"] <= 5.6
    return result
