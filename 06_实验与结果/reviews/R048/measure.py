"""Independent scoring in rational units; no dependency on official scoring code."""
from fractions import Fraction as F
import numpy as np
from certificate import S, JOINT, diff, ticks, verify, controls, maximum
from rebuild import need, same

BASE = ["initial", "gs", "guard", "boundary", *JOINT]
ALT = ["raw15", "raw2", "row"]
MAIN = ["direct", "projected", "risk", "direct1"]
METRICS = ["height", "contrast", "relief"]
TESTS = ["height", "moved", "contrast", "recovery"]
ZERO = F(0)


def masks(x, y):
    j, i = np.indices((33, 33))
    disk = (i-x)**2 + (j-y)**2 <= 4
    ring = np.isin(np.maximum(abs(i-x), abs(j-y)), [13, 14])
    need(disk.sum() == 13 and ring.sum() == 216, "hidden masks")
    return disk, ring


def mean(a, scale):
    return F(int(a.sum()), int(scale)*a.size)


def signed(x, disk, ring, scale=S):
    return mean(x[disk], scale) - mean(x[ring], scale)


def sym(x):
    return diff(x).reshape(33, 3, 2).sum(axis=2)


def recovered(prediction, truth):
    need(truth != 0, "zero center")
    return int(4*prediction/truth >= 1)


def stats(x, t, z, masks_, scale=S):
    error, start, v = x-t, z-t, x-z
    e = abs(error)
    a, b = signed(x, *masks_, scale), signed(t, *masks_, scale)
    return dict(height=mean(e, scale), contrast=mean(abs(diff(error)), scale),
                symmetric=mean(abs(sym(error)), 2*scale), relief=abs(a-b),
                truth=b, signal=a, recovered=recovered(a, b), moved=int(np.count_nonzero(v)),
                step=mean(abs(v), scale), point_harm=int(np.sum(e > abs(start))),
                contrast_harm=int(np.sum(abs(diff(error)) > abs(diff(start)))),
                symmetric_harm=int(np.sum(abs(sym(error)) > abs(sym(start)))),
                center_harm=int(abs(a-b) > abs(b)), cap_bad=int(np.sum(abs(x) > 4*scale)),
                slope_bad=int(np.sum(abs(np.diff(x)) > scale//4)),
                slope_excess=F(max(0, int(abs(np.diff(x)).max()) - scale//4), int(scale)))


def float_stats(x, t, z, masks_):
    # Keep every binary digit even for an unrounded float32-derived proposal.
    scale = max(S, max(float(item).as_integer_ratio()[1] for item in x.flat))
    if scale == S:
        return stats((x*S).astype(np.int64), t, z, masks_)
    a = np.array([int(float(item)*scale) for item in x.flat], dtype=object).reshape(x.shape)
    return stats(a, t.astype(object)*(scale//S), z.astype(object)*(scale//S), masks_, scale)


def thresholds(baseline, arm):
    return dict(height=int(baseline["height"]-arm["height"] >= F(1, 50)),
                moved=int(20*arm["moved"] >= 1089),
                contrast=int(baseline["contrast"]-arm["contrast"] >= F(1, 100)),
                recovery=arm["recovered"])


def compare(delta):
    return int(delta["height"] >= F(1, 200) and delta["contrast"] >= 0 and delta["relief"] >= 0)


def evaluate(m, s):
    t = ticks(s["truth_m"])
    z, lo, hi, joint = verify(m, t)
    extra, k = controls(z, lo, hi, joint["direct1"])
    fields = {"initial": z, "boundary": ticks(m["boundary"]), **joint, **extra}
    cx, cy = s["metadata"]["center_xy"]
    disk, ring = masks(cx, cy)
    need((t[ring] == z[ring]).all() and signed(z, disk, ring) == 0, "ring")
    sign = 1 if s["level"].endswith("hill") else -1
    need((sign*(t-z) >= 0).all(), "signed relief")
    if s["level"].startswith("null"):
        for name in ["guard", "boundary", *JOINT]:
            same(m[name], m["initial"], "null moved")
    scores = {n: stats(x, t, z, (disk, ring)) for n, x in fields.items()}
    for n in ("gs", "guard"):
        scores[n] = float_stats(m[n], t, z, (disk, ring))
    for name in ["guard", "boundary", *JOINT, *ALT]:
        a = scores[name]
        need(a["point_harm"] == 0, "point harm")
        if name in JOINT + ALT:
            need(a["contrast_harm"] == 0, "contrast harm")
    for q, name in enumerate(["direct1", "direct"], 1):
        v = fields[name] - z
        same(v[ring], np.zeros(216, dtype=np.int64), "ring motion")
        for other in JOINT[:2] if q == 1 else JOINT + ["row"]:
            need((sign*(fields[name]-fields[other]) >= 0).all(), "maximum")
        need(0 <= sign*scores[name]["signal"] <= q*abs(scores[name]["truth"]), "ceiling")
    one, two, u = (fields[n]-z for n in ("direct1", "direct", "proposed"))
    raw = 2*one
    need((abs(one) <= abs(two)).all() and (abs(two) <= abs(raw)).all(), "nesting")
    need((abs(t-z) >= abs(one)).all(), "onefold crossing")
    diag = dict(cx=cx, cy=cy, shape=s["metadata"]["shape"], radius=s["metadata"]["radius_m"],
                true_center=scores["initial"]["truth"],
                rows_restricted=int((k < 2048).sum()), min_factor=F(int(k.min()), 1024),
                changed=int(np.count_nonzero(raw-two)), reduced=mean(abs(raw-two), S),
                two_minus_gs_step=mean(abs(two-u), S),
                risk_diff_direct=int(np.count_nonzero(fields["risk"]-fields["direct"])),
                proposed_beyond_one=int((abs(u) > abs(one)).sum()),
                proposed_below_one=int((abs(u) < abs(one)).sum()))
    for q, name in enumerate(("direct1", "direct"), 1):
        point = np.clip(z + q*(fields["boundary"]-z), -4*S, 4*S)
        slope = maximum(z, lo, hi, q, spokes=False)
        need((abs(point-z) >= abs(slope-z)).all() and
             (abs(slope-z) >= abs(fields[name]-z)).all(), "ceiling ablation")
        for kind, value in (("point", point), ("slope", slope)):
            diag[name+"_"+kind] = recovered(signed(value, disk, ring), scores[name]["truth"])
    diag["oracle_floor"] = mean(np.maximum(0, abs(t-z)-abs(two)), S)
    for name in ("direct1", "direct", "projected", "risk", "proposed", *ALT):
        a = scores[name]
        v = fields[name]-z
        over = np.maximum(0, sign*(fields[name]-t))
        loss = 2*mean(over, S)
        need(scores["initial"]["height"] - a["height"] == a["step"]-loss, "gain identity")
        diag.update({name+"_"+field: a[field] for field in
                     ["height", "contrast", "relief", "recovered", "step", "slope_bad", "cap_bad"]})
        diag[name+"_ratio"] = a["signal"]/a["truth"]
        diag[name+"_disk_n"] = int(np.count_nonzero(v[disk]))
        diag[name+"_ring_n"] = int(np.count_nonzero(v[ring]))
        diag[name+"_beyond"] = int((over > 0).sum())
        diag[name+"_loss"] = loss
    diag.update(thresholds(scores["initial"], scores["direct1"]))
    diag["height_gain"] = scores["initial"]["height"] - scores["direct1"]["height"]
    diag["contrast_gain"] = scores["initial"]["contrast"] - scores["direct1"]["contrast"]
    diag["moved_n"] = scores["direct1"]["moved"]
    return scores, diag


def average(values):
    values = list(values)
    return sum(values, ZERO)/len(values)


def group_result(g, keys, scores, diag):
    need(len(keys) == 4, "strong group")
    row = dict(group=g)
    row.update({f: min(diag[k][f] for k in keys) for f in TESTS})
    row["h1"] = min(row[f] for f in TESTS)
    for n in MAIN + ALT:
        d = {f: average(scores[k][n][f]-scores[k]["proposed"][f] for k in keys)
             for f in METRICS}
        row.update({n+"_"+f: value for f, value in d.items()})
        row[n+"_pass"] = compare(d)
    row["h2"] = min(row[n+"_pass"] for n in MAIN)
    floor = average(diag[k]["oracle_floor"] for k in keys)
    row["oracle_vs_direct"] = average(diag[k]["direct_loss"] for k in keys)/2
    need(row["oracle_vs_direct"] == average(scores[k]["direct"]["height"]
                                            for k in keys)-floor, "oracle identity")
    row["oracle_vs_best"] = min(average(scores[k][n]["height"] for k in keys)
                                for n in MAIN)-floor
    need(0 <= row["oracle_vs_best"] <= row["oracle_vs_direct"], "oracle bound")
    for n in ("direct1", "direct", "row", "proposed", "raw2", "raw15"):
        flags = [thresholds(scores[k]["initial"], scores[k][n]) for k in keys]
        row[n+"_all_centers"] = min(r["recovery"] for r in flags)
        row[n+"_h1_like"] = min(min(r.values()) for r in flags)
        row[n+"_physical"] = int(all(not (scores[k][n]["cap_bad"] or scores[k][n]["slope_bad"])
                                      for k in keys))
    return row
