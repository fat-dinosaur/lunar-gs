"""E027 per-scene accounting. Reuse E026 whole-grid and central metrics and R105 morphology."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"E026")]
from predict27 import METHODS, encode, require, sha, unpack
from ballots27 import (CONDITIONS, FAMILIES, METHODS as BALLOT_METHODS,
                       group_scores, summarize_all)
from score26 import direct, inner, morphology, table, wins
import numpy as np

DELTA = 1e-10
require(METHODS == BALLOT_METHODS, "method order")


def amplitude(a, base, value):
    """Signed change and decrease in absolute amplitude error, both in metres."""
    return float(value-base), float(abs(base-a)-abs(value-a))


def excess(bound, gain):
    return "" if bound == "" else int(bound-gain > DELTA)


def scene(k, group, t, payload):
    out, notes = unpack(payload)
    x = t["x"]
    family, regime = t["family"], t["regime"]
    theta = CONDITIONS.index(regime)/2
    require(family in FAMILIES and x.shape == (65, 65) and np.isfinite(x).all(), "truth")
    z = np.stack([out[m] for m in METHODS])
    errors = z-x
    losses, core = direct(errors), inner(errors)
    parts = [morphology(x, v) for v in z]
    base = METHODS.index("plane")
    a = parts[base]["truth_detail_rms_m"]
    b = np.array([v["aligned_detail_m"] for v in parts])
    c = np.array([v["unmatched_rms_m"] for v in parts])
    detail = np.column_stack(((a-b)**2, [v["detail_rmse_m"]**2 for v in parts]))
    require(a > 0 and np.isfinite([losses, core, detail]).all()
            and np.all(detail[:, 1] <= losses[:, 0]+DELTA)
            and np.allclose(detail[:, 0]+c*c, detail[:, 1], rtol=1e-12, atol=1e-14), "loss contract")
    rows, weights = [], []
    for j, m in enumerate(METHODS):
        improvement = losses[base]-losses[j]
        useful = wins(losses[base], losses[j])
        central = useful and wins(core[base], core[j])
        shape = useful and wins(detail[base], detail[j])
        damaged = detail[j, 0]-detail[base, 0] > 1e-8
        attenuated = damaged and 0 <= b[j] < b[base] <= a
        db, da = amplitude(a, b[base], b[j])
        row = dict(case=k, group=group, family=family, regime=regime, method=m,
                   h=losses[j, 0], d=losses[j, 1], gain_h=improvement[0], gain_d=improvement[1],
                   inner_h=core[j, 0], inner_d=core[j, 1], a=a, b=b[j], c=c[j],
                   p=detail[j, 0], l=detail[j, 1], useful=int(useful), central=int(central),
                   shape=int(shape), same=int(central and shape), worse=int(min(improvement) < -DELTA),
                   amp_worse=int(damaged), strict=int(attenuated), lossy=int(useful and attenuated),
                   B_gain_m=db, amp_gain_m=da, B_worse=int(db < -DELTA), amp_abs_worse=int(da < -DELTA),
                   action="", why="", lb_h="", lb_d="", gap="", lo="", hi="", miss="",
                   B_gain_lb_m="", amp_gain_lb_m="", B_gap="", amp_gap="")
        if m != "plane":
            v = notes[m]
            lo, hi = v["interval"]
            lh, ld = v["lb"]
            why = v["why"] if m != "full" else ("moved" if v["moved"] else "risk")
            row.update(action=int(v["moved"]), why=why, lb_h=lh, lb_d=ld,
                       gap=int(max(lh-improvement[0], ld-improvement[1]) > DELTA),
                       lo=lo, hi=hi, miss=int(not lo <= theta <= hi))
            if m in ("signed", "strict"):
                bound = v["B_gain_lb_m"]
                amp = v["amp_gain_lb_m"] if v["amp_gain_lb_m"] is not None else ""
                row.update(B_gain_lb_m=bound, amp_gain_lb_m=amp, B_gap=excess(bound, db),
                           amp_gap=excess(amp, da))
            w = v["weights"]
            weights.append(dict(case=k, method=m, names="|".join(v["names"]),
                                waves="|".join(map(str, v["waves"])),
                                **{f"w{i}": q for i, q in enumerate(w+[""]*(8-len(w)))}))
        rows.append(row)
    return rows, weights


def reports(items, folder, signatures, dev):
    n = 4 if dev else 64
    require(set(items) == set(signatures) == {f"{i:04d}" for i in range(n*12)}, "cases")
    rows, weights = [], []
    for idx, (g, t) in sorted(items.items()):
        payload = (folder/(idx+".bin")).read_bytes()
        require(sha(payload) == signatures[idx], "prediction digest")
        r, w = scene(idx, g, t, payload)
        rows.extend(r)
        weights.extend(w)
    require(len(weights) == n*12*3, "weights")
    groups, summary = summarize_all(rows, n, dev)
    rows.sort(key=lambda r: (r["group"], FAMILIES.index(r["family"]), CONDITIONS.index(r["regime"]),
                             METHODS.index(r["method"])))
    return {"scenes.csv": table(rows), "trials.csv": table(groups),
            "summary.json": encode(summary), "weights.csv": table(weights)}
