"""Development only. Regenerate 4x12 images and predict before any scoring."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, scenes
import argparse
import csv
import json
import math
import numpy as np
import morph_linear
import blind_linear_risk
import paired_shape as model
from paired_shape.evidence import MODES
from predict27 import pack
from score27 import scene
from score26 import direct, inner, morphology, wins, THETA
from ballots27 import METHODS, summarize_all

GOALS = ("signed", "strict")
TOL = 1.e-10


def infer(y):
    out, note = blind_linear_risk.predict(y, noise="calibrated")
    b = out["plane"]
    items = {"plane": (b, {}), "full": (out["update"], note)}
    for goal in GOALS:
        old, info = morph_linear.predict(y, goal=goal)
        assert np.array_equal(old["plane"], b)
        items[goal] = old["update"], info
    data = model.prepare(y)
    assert np.array_equal(b, data[0])
    trained = model.axes(y)
    for mode in MODES:
        cols = model.extend(y, data, mode, trained)
        for goal in GOALS:
            ans, info = model.select(cols, mode, goal)
            json.dumps(info, allow_nan=False)
            assert info["coherent"], "benchmark contains contradictory witness"
            assert np.array_equal(ans["plane"], b)
            items[mode+"_"+goal] = ans["update"], info
    return items


def score(g, s, items):
    x, f, c = s["x"], s["family"], s["regime"]
    key = str(g)+"_"+f+"_"+c
    grids = np.stack([z for z, _ in items.values()])
    loss, core = direct(grids-x), inner(grids-x)
    m = [morphology(x, v) for v in grids]
    a = m[0]["truth_detail_rms_m"]
    b = np.array([v["aligned_detail_m"] for v in m])
    u = np.array([v["unmatched_rms_m"] for v in m])
    detail = np.column_stack([(a-b)**2, [v["detail_rmse_m"]**2 for v in m]])
    assert a > 0
    np.testing.assert_allclose(detail[:, 1], detail[:, 0]+u*u, atol=1.e-14, rtol=1.e-12)
    rows = []
    for j, (name, (z, v)) in enumerate(items.items()):
        gain = loss[0]-loss[j]
        db, da = float(b[j]-b[0]), float(abs(b[0]-a)-abs(b[j]-a))
        useful = wins(loss[0], loss[j])
        central = useful and wins(core[0], core[j])
        shape = useful and wins(detail[0], detail[j])
        damaged = detail[j, 0]-detail[0, 0] > 1.e-8
        attenuated = damaged and 0 <= b[j] < b[0] <= a
        row = dict(case=key, group=g, family=f, regime=c, method=name,
                   h=loss[j, 0], d=loss[j, 1], gain_h=gain[0], gain_d=gain[1],
                   inner_h=core[j, 0], inner_d=core[j, 1], a=a, b=b[j], c=u[j],
                   p=detail[j, 0], l=detail[j, 1], useful=int(useful), central=int(central),
                   shape=int(shape), same=int(central and shape), worse=int(min(gain)<-TOL),
                   amp_worse=int(damaged), strict=int(attenuated), lossy=int(useful and attenuated),
                   B_gain_m=db, amp_gain_m=da, B_worse=int(db < -TOL), amp_abs_worse=int(da < -TOL),
                   action="", why="", lb_h="", lb_d="", gap="", lo="", hi="", miss="",
                   B_gain_lb_m="", amp_gain_lb_m="", B_gap="", amp_gap="", leak="", weights="")
        if v:
            lo, hi = v["interval"]
            lh, ld = v["lb"]
            why = v.get("why", "moved" if v["moved"] else "risk")
            assert v["moved"] == (why == "moved") == any(v["weights"])
            if not v["moved"]:
                assert np.array_equal(grids[0], z) and lh == ld == 0
            else:
                assert min(lh, ld) >= 1.e-8
            row.update(action=int(v["moved"]), why=why, lb_h=lh, lb_d=ld,
                       gap=int(max(lh-gain[0], ld-gain[1]) > TOL),
                       lo=lo, hi=hi, miss=int(not lo <= THETA[c] <= hi),
                       leak=v.get("leak", ""),
                       weights="|".join(f"{k}={w:.12g}" for k, w in
                                        zip(v["names"], v["weights"], strict=True) if w))
            if name != "full":
                lb, la = v["B_gain_lb_m"], v["amp_gain_lb_m"]
                assert la is not None or (v["moved"] and name.endswith("signed"))
                row.update(B_gain_lb_m=lb, B_gap=int(lb-db>TOL))
                if la is not None:
                    row.update(amp_gain_lb_m=la, amp_gap=int(la-da>TOL))
        rows.append(row)
    # Exact match to original E027 scorer on its four unchanged methods, every field.
    old = pack({k: items[k][0] for k in METHODS}, {k: items[k][1] for k in METHODS[1:]})
    original, _ = scene(key, g, s, old)
    for candidate, ref in zip(rows[:4], original, strict=True):
        assert all(ref[k] == candidate[k] for k in ref)
    return rows


def reports(rows):
    groups = []
    for mode in ("old", *MODES):
        prefix = "" if mode == "old" else mode+"_"
        subset = [dict(r, method=r["method"].removeprefix(prefix)) for r in rows
                  if r["method"] in ("plane", "full", prefix+"signed", prefix+"strict")]
        votes, summary = summarize_all(subset, 4, True)
        assert summary["passed"] is None
        groups.extend(dict(mode=mode, **r) for r in votes)
        for method in (("full", *GOALS) if mode == "old" else GOALS):
            r = summary["relief"][method]
            print(mode, method, r["why"], *[r[k] for k in
                  ("useful", "same", "strict", "worse", "gap", "B_gap", "amp_gap")])
    return groups


def record(name, rows, write):
    path = HERE / name
    if write:
        with path.open("x", encoding="ascii", newline="") as f:
            doc = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            doc.writeheader()
            doc.writerows(rows)
    else:
        with path.open(encoding="ascii", newline="") as f:
            for i, (a, b) in enumerate(zip(csv.DictReader(f), rows, strict=True)):
                assert list(a) == list(b)
                for k, value in b.items():
                    if isinstance(value, (float, np.floating)):
                        assert math.isclose(float(a[k]), value, abs_tol=1.e-11, rel_tol=0.), (i, k)
                    else:
                        assert a[k] == str(value), (i, k)


def main():
    if not __debug__:
        raise SystemExit("assertions required")
    cli = argparse.ArgumentParser()
    flags = cli.add_mutually_exclusive_group(required=True)
    flags.add_argument("--record", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = cli.parse_args()
    batch = scenes()
    outputs = []
    for i, (_, s) in enumerate(batch):
        y = s["y"].copy()
        outputs.append(infer(y))
        assert np.array_equal(y, s["y"])
        if i%12 == 11:
            print(i+1, "predicted", flush=True)
    rows = []
    for (g, sample), result in zip(batch, outputs, strict=True):
        rows.extend(score(g, sample, result))
    assert len(rows) == 48*12
    groups = reports(rows)
    record("scenes.csv", rows, args.record)
    record("votes.csv", groups, args.record)
    print("recorded" if args.record else "matched", len(rows), len(groups))


if __name__ == "__main__":
    main()
