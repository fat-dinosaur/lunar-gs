"""Audit the released E030 ledger and derive both plates without any image inputs."""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1] / "replication/E030"
ROOT = HERE.parents[2]
CODE = ROOT / "05_算法代码/shape_gate"
NATIVE, CONE, REF = "native_score", "cone_score", "profile_abs"
METHODS = NATIVE, CONE, REF
EVAL = range(160, 288)
ANCHOR = "4a0476176e9697f8e863dcbcd04f12d94e20f196c109e1f5a420da32ffc7bde8"
TABLE_HASH = "cd779a17cc047737df7eb3c395299d888183c5c2a0bee86ccb449e057e71bda2"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    need(sha256(data).hexdigest() == expected, path.name)
    return data


def load():
    lock = json.loads(checked(REC/"predictions.lock.json", ANCHOR))
    seeds = json.loads(checked(REC/"seeds.lock.json", lock["run"]))
    ledger = json.loads(checked(REC/"draw.json", seeds["sha256"]))
    need(ledger["revision"] == seeds["revision"] and not lock["pilot"] and
         len(ledger["seeds"]) == 288 and lock["rows"] == 9728, "draw")
    for path in (CODE/"gate.py", CODE/"scene.py", HERE.parents[1]/"protocols/E030_实施.md"):
        checked(path, seeds["inputs"][path.relative_to(ROOT).as_posix()])
    # Only this standalone, standard-library scoring file is executed.
    spec = spec_from_file_location("e030_scoring", CODE/"gate.py")
    gate = module_from_spec(spec)
    spec.loader.exec_module(gate)
    manifest = json.loads(checked(REC/"tables/tables.json", TABLE_HASH))
    tables = {}
    for name, key in (("predictions", "predictions"), ("truth", "sidecar"),
                      ("maxima", "calibration_maxima"), ("cost", "cost")):
        record = manifest[name+".csv"]
        rows = []
        for part in record["parts"]:
            data = checked(REC/"tables"/part["name"], part["sha256"])
            sub = gate.csv_rows(data)
            need(len(sub) == part["rows"], part["name"])
            rows.extend(sub)
        need(len(rows) == record["rows"] and
             gate.digest(gate.csv_bytes(rows)) == record["sha256"] == lock[key+"_sha256"], name)
        tables[name] = rows
    pred, truth = tables["predictions"], tables["truth"]
    groups, summary, details, maxima = gate.score(pred, truth, lock["thresholds"])
    need(gate.csv_bytes(details) == (REC/"details.csv").read_bytes(), "secondary scores")
    need(gate.csv_bytes([dict(group=i, **v) for i, v in enumerate(maxima)]) ==
         gate.csv_bytes(tables["maxima"]), "calibration")
    return gate.joint_rows(pred, truth), groups, summary, ledger, maxima


def point(method, row, cut):
    depth = float(row[method.split("_")[0]])
    value = abs(depth) if method == REF else float(row[method])
    fired = value > cut[method]
    return depth, value, fired, depth if fired else 0.


def geometry(seed):
    # Only streams 0 and 1 of shape_gate/scene.py::parameters, non-pilot draw.
    words = [(seed >> (32*i)) & 0xffffffff for i in range(4)]

    def rng(index):
        return np.random.Generator(np.random.PCG64([30, 0, *words, index]))
    w, east, north = rng(0).uniform([4., -1., -1.], [7., 1., 1.])
    return dict(w_m=w, east_m=east, north_m=north, deep_m=rng(1).uniform(.8, 2.4))


def example(pairs, cut, seeds):
    alerts = [(t, p) for g in EVAL for t, p in pairs[g] if t["world"] in ("F", "M")
              and point(CONE, p, cut)[2]]
    need(len(alerts) == 1, "not a unique flat alarm")
    t0 = alerts[0][0]
    g, law = int(t0["group"]), t0["law"]
    need((g, law, t0["world"], t0["turn"]) == (196, "ls", "M", "0"), "example")
    shape = geometry(seeds[g])
    cases = {}
    for t, p in pairs[g]:
        if t["law"] != law or t["world"] not in ("P", "M", "D10", "D20"):
            continue
        key = t["world"]+"_"+t["turn"]
        out = dict(slot=int(t["slot"]), truth_m=float(t["truth"]), image_sha256=t["image"])
        for m in METHODS:
            d, s, fired, z = point(m, p, cut)
            out[m] = dict(depth_m=d, score=s, score_over_cut=s/cut[m], fired=fired, report_m=z)
        cases[key] = out
    need(cases["M_0"]["image_sha256"] == cases["M_1"]["image_sha256"] and
         cases["P_0"]["truth_m"] == cases["P_1"]["truth_m"] == shape["deep_m"], "case identity")
    return dict(group=g, law=law, shape=shape, cases=cases)


def reversal(pairs, cut):
    """Find the only group with fewer D10 hits for both score rules."""
    candidates = []
    for g in EVAL:
        rates, rows = Counter(), {}
        for t, p in pairs[g]:
            w, k = t["world"], int(t["turn"])
            if w not in ("D10", "D20"):
                continue
            lo, hi = (.05, .15) if w == "D10" else (.10, .30)
            for m in (NATIVE, CONE):
                _, s, fired, z = point(m, p, cut)
                ok = lo <= z <= hi
                rates[m, w, k] += ok
                if w == "D10":
                    rows[m, t["law"], k] = dict(slot=int(t["slot"]), report_m=z, score=s,
                                                score_over_cut=s/cut[m], fired=fired, hit=ok)
        if all(rates[m, "D10", 1] < rates[m, "D10", 0] for m in (NATIVE, CONE)):
            candidates.append((g, rates, rows))
    (g, rates, rows), = candidates
    lost = [law for law in ("lambert", "ls", "mixture", "power")
            if all(rows[m, law, 0]["hit"] and not rows[m, law, 1]["hit"] for m in (NATIVE, CONE))]
    law, = [law for law in lost if all(rows[m, law, 1]["score"] > rows[m, law, 0]["score"]
                                        for m in (NATIVE, CONE))]
    need((g, law) == (176, "power"), "reverse example")
    return dict(group=g, law=law, shared_losses={l: {m: [rows[m, l, i] for i in (0, 1)]
                for m in (NATIVE, CONE)} for l in lost}, **{m: dict(points=[rows[m, law, i] for i in (0, 1)],
                hits={w: [rates[m, w, i] for i in (0, 1)] for w in ("D10", "D20")})
                for m in (NATIVE, CONE)})


def counts(pairs, groups, summary):
    results = {}
    cut = summary["thresholds"]
    group_rows = {i: {"group": i} for i in EVAL}
    for m in METHODS:
        flags, flips = Counter(), Counter()
        by_turn = [Counter(hit=0, rejected_hit=0, rejected_miss=0, reported_miss=0) for _ in range(2)]
        opposite = []
        for g in EVAL:
            values = {}
            hits = [0, 0]
            alerts = 0
            for t, p in pairs[g]:
                d, _, fire, z = point(m, p, cut)
                w, k = t["world"], int(t["turn"])
                if w in ("M", "F"):
                    alerts += int(fire)
                if w not in ("D10", "D20"):
                    continue
                low, high = (.05, .15) if w == "D10" else (.10, .30)
                if m == REF and fire:
                    need(z > high, "profile overshoot")
                raw_ok = low <= d <= high
                ok = low <= z <= high
                values[w, t["law"], k] = (ok, int(t["slot"]))
                hits[k] += int(ok)
                outcome = ("hit" if ok else "reported_miss" if fire else
                           "rejected_hit" if raw_ok else "rejected_miss")
                by_turn[k][outcome] += 1
            need(len(values) == 16 and groups[g-160][m+"_hits"] == sum(hits)
                 and groups[g-160][m+"_false"] == alerts, f"score {m} {g}")
            for (w, law, k), (ok, slot) in values.items():
                if k:
                    continue
                later, other = values[w, law, 1]
                flips["loss" if ok and not later else "gain" if later and not ok else
                      "both" if ok else "neither"] += 1
                if ok and not later:
                    opposite.append([g, w, law, slot, other])
            flags["higher" if hits[1] > hits[0] else "same" if hits[0] == hits[1] else "lower"] += 1
            group_rows[g].update({m+"_nominal": hits[0], m+"_virtual": hits[1], m+"_alerts": alerts})
        total = by_turn[0]+by_turn[1]
        raw = summary["methods"][m.split("_")[0]+"_raw"]["primary_success"]
        final = summary["methods"][m]["primary_success"]
        need(sum(total.values()) == 2048 and raw == total["hit"]+total["rejected_hit"]
             and final == total["hit"], "gate accounting")
        results[m] = dict(before=raw, after=final, rejected=total["rejected_hit"]+total["rejected_miss"],
                          reported_miss=total["reported_miss"], by_turn=by_turn,
                          paired_groups=flags, paired_conditions=flips, lost_conditions=opposite,
                          false_groups=summary["methods"][m]["flat_groups"])
    ordered = sorted(group_rows.values(), key=lambda r: (r[NATIVE+"_nominal"]+r[CONE+"_nominal"], r["group"]))
    cols = []
    for i, row in enumerate(ordered, 1):
        cols.append(dict(column=i, **row))
    diffs = [r[NATIVE+"_hits"] - r[CONE+"_hits"] for r in groups]
    comparison = dict(wins=sum(x > 0 for x in diffs), ties=diffs.count(0),
                      losses=sum(x < 0 for x in diffs), net_conditions=sum(diffs))
    return results, cols, comparison


def derive():
    pairs, groups, summary, ledger, maxima = load()
    case = example(pairs, summary["thresholds"], ledger["seeds"])
    decomposition, columns, comparison = counts(pairs, groups, summary)
    need(.30 < summary["thresholds"][REF] and summary["passed"] and
         not summary["met_75_and_passed"], "scope of main result")
    data = dict(frozen_revision=ledger["revision"], prediction_lock_sha256=ANCHOR,
                table_manifest_sha256=TABLE_HASH, example=case, thresholds=summary["thresholds"],
                main=summary["methods"][NATIVE], main_criteria=summary["criteria"],
                main_mean_bound=summary["mean_gain_check"], main_p=summary["main_p_one_sided"],
                native_errors=summary["errors"]["native_error"],
                native_winner_unsettled=summary["rows"]-summary["convergence"]["winner"],
                reversal=reversal(pairs, summary["thresholds"]),
                methods=decomposition, native_vs_cone=comparison)
    return data, columns, [row[REF] for row in maxima]
