"""Development only. No official lock, home or draw. All scratch stays in this new package."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import custody27 as run
from predict27 import METHODS, audit_files, infer, pack, require, sha, unpack
from score27 import amplitude, excess, scene, wins
from ballots27 import COUNTS, MEANS, summarize_all, group_scores, FAMILIES, CONDITIONS
import numpy as np


def reject(fun):
    try:
        fun()
    except (ValueError, KeyError, TypeError, OSError):
        return
    raise AssertionError("invalid input accepted")


def artificial():
    require(np.allclose(amplitude(1., .9, 1.3), (.4, -.2)), "overshoot")
    require(np.allclose(amplitude(1., .9, 1.05), (.15, .05)), "valid crossing")
    require(excess("", -2.) == "" and not excess(1e-10, 0.) and
            excess(np.nextafter(1e-10, np.inf), 0.) == 1, "accounting boundary")
    require(wins(np.array([100., 100.]), np.array([99., 99.])) and
            not wins(np.array([1e-8, 2e-8]), np.zeros(2)), "usefulness")
    fake = {}
    for g in range(64):
        for f in FAMILIES:
            for c in CONDITIONS:
                for m in METHODS:
                    risk = m != "plane"
                    sig = m in ("signed", "strict")
                    amp = m == "strict"
                    r = dict.fromkeys((*MEANS, *COUNTS), 0)
                    r.update(group=g, family=f, regime=c, method=m, action=1 if risk else "",
                             lb_h=.1 if risk else "", lb_d=.1 if risk else "", gap=0 if risk else "",
                             miss=0 if risk else "", why="moved" if risk else "",
                             B_gain_lb_m=.0009 if sig else "", B_gap=0 if sig else "",
                             amp_gain_lb_m=.0008 if amp else "", amp_gap=0 if amp else "")
                    fake[g, f, c, m] = r
    for g in range(64):
        for c in ("middle", "stress"):
            strict = fake[g, "rim", c, "strict"]
            if g < 32:
                strict.update(useful=1, central=1)
                if g < 16:
                    strict.update(B_gain_lb_m=.001, amp_gain_lb_m=.001, shape=1, same=1)
            if 10 <= g < 18:
                fake[g, "rough", c, "full"].update(useful=1, central=1, shape=1, same=1)
            if 8 <= g < 32:
                fake[g, "rough", c, "signed"].update(useful=1, B_gain_lb_m=.001)
        # Same group but distinct cases cannot be pooled.
        fake[g, "crater", "middle", "strict"].update(B_gain_lb_m=.001, amp_gain_lb_m=.001)
        fake[g, "crater", "stress", "strict"].update(useful=1, shape=1)
        fake[g, "smooth", "nominal", "strict"].update(worse=1)
        fake[g, "smooth", "stress", "signed"].update(worse=1)
    rows = list(fake.values())
    _, d = summarize_all(rows, 64, False)
    require(all(d["passed"].values()) and d["votes"]["useful"]["strict"] == 32
            and d["votes"]["useful_amp_1mm"]["strict"] == 16
            and d["pairs"]["H4"]["net"] == d["pairs"]["H5"]["net"] == 8
            and d["pairs"]["H4"]["lost"] == [16, 17]
            and d["pairs"]["H5"]["ties"] == 40, "ballots")
    probe = fake[3, "smooth", "stress", "strict"]
    for key in ("worse", "gap", "B_gap", "amp_gap", "B_worse", "amp_abs_worse"):
        probe[key] = 1
        require(group_scores(rows, 64)[3]["stress_failure"] == 1, key)
        probe[key] = 0
    probe.update(B_gain_lb_m=.001, amp_gain_lb_m="")
    reject(lambda: group_scores(rows, 64))
    reject(lambda: group_scores(rows[:-1]+[rows[0]], 64))
    reject(lambda: run.commitment(run.DEV, False))
    reject(lambda: run.commitment(b"", True))


def inspect_dev(folder):
    records = run.inputs(run.DEV, True)
    old = {}
    with (run.ALG/"morph_linear/release.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["mode"] == "calibrated":
                m = "full" if row["method"] == "E026" else row["method"]
                old[int(row["group"]), row["family"], row["regime"], m] = row
    require(len(old) == 96, "development controls")
    peak = 0.
    for idx, (_, g, t, _) in records.items():
        raw = (folder/"work/out"/(idx+".bin")).read_bytes()
        part, _ = scene(idx, g, t, raw)
        if t["regime"] == "middle":
            continue
        for r in part[1:]:
            prior = old.pop((g, r["family"], r["regime"], r["method"]))
            require(int(prior["step"]) == r["action"] and
                    (r["method"] == "full" or r["why"] == prior["why"]), "old decision")
            for a, b in (("gain0","gain_h"), ("gain1","gain_d"), ("lb0","lb_h"), ("lb1","lb_d"),
                         ("A","a"), ("B","b"), ("C","c"), ("B_gain","B_gain_m"), ("amp_gain","amp_gain_m"),
                         ("B_gain_lb_m","B_gain_lb_m"), ("amp_gain_lb_m","amp_gain_lb_m")):
                if prior[a] == "":
                    require(r[b] == "", "unpromised")
                else:
                    peak = max(peak, abs(float(prior[a])-r[b]))
    require(not old and peak <= 1e-10, "development difference "+str(peak))
    print("96 public endpoint controls, max abs", peak, flush=True)
    return records


def attacks(folder, records):
    idx = "0000"
    w = folder/"work"
    out = w/"out"/(idx+".bin")
    raw = out.read_bytes()
    pred = (folder/"prediction.json").read_bytes()
    require(len(run.solve_files()) == 17 and not (w/"code/relief_fission/private.py").exists(), "whitelist")
    reject(lambda: unpack(raw[:-1]))
    maps, notes = unpack(raw)
    notes["strict"]["why"] = "invented"
    reject(lambda: pack(maps, notes))
    maps, notes = unpack(raw)
    notes["strict"]["amp_gain_lb_m"] = None
    reject(lambda: pack(maps, notes))
    maps, notes = unpack(raw)
    notes["signed"]["B_gain_lb_m"] += .1
    reject(lambda: pack(maps, notes))
    reject(lambda: run.validate_prediction(folder, run.DEV, True, pred+b" "))
    out.write_bytes(raw[:-1])
    reject(lambda: run.validate_prediction(folder, run.DEV, True, pred))
    out.write_bytes(raw)
    extra = w/"in"/"extra.bin"
    extra.write_bytes(b"extra")
    reject(lambda: audit_files(w/"in", {k: r[0] for k,r in records.items()}, "bin"))
    extra.unlink()
    (w/"input.json").write_bytes(b"{}")
    reject(lambda: run.validate_prediction(folder, run.DEV, True, pred))
    # Predict only from y, even with an entirely different finite secondary array.
    src = records[idx][3]
    changed = src[:len(src)//2]+bytes(len(src)//2)
    start = time.perf_counter()
    require(infer(changed) == raw, "secondary field changed prediction")
    warm = time.perf_counter()
    require(infer(src) == raw, "same-scene repeat")
    print("cold, warm seconds", round(warm-start, 3), round(time.perf_counter()-warm, 3))


def main():
    artificial()
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=".dev27-", dir=HERE) as d:
        a, b = Path(d)/"a", Path(d)/"b"
        first = run.replay(a, True)
        first_done = time.perf_counter()
        print("first 48", round(first_done-start, 2), sha(first["summary.json"]), flush=True)
        second = run.replay(b, True)
        print("second 48", round(time.perf_counter()-first_done, 2), flush=True)
        require(first == second, "scores differ")
        for name in (*run.STAGES, "scores/receipt.json"):
            require((a/name).read_bytes() == (b/name).read_bytes(), "replay differs "+name)
        for i in range(48):
            rel = f"work/out/{i:04d}.bin"
            require((a/rel).read_bytes() == (b/rel).read_bytes(), "prediction differs")
        report = json.loads(first["summary.json"])
        require(report["passed"] is None and report["rows"] == 192, "development labels")
        print("prediction", sha((a/"prediction.json").read_bytes()), "actions",
              [report["details"][r]["all"]["strict"]["action"] for r in CONDITIONS], flush=True)
        attacks(a, inspect_dev(a))
    print("E027 development OK")


if __name__ == "__main__":
    require(len(sys.argv) == 1 and sys.flags.isolated and sys.dont_write_bytecode, "use -I -B")
    main()
