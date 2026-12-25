"""Fixed analytic experiment. Evaluate geometry only after image-only fitting."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy

from synthetic import CENTERS, MIDDLE, MODES, NEGATIVE, POSITIVE, images, truth
from ties import line_offset, match_pair


BASE = Path(__file__).resolve().parent
METHODS = ("zncc", "gated", "translation", "affine")
SEEDS = {"develop": 3, "verify": 9}


def stats(err, normal, axis, confidence):
    if not len(err):
        return {"count": 0}
    norm = np.linalg.norm(err, axis=1)
    q = max(len(err)//4, 1)
    order = np.argsort(confidence, kind="stable")
    return dict(count=len(norm), mean_px=float(norm.mean()), p90_px=float(np.percentile(norm, 90)),
                cross_abs_px=float(np.abs(err @ normal).mean()),
                parallel_abs_px=float(np.abs(err @ axis).mean()), over_half=int((norm > 0.5).sum()),
                low_q_px=float(norm[order[:q]].mean()), high_q_px=float(norm[order[-q:]].mean()))


def evaluate(stage):
    cases = []
    pool = {method: [] for method in METHODS}
    for mode in MODES:
        for degrees in (0, 28):
            left, right, e, line = images(SEEDS[stage], mode, degrees)
            n = np.array([-e[1], e[0]])
            results = {}
            for method in METHODS:
                results[method] = match_pair(left, right, centers_xy=CENTERS, parallax_xy=e,
                                             line_xy=line, method=method)
            # No object above has access to visibility or geometric ground truth.
            displacement, masked, expected = truth(mode, e, line)
            rows = {}
            common = results["affine"]["accepted"] & results["gated"]["accepted"] & ~masked
            for method, result in results.items():
                trend = mode == "drift"
                correction = line_offset(result, at_line=MIDDLE, trend=trend)
                good = result["accepted"]
                row = dict(accepted=int(good.sum()), rejected=dict(Counter(result["reason"][~good])),
                           line_ok=correction["accepted"], line_status=correction["reason"])
                if correction["accepted"]:
                    row.update(offset=correction["offset_px"], scatter=correction["scatter_px"],
                               slope=correction["slope"], inliers=correction["inliers"])
                    if mode not in NEGATIVE:
                        pred = correction["offset_px"]+correction["slope"]*(CENTERS[:, 1]-MIDDLE)
                        row.update(intercept_error=float(correction["offset_px"]-np.median(expected)),
                                   line_mae=float(np.abs(pred-expected).mean()))
                if mode not in NEGATIVE:
                    err = result["delta_xy"]-displacement
                    usable = good & ~masked
                    row.update(available=int((~masked).sum()), obscured=int(masked.sum()),
                               accepted_obscured=int((good & masked).sum()),
                               geometry=stats(err[usable], n, e, result["confidence"][usable]),
                               dark_geometry=stats(err[good & masked], n, e,
                                                   result["confidence"][good & masked]))
                    if mode in POSITIVE:
                        pool[method].append(np.column_stack((err[usable] @ e, err[usable] @ n,
                                                            result["confidence"][usable])))
                    if method in ("affine", "gated"):
                        row["common"] = stats(err[common], n, e, result["confidence"][common])
                rows[method] = row
            cases.append(dict(mode=mode, degrees=degrees, methods=rows))
    totals = {}
    for method in METHODS:
        pos = [c["methods"][method] for c in cases if c["mode"] in POSITIVE]
        neg = [c["methods"][method] for c in cases if c["mode"] in NEGATIVE]
        clean = [c["methods"][method] for c in cases if c["mode"] in POSITIVE[:3]]
        err = np.vstack(pool[method])
        info = stats(err[:, :2], np.array([0., 1.]), np.array([1., 0.]), err[:, 2])
        info.update(eligible=sum(row["available"] for row in pos),
                    dark=sum(row["obscured"] for row in pos),
                    dark_accepted=sum(row["accepted_obscured"] for row in pos),
                    false=sum(row["accepted"] for row in neg), negatives=len(neg)*len(CENTERS),
                    false_line=sum(row["line_ok"] for row in neg),
                    failed_line=sum(not row["line_ok"] for row in pos),
                    clean_line_pass=sum(row.get("line_mae", np.inf) <= 0.10 for row in clean))
        if method in ("affine", "gated"):
            count = sum(row["common"]["count"] for row in pos)
            info["shared_count"] = count
            info["shared_cross"] = (sum(row["common"]["count"]*row["common"].get(
                "cross_abs_px", 0.) for row in pos)/count if count else None)
        totals[method] = info
    x = totals["affine"]
    decision = bool(x["count"] >= 0.60*x["eligible"] and x["shared_count"] > 0
                    and x["shared_cross"] < totals["gated"]["shared_cross"]
                    and x["false"] <= 0.05*x["negatives"] and x["clean_line_pass"] == 6)
    return dict(stage=stage, seed=SEEDS[stage], cases=cases, totals=totals, decision=decision)


def hashes():
    return {name: hashlib.sha256((BASE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in ("PROTOCOL.md", "ties.py", "synthetic.py", "development.py")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=SEEDS)
    stage = parser.parse_args().stage
    path = BASE/(stage+".json")
    if path.exists():
        parser.error("record exists")
    if stage == "verify":
        prior = json.loads((BASE/"develop.json").read_text(encoding="utf-8"))
        if prior["sha256_lf"] != hashes():
            parser.error("source files changed after development")
    start = time.perf_counter()
    report = evaluate(stage)
    report.update(seconds=time.perf_counter()-start, numpy=np.__version__,
                  scipy=scipy.__version__, sha256_lf=hashes())
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["totals"], "decision", report["decision"], "seconds", report["seconds"])


if __name__ == "__main__":
    main()
