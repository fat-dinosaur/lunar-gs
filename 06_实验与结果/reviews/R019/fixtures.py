"""Construct aggregate-only, clearly synthetic table fixtures in memory. No run files."""
from hashlib import sha256
from itertools import product
from math import comb, sqrt
import csv
import io
import json

import numpy as np
from scipy.stats import binomtest

from accept_public import review
from snapshot import FREEZE


def digest(b):
    return sha256(b).hexdigest()


def raw(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def table(rows):
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode("utf-8")


def fake_counts(success):
    # Synthetic reference formed via unordered counting, unlike the auditor's path recursion.
    size = 90_000_000

    def prob(m, k):
        mass = sum(comb(m, j)*comb(size-m, 40-j) for j in range(k, 41))
        return mass/comb(size, 40)

    def invert(k):
        lo, hi = -1, size
        while hi-lo > 1:
            mid = (lo+hi)//2
            if prob(mid, k) >= .025:
                hi = mid
            else:
                lo = mid
        return hi/size

    return dict(finite_p=prob(size//2, success),
                finite_interval=[invert(success), 1-invert(40-success)],
                iid_reference_p=sum(comb(40, k) for k in range(success, 41))/2**40,
                iid_reference_interval=list(binomtest(success, 40).proportion_ci(.95, method="exact")),
                reject=success >= 26)


def fields(d):
    """Only P differs. Rim and floor move oppositely by d/2 in this mock summary."""
    return dict(L=d, J=d/3, abs_P=d, abs_M=0., abs_F=0., MAE=d/6,
                paint=0., B=0., mae_P=d/2, mae_M=0., mae_F=0.)


def lost(entry):
    for k in ("L", "J", "abs_P", "MAE", "B", "mae_P"):
        entry[k] = None


def fixtures(failure=False):
    jobs, cells, contrasts, blocks = [], [], [], []
    setup = timed = 0
    peak = 0
    flags = list(product((0, 1), repeat=3))
    for index in range(40):
        default, marginal = [], []
        cond = list(product((4, 16), (8, 12), (0, 1)))
        for ci, (angle, diameter, changed) in enumerate(cond):
            base = dict(block=index, angle=angle, diameter=diameter, changed=changed)
            incomplete = failure and index == ci == 0
            coverage = float(not incomplete)
            span = dict(coverage=coverage, rim=coverage, floor=coverage)
            for k, label in enumerate(("P", "M", "F")):
                job = 3*(8*index+ci)+k
                position, ns, memory = 959-job, 1000+job, 1_000_000+job
                setup += ns
                peak = max(peak, memory)
                jobs.append(dict(**base, world=label, id=f"{position:064x}", job_sha=f"{1000+job:064x}",
                                 pack_sha=f"{2000+job:064x}", start_sha=f"{3000+job:064x}",
                                 setup_ns=ns, peak_bytes=memory, position=position, shard=position % 2))

            def amplitude(t, a, h):
                return (3*(8+index % 5+ci+t+2*a+4*h)/512) if index < 26 else 0.

            for method in ("gs", "pull", "none"):
                for t, a, h in flags:
                    if method == "none" and not t:
                        continue
                    fail_arm = incomplete and method == "gs" and (t, a, h) == (1, 0, 1)
                    for step in (25, 100):
                        d = amplitude(t, a, h) if (method, step) in (("pull", 100), ("gs", 25)) else 0.
                        if method == "none":
                            d = .125 if not h else .25
                        row = dict(**base, **span, renderer=method, T=t, A=a, H=h, step=step)
                        for k, world in enumerate(("P", "M", "F")):
                            bad = fail_arm and k == 0
                            err = d if not k else 0.
                            truth = .125 if k else 1.
                            duration = 2000+index+k
                            if step == 100:
                                timed += duration
                            row.update({"status_"+world: "numeric" if bad else "ok", "fit_ns_"+world: duration,
                                        "own_"+world: float(not bad), "truth_"+world: truth,
                                        "pred_"+world: None if bad else truth+err,
                                        "e_"+world: None if bad else err})
                        row.update(fields(d))
                        if fail_arm:
                            lost(row)
                        cells.append(row)
            for t, a, h in flags:
                for step in (25, 100):
                    gain = amplitude(t, a, h)*(1 if step == 100 else -1)
                    pair = dict(**base, **span, T=t, A=a, H=h, step=step,
                                **fields(gain), rms=abs(gain)/sqrt(12))
                    if incomplete and (t, a, h) == (1, 0, 1):
                        lost(pair)
                        pair["rms"] = None
                    contrasts.append(pair)
                    if step == 100:
                        marginal.append(gain)
                        if (t, a, h) == (1, 0, 1):
                            default.append(gain)
        bad = failure and index == 0
        success = index < 26 and not bad
        reasons = []
        if bad:
            reasons = ["coverage_or_numeric"]+[mode+"_"+name for mode in ("default", "marginal")
                                                for name in ("L", "J", "abs_P", "MAE")]
        elif not success:
            reasons = ["L_wins", "default_L", "default_J", "marginal_L", "marginal_J"]
        row = dict(block=index, complete=int(not bad), wins=(7 if bad else 8 if success else 0),
                   failure="|".join(reasons), success=int(success))
        means = dict(default=sum(default)/8, marginal=sum(marginal)/64)
        for flag, bit in zip(("T", "A", "H"), (1, 2, 4), strict=True):
            means["interaction_"+flag] = 3*bit/512 if index < 26 else 0.
        for name, m in means.items():
            metrics = fields(m)
            if bad:
                lost(metrics)
            row.update({name+"_"+k: v for k, v in metrics.items()})
        blocks.append(row)
    wins = 25 if failure else 26
    complete = 39 if failure else 40
    receipt = dict(study="E009", phase="formal", freeze=FREEZE, jobs=960, signed_arms=19200,
                   input_release=digest(b"R019-synthetic-release"), prediction_root=digest(b"R019-synthetic-root"),
                   numeric_failures=int(failure), max_worker_bytes=peak,
                   sum_fit_seconds=timed/1.e9, sum_setup_seconds=setup/1.e9)
    summary = dict(units=40, successes=wins, complete=complete, fraction=wins/40,
                   confirmation=fake_counts(wins), paired={}, bootstrap=None, receipt=receipt,
                   continuous_status="incomplete: no complete-case inference" if failure else "complete")
    if not failure:
        summary["bootstrap"] = dict(replicates=10000, unit="block", method="percentile")
        ids = np.random.default_rng(3).integers(40, size=(10000, 40))
        for name in means:
            for k in fields(0.):
                field = name+"_"+k
                v = np.array([block[field] for block in blocks], float)
                summary["paired"][field] = dict(mean=float(v.mean()), minimum=float(v.min()),
                                                maximum=float(v.max()), minimum_block=int(v.argmin()),
                                                interval=np.percentile(v[ids].mean(1), [2.5, 97.5]).tolist())
    return dict(zip(("jobs.csv", "cells.csv", "contrasts.csv", "blocks.csv"),
                    (jobs, cells, contrasts, blocks), strict=True)), summary


def packaged(tables, summary):
    body = {name: table(rows) for name, rows in tables.items()}
    summary["files"] = {name: dict(sha256=digest(content), rows=len(tables[name])) for name, content in body.items()}
    body["summary.json"] = raw(summary)
    return (body, digest(body["summary.json"]), summary["receipt"]["input_release"],
            summary["receipt"]["prediction_root"])


def selftest():
    tables, summary = fixtures(False)
    issued = packaged(tables, summary)
    positive = review(*issued)
    assert positive["passed_blocks"] == 26 and positive["confirmation"]["reject"]
    refusals = {}

    def reject(name, inputs):
        try:
            review(*inputs)
        except ValueError as e:
            refusals[name] = str(e)
            return
        raise AssertionError(name)

    reject("summary_digest", (issued[0], "0"*64, *issued[2:]))
    reject("receipt_root", (*issued[:3], "0"*64))
    altered = issued[0].copy()
    altered["jobs.csv"] += b"\n"
    reject("file_digest", (altered, *issued[1:]))

    def patch(name, obj, field, value):
        old = obj[field]
        obj[field] = value
        try:
            reject(name, packaged(tables, summary))
        finally:
            obj[field] = old

    jobs, cells, contrasts, blocks = [tables[name+".csv"] for name in ("jobs", "cells", "contrasts", "blocks")]
    patch("duplicate_job_id", jobs[0], "id", jobs[1]["id"])
    patch("shard", jobs[0], "shard", 0)
    patch("duplicate_cell", cells, 1, cells[0])
    patch("cell_truth", cells[1], "truth_P", 2.)
    patch("nonfinite", cells[1], "mae_P", float("nan"))
    patch("incorrect_sign", cells[0], "e_P", -cells[0]["e_P"])
    patch("mismatched_checkpoint_time", cells[1], "fit_ns_M", 7000)
    patch("H0_control", cells[36], "pred_P", 1.5)
    patch("false_common_coverage", cells[39], "rim", 0.)
    patch("infeasible_rms", contrasts[0], "rms", 0.)
    patch("contrast_reversal", contrasts[1], "L", -contrasts[1]["L"])
    patch("wrong_default", blocks[0], "default_L", blocks[0]["marginal_L"])
    patch("wrong_interaction", blocks[0], "interaction_H_MAE", 0.)
    patch("forged_success", blocks[0], "success", 0)
    patch("twice_fit_time", summary["receipt"], "sum_fit_seconds", .0775872)
    patch("finite_replaced_by_iid", summary["confirmation"], "finite_p",
          summary["confirmation"]["iid_reference_p"])
    patch("wrong_resampling", summary["paired"]["default_J"], "interval", [0., 0.])
    missing = tables["blocks.csv"].pop()
    reject("missing_block", packaged(tables, summary))
    tables["blocks.csv"].append(missing)
    tables, summary = fixtures(True)
    failure = review(*packaged(tables, summary))
    assert failure["passed_blocks"] == 25 and not failure["confirmation"]["reject"]
    assert failure["complete"] == 39 and failure["recomputed_continuous_fields"] == 0
    patch("silent_complete_cases", summary, "paired", {"default_L": {"mean": .0123}})
    return dict(scope="synthetic fixtures only", accepted_complete_k=positive["passed_blocks"],
                accepted_incomplete_k=failure["passed_blocks"], negative_mutations=refusals)


def gate_checks():
    """Pure rule tests; metric combinations here isolate comparisons, not physical maps."""
    from accept_public import block_check, METRICS, SWITCHES
    checks = []
    specs = (("equal", .02, 8, ""), ("strict", .0625, 6, ""),
             ("five", .0625, 5, "L_wins"),
             ("just_below", float(np.nextafter(.02, 0.)), 8, "default_L|marginal_L"))
    for name, gain, nwins, why in specs:
        primary = []
        for index in range(8):
            values = dict.fromkeys(METRICS, -.01)
            values.update(L=gain if index < nwins else 0., J=.01)
            primary += [(f, values) for f in SWITCHES]
        row = dict(block="0", complete="1", success=str(int(not why)), wins=str(nwins), failure=why)
        for level in ("default", "marginal", "interaction_T", "interaction_A", "interaction_H"):
            for m in METRICS:
                v = gain*nwins/8 if m == "L" else .01 if m == "J" else -.01
                row[level+"_"+m] = repr(0. if level.startswith("interaction") else v)
        _, success = block_check(0, row, True, primary)
        assert success == int(not why)
        checks.append(name)
    return checks
