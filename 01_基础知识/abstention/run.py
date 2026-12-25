"""Rebuild AB01 deterministic examples, witnesses and compact certificates."""
import argparse
from copy import deepcopy
from fractions import Fraction as Q
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import scipy

import area
import local
import physical
import scenes
from model import Model, verify, interval
from solve import certify

ROOT = Path(__file__).resolve().parent


def examples():
    full = scenes.step()
    swapped = deepcopy(full)
    swapped["queries"][0].update(a="1/2", b=0)
    equal = scenes.step(0)
    return {
        "pair": (full, "improves", ["3/20", "7/20"]),
        "reverse": (swapped, "worse", ["-7/20", "-3/20"]),
        "tie": (equal, "tie", ["0", "0"]),
        "boundary": (scenes.step("4/5"), "no_worse", ["0", "8/25"]),
        "too_far": (scenes.step(1), "reversible", ["-1/5", "1/5"]),
        "two": (scenes.step("21/25"), "reversible", ["-21/625", "189/625"]),
        "three": (scenes.step("21/25", True), "improves", ["21/1250", "63/250"]),
        "no_texture": (scenes.flat(), "reversible", ["-5/4", "3/4"]),
        "wide_anchor": (dict(full, H=4), "reversible", ["-17/4", "15/4"]),
        "inconsistent": (scenes.conflict(), "empty_model", None)}


def endpoints(three):
    # Independent analytic endpoints. Physical step may move 2 cm inside a pixel.
    spec = scenes.step("21/25", three)
    m = Model(spec)
    records = []
    for direction in (-1, 1):
        h = Q(1, 2)+direction*(Q(7, 100) if three else Q(1, 10))
        step = Q(direction, 50)
        shifts = [Q(0)]+[Q(direction, 20)]*(len(m.views)-1)
        x = [Q(-25), step, Q(25)]
        parts = [(x[i], x[i+1], h-x[i]/2, h-x[i+1]/2, Q(i), Q(i)) for i in (0, 1)]
        readings = []
        for (s, _, edge, means, ids), t in zip(m.views, shifts):
            observed = physical.measure(parts, s, t, edge)
            assert all(l <= r <= u for r, (l, u) in zip(observed, means))
            readings.append(list(map(str, observed)))
        z = physical.encode(m, parts, shifts)
        physical.verify_witness(m, z)
        records.append(dict(h0=str(h), step=str(step), shift=list(map(str, shifts)), means=readings))
    assert local.strip(spec) == [[v["h0"] for v in records]]
    return records


def random_scenes():
    replay = 0
    for i, (spec, parts, shifts) in enumerate(physical.generated()):
        m = Model(spec)
        z = physical.encode(m, parts, shifts)
        physical.verify_witness(m, z)
        h = physical.interpolate(parts, Q(0))[0]
        assert any(a <= h <= b for a, b in map(interval, local.strip(spec)))
        # No LP is needed to certify the sampled scene as physically feasible.
        if i % 10 == 0:
            report, proof = certify(spec, 1)
            l, u = interval(report["gain_outer"])
            assert l <= m.objective.at(z) <= u
            proof["witnesses"].append(list(map(str, z)))
            assert verify(spec, proof)["witness_extrema"] is not None
            replay += 1
    return dict(tests=i+1, seed=27101, lp_relaxation_checks=replay, strip_violations=0)


def tamper(archive):
    rejected = 0
    for kind in ("witness", "partition", "multiplier", "empty"):
        raw = archive["inconsistent" if kind == "empty" else "pair"]
        fake = deepcopy(raw["proof"])
        if kind == "witness":
            fake["witnesses"][0][0] = "999"
        elif kind == "partition":
            fake["tree"]["split"] = [0, 0]
        elif kind == "multiplier":
            fake["tree"]["lo"]["0"] = "-1"
        else:
            fake["tree"] = {"empty": {}}
        try:
            verify(raw["spec"], fake)
        except ValueError:
            rejected += 1
    assert rejected == 4
    return rejected


def compute():
    files = ("protocol.md", "strip-plan.md", "model.py", "local.py", "solve.py", "area.py",
             "physical.py", "scenes.py", "run.py", "replay.py")
    hashes = {k: hashlib.sha256((ROOT/k).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for k in files}
    info = dict(scope="AB01 synthetic only", sha256_lf=hashes, scipy=scipy.__version__, cases={})
    archive = {}
    for name, (spec, status, expected) in examples().items():
        report, proof = certify(spec, 501)
        assert report["status"] == status and report["gain_outer"] == expected, (name, report)
        assert report["sharp"] == (status != "empty_model")
        assert verify(spec, json.loads(json.dumps(proof))) == report
        model = Model(spec)
        for point in proof["witnesses"]:
            physical.verify_witness(model, list(map(Q, point)))
        info["cases"][name] = dict(report=report, strip=local.strip(spec), area=area.area(spec))
        archive[name] = dict(spec=spec, proof=proof, report=report)
    spec = scenes.step()
    info["tampering_rejected"] = tamper(archive)
    info["limited_nodes"] = certify(spec, 1)[0]
    lo, hi = interval(info["limited_nodes"]["gain_outer"])
    assert lo <= Q(3, 20) and hi >= Q(7, 20)
    info["continuous"] = local.integral(spec, ["3/20", "7/20"], ["1/5"])
    assert info["continuous"] == ["1/20", "9/20"]
    mean_lo, mean_hi = interval(area.area(spec))
    gain = [str(x-Q(1, 4)) for x in (mean_lo, mean_hi)]
    info["area_gain"] = gain
    info["area_integral"] = local.integral(spec, gain, ["1/5"])
    assert info["area_integral"] == ["39/1000", "9/20"]
    info["decision"] = local.minimax(["-1/5", "1/5"], "1/50", "1/10")
    info["direction"] = local.direction(scenes.step(1), ["-1/5", "1/5"])
    assert info["direction"] == dict(norm2="1", safe_fraction="4/5", best_fraction="2/5",
                                     bound="4/25")
    info["two_physical"] = endpoints(False)
    info["three_physical"] = endpoints(True)
    info["random"] = random_scenes()
    info["wave"] = physical.hidden_wave()
    info["area_random"] = area.check_area()
    info["warp"] = area.sawtooth()
    return info, archive


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("use assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result, certs = compute()
    for key, val in result["cases"].items():
        print(key, val["report"])
    for name, value in (("proofs.json", certs), ("evidence.json", result)):
        text = json.dumps(value, sort_keys=True, allow_nan=False,
                          indent=2 if name == "evidence.json" else None)+"\n"
        path = ROOT/name
        if args.save:
            path.write_text(text, encoding="utf-8", newline="\n")
        print(name, hashlib.sha256(text.encode()).hexdigest(),
              "identical", path.exists() and path.read_text(encoding="utf-8") == text)
