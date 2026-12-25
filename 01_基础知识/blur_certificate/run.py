"""Regenerate all AB02 synthetic scenes, comparisons and certificates."""
import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path

import checks
from certificate import exclude, verify, headroom
from moment import example
from replay import scores
from scene import nominal, read, witness


ROOT = Path(__file__).resolve().parent


def compute():
    files = ("protocol.md", "prior.md", "smooth-plan.md", "histogram-plan.md", "optical.py", "smooth.py", "gate.py",
             "certificate.py", "moment.py", "scene.py", "checks.py", "run.py", "replay.py")
    hashes = {k: hashlib.sha256((ROOT/k).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for k in files}
    spec = nominal()
    data, _ = read(witness(), spec)
    exclusions = exclude(spec, data)
    info, smooth = checks.smooth_checks(spec, data)
    witnesses = [witness(Q(k, 100)) for k in (-1, 0, 1)]
    if not all(info["same_codes"]):
        raise ValueError("a separate smooth scene report is needed")
    packet = dict(spec=spec, data=data, exclusions=exclusions, witnesses=witnesses+smooth)
    checked = verify(**json.loads(json.dumps(packet)))
    decisions = scores(checked)
    assert decisions["long"]["status"] == "reversible"
    print("main", checked, decisions, flush=True)
    alternatives = {}
    for n, mode in [(0, "w1"), (2, "w1"), (4, "w1"), (16, "w1"), (8, "tv")]:
        alternatives[f"{mode}_{n}"] = nominal(n, mode)
    for name, error in (("delta", "1/2"), ("psf_w1", ["1/5", "1/5"]),
                        ("drift", ["1/5", "1/5"])):
        alternatives[f"wide_{name}"] = dict(nominal(), **{name: error})
    comparisons = {}
    for name, case in alternatives.items():
        cuts = exclude(case, data)
        report = verify(case, data, cuts, witnesses)
        comparisons[name] = dict(bands=report["bands"], excluded=report["excluded"],
                                 short=scores(report)["short"]["status"])
        print(name, comparisons[name], flush=True)
    result = dict(scope="AB02 synthetic only", sha256_lf=hashes, verified=checked,
                  decisions=decisions, alternatives=comparisons, smooth=info,
                  short_margin=headroom(**packet, initial=0, updated="1/2"),
                  halfwidth=example(), sharpness=checks.sharpness(), periodic=checks.periodic(),
                  histogram=checks.histogram(),
                  tamper_rejected=checks.negatives(packet), random=checks.synthetic())
    return result, packet


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("use assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    evidence, main = compute()
    print(evidence["random"], flush=True)
    for name, value in (("evidence.json", evidence), ("proof.json", main)):
        f = ROOT/name
        s = json.dumps(value, sort_keys=True, indent=2 if name == "evidence.json" else None,
                       allow_nan=False)+"\n"
        if args.save:
            f.write_text(s, encoding="utf-8", newline="\n")
        print(name, hashlib.sha256(s.encode()).hexdigest(),
              "identical", f.exists() and s == f.read_text(encoding="utf-8"))
