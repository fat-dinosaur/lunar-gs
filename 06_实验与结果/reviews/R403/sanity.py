"""只核 R403 公开预测清单与轻量报告，不读训练照片、不执行 DGR。"""
from pathlib import Path
import hashlib
import json
import random

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def digest(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


def check():
    if not __debug__:
        raise RuntimeError("disable optimization")
    ready, doc, audit, scores = [load(f+".json") for f in ("ready", "predictions", "audit", "metrics")]
    assert doc["ready"] == digest("ready.json") and ready["source"] == digest("../R401/manifest.json")
    assert ready["lock"] == digest("../R401/lock.json")
    assert scores["seal"] == audit["seal"] == digest("predictions.json")
    assert ready["files"].items() <= doc["files"].items() and len(doc["files"]) == audit["files"]
    assert len(ready["initial"]) == len(scores["initial"]) == 11
    assert ready["seed"] == 78 and ready["steps"] == 60
    jobs = ["group", "classic", "row", "pin", "free", "photo", "freeze", "gray", "mean", "double", "mix"]
    for b in (0, 1):
        order = list(jobs)
        random.Random(82000+b).shuffle(order)
        assert order == ready["orders"][b]
        for name in order:
            key = f"b{b}/{name}"
            if doc["runs"][key] is None:
                assert scores["end"][key] is None and not scores["gate"]["passed"]
                continue
            assert doc["runs"][key] == doc["files"][key+"/complete.json"]
            assert key in audit["replay"] and key in audit["trajectories"]
            rec = scores["end"][key]
            if name in ("freeze", "mean", "double", "mix"):
                assert rec["domains"]["O"]["roots_changed"] == 0
            if name == "gray":
                assert rec["domains"]["O"]["roots_changed"] == rec["domains"]["H"]["roots_changed"] == 0
            for i, eye in enumerate(rec["eyes"]):
                assert eye["fixed"]["n"] == (196608, 724608)[i]
                for t in ("n", "holes", "half"):
                    assert eye["fixed"][t] == eye["O"][t]+eye["H"][t]
            for label, region in rec["domains"].items():
                assert 0 <= region["half"] <= region["answered"] <= region["n"]
                if "center_peaks" in region:
                    for p in ("center_peaks", "blend_peaks"):
                        a = region[p]
                        assert a["one"]+a["multiple"]+a["no_peak"] == region["n"]
                        assert a["n_fixed"] == a["first_close"]+a["other_only"]+a["none_close"]
    print(len(doc["runs"]), "attempts", len(audit["replay"]), "pairs", scores["gate"])


if __name__ == "__main__":
    check()
