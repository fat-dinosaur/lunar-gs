"""Offline, public evidence only. No claim of reconstructing the withheld arrays."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIG = HERE.parents[1] / "records" / "E049"
DIGEST = "b29f9c41c6803eabd9a8b0e227a71067846127f2635a22359bbc68bac7580fef"


def verified(path, signature):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == signature
    return data.decode("utf8")


def main():
    audit = json.loads(verified(HERE / "summary.json", DIGEST))
    hashes = json.loads((ORIG / "manifest.json").read_text("utf8"))["outputs"]

    def rows(file):
        return list(csv.DictReader(verified(ORIG / file, hashes[file]).splitlines()))

    trials = rows("trials.csv")
    cov = rows("coverage.csv")
    assert len(trials) == 1560 and len(cov) == len(audit["cases"]) == 12
    assert sum(bool(t["mae"]) for t in trials) == audit["nonempty_mae_checks"]
    for c in cov:
        name = c["pair"] + "_" + c["init"]
        item = audit["cases"][name]
        assert all(int(c[k]) == v for k, v in item["coverage"].items())
        g = item["geometry"]
        assert not any(g["center_crossings"].values())
        assert g["too_far"] + g["too_near"] == g["stuck"] == sum(g["strata"].values())
        assert g["radius_px"]["0"] == g["gross"]
        assert g["radius_px"]["0.8"] == g["stuck"] == g["radius_08002"]
        curve = [g["radius_px"][k] for k in sorted(g["radius_px"], key=float)]
        assert curve == sorted(curve, reverse=True)
        assert g["local_q"]["r12_50mm"] <= g["local_q"]["r4_20mm"] <= g["stuck"]
        for mode, field in [("raw", "gross"), ("oracle", "stuck")]:
            row, = [r for r in trials if r["pair"] == c["pair"] and r["init"] == c["init"]
                    and r["layer"] == "all" and r["view"] == "center" and r["mode"] == mode]
            assert int(row["gross"]) == g[field]
    for src, totals in audit["totals"].items():
        cases = [v["geometry"] for n, v in audit["cases"].items() if n.endswith("_"+src)]
        assert len(cases) == 6
        for k, v in totals.items():
            if isinstance(v, dict):
                assert all(sum(g[k][key] for g in cases) == val for key, val in v.items())
            else:
                assert sum(g[k] for g in cases) == v
        for mode, values in audit["comparison"][src].items():
            view, arm = mode.split("_")
            selected = [t for t in trials if t["view"] == view and t["init"] == src and t["mode"] == arm]
            for layer, metric in (("all", "mae_mm"), ("fine", "fine_mm")):
                subset = [t for t in selected if t["layer"] == layer]
                assert len(subset) == 6
                assert abs(sum(float(t["mae"]) for t in subset)*1000/6 - values[metric]) < 1e-9
                if layer == "all":
                    assert sum(int(t["gross"]) for t in subset) == values["gross"]
        print(src, totals["stuck"], "/", totals["gross"], "read_G crossings", totals["read_crossings"]["G"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
