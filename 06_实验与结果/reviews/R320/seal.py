"""Commit-facing attestation. This module does not open the reference folder."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import HERE, ROOT, BASE, LABELS, AUX, files, hashes, lock, put, read, sha


def seal():
    identity = lock()
    receipt = json.loads((HERE/"intake.json").read_text(encoding="utf8"))
    assert receipt["source"].startswith("0d2d5730")
    cases = receipt["cases"]
    assert list(sorted(cases)) == [p.stem for p in files("input")]
    assert len({p.stem for p in files("pred")}) == len(cases) == len(files("donors"))
    result = dict(identity=identity, program=sha(HERE/"predict.py"), intake=sha(HERE/"intake.json"))
    timing = {}
    for k, arms in [("donors", BASE), ("pred", LABELS)]:
        rows = json.loads((ROOT/(k + ".json")).read_text())
        assert rows.keys() == cases.keys()
        for i, v in rows.items():
            path = ROOT / k / (i + ".npz")
            assert v["input"] == cases[i]["input"] == sha(ROOT/"input"/path.name)
            assert v["archive"] == sha(path)
            assert set(v["fields"]) == set(arms) | set(AUX)
            assert v["fields"] == hashes(read(path))
            if k == "pred":
                assert all(v["fields"][a] == result["donors"][i]["fields"][a] for a in (*BASE, *AUX))
        result[k] = rows
        elapsed = json.loads((ROOT/(k+"_timing.json")).read_text())
        assert set(elapsed) == set(cases)
        for name in next(iter(elapsed.values())):
            timing[name] = round(sum(scene[name] for scene in elapsed.values())/len(cases), 6)
    put(HERE/"predictions.json", result)
    put(HERE/"timing.json", timing)
    print("predictions sealed", len(cases), sha(HERE/"predictions.json"))


if __name__ == "__main__":
    seal()
