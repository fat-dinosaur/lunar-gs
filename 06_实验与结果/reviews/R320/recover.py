"""One-time receipt recovery only. No model calls, no reference reads."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import BASE, AUX, HERE, ROOT, files, hashes, lock, put, read, sha


def main():
    lock()
    intake = json.loads((HERE/"intake.json").read_text(encoding="utf8"))["cases"]
    paths = files("donors")
    assert [p.stem for p in paths] == sorted(intake) and len(paths) == 8
    assert not (ROOT/"pred").exists() and not (ROOT/"donors.json").exists()
    records = {}
    for p in paths:
        obs = ROOT / "input" / p.name
        assert sha(obs) == intake[p.stem]["input"]
        maps = read(p)
        assert set(maps) == set(BASE) | set(AUX)
        assert all(maps[k].shape == (56, 104) and np.isin(maps[k], np.arange(4, 29)/2).all() for k in BASE)
        assert np.array_equal(maps["none"], maps["seed"])
        assert np.array_equal(np.minimum(maps["none"], maps["free"]), maps["witness"])
        assert np.array_equal(maps["eye"] == 0, maps["none"] == maps["witness"])
        assert np.isfinite(maps["xyz"]).all() and np.isfinite(maps["cov"]).all()
        records[p.stem] = dict(input=sha(obs), archive=sha(p), fields=hashes(maps))
    put(ROOT/"donors.json", records)
    put(ROOT/"donors_timing.json", {i: {} for i in records})
    put(HERE/"recovered.json", records)
    print("recovered archive hashes only", len(records), sha(HERE/"recovered.json"))


if __name__ == "__main__":
    main()
