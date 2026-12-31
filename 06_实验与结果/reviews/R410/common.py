"""R410 补充质疑。固定为六次都出值的交集，检查失答能否解释全部差距。"""
import sys
import json
from pathlib import Path
import numpy as np
from metrics import HOME, sha, load, drift, need


def run(root):
    need(sha(root/"predictions.json") == sha(HOME/"predictions.json"), "seal")
    doc = load(root/"predictions.json")
    output = {}
    for eye, y, x in (("left", 34, 1184), ("right", 34, 18)):
        data = {}
        for arm in ("base", "limit", "freeze"):
            data[arm] = []
            for b in range(2):
                rel = f"b{b}_{arm}/final_{eye}.npz"
                need(sha(root/rel) == doc["files"][rel], "readout")
                with np.load(root/rel, allow_pickle=False) as a:
                    data[arm].append({"z": a["z"][y:y+384, x:(1696 if eye == "left" else 1905)]})
        valid = np.logical_and.reduce([v["z"] > 0 for pair in data.values() for v in pair])
        output[eye] = {arm: drift(*pair, valid) for arm, pair in data.items()}
    print(json.dumps(output, allow_nan=False, indent=1))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
