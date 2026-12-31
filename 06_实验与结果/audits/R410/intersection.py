"""Post-hoc R410 check on the intersection of all six end renders.

Read the local sealed predictions only. Does not score, train, or call a GPU.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(root):
    public = Path(__file__).resolve().parents[2] / "reviews/R410"
    predictions = (public / "predictions.json").read_bytes()
    report = json.loads((public / "results.json").read_bytes())
    require(root.name == "R410" and not root.is_symlink(), "R410 only")
    require(predictions == (root / "predictions.json").read_bytes(), "manifest")
    require(hashlib.sha256(predictions).hexdigest() == report["seal"], "results")
    files = json.loads(predictions)["files"]
    for eye, (name, first, last) in enumerate((("left", 1184, 1696), ("right", 18, 1905))):
        differences, counts = {}, {}
        common = np.ones((384, last - first), bool)
        for role in ("base", "freeze", "limit"):
            z = []
            for b in (0, 1):
                key = f"b{b}_{role}/final_{name}.npz"
                path = root / key
                require(not path.is_symlink() and not path.parent.is_symlink(), "unexpected link")
                with path.open("rb") as f:
                    require(hashlib.file_digest(f, "sha256").hexdigest() == files[key], key)
                with np.load(path, allow_pickle=False) as src:
                    z.append(src["z"][34:418, first:last].astype(np.float64))
            mask = (z[0] > 0) & (z[1] > 0)
            common &= mask
            counts[role] = int(mask.sum())
            differences[role] = 1000 * np.abs(z[0] - z[1])
            ref = report["pairs"][role]["eyes"][eye]
            require(counts[role] == ref["common"], "domain")
            require(abs(differences[role][mask].mean() - ref["abs_mm"]["mean"]) < 1e-7, "mean")
        require(common.any(), "empty intersection")
        for role, diff in differences.items():
            print(name, role, counts[role], int(common.sum()), f"{diff[common].mean():.9f}")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
