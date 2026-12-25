"""Replay saved synthetic cases. Never modify the frozen JSON files."""
import json
import math

from development import BASE, SEEDS, evaluate, hashes


def compare(expected, observed):
    if isinstance(expected, dict):
        assert expected.keys() == observed.keys()
        for k, v in expected.items():
            compare(v, observed[k])
    elif isinstance(expected, list):
        for a, b in zip(expected, observed, strict=True):
            compare(a, b)
    elif isinstance(expected, float):
        assert math.isclose(expected, observed, rel_tol=0., abs_tol=1.e-8)
    else:
        assert expected == observed


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    for stage in SEEDS:
        frozen = json.loads((BASE/(stage+".json")).read_text(encoding="utf-8"))
        digest = frozen.pop("sha256_lf")
        # One post-verification fix to the implicit grid on tiny arrays.
        # Both experiments supply an explicit grid, so no results may change.
        assert digest["ties.py"] == "9cba7ca85c7a2c855280703cc4a53232b2526a77047f30ec40e6d68d4afdd9b5"
        digest["ties.py"] = "24b5c2c40006b78c16ece45f4bb8b71f4a1fea76ae5b2a958585e0f332c50fea"
        assert hashes() == digest
        for field in ("seconds", "numpy", "scipy"):
            frozen.pop(field)
        compare(frozen, evaluate(stage))
        print(stage, "OK")
