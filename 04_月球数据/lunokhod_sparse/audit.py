"""Audit only the single locked artificial development case. No fill-in for missing truth."""
import argparse
from pathlib import Path
import json

from lunokhod_sparse import HERE, LOCK, digest, np, single_cpu

PREDICTION = "9be631e7034c26f9b9f3805d79905908ded95c09dc3d898e18ae18a0fbd8bff6"
TRUTH = "700b7ff700e568a3a6a9e677e4d85ede949e6a6903c0264867b92650b8dcf4fa"


def assess(record, truth):
    pred = record["prediction"]
    out = dict(scheduled=1, scored=0, passed=0, status="missing_truth",
               prediction_status=pred["status"], height_error_m=None, row_error_px=None)
    keys = {"height_m", "row_bias_px", "spacing_m", "lon_E", "lat_N"}
    if truth is None or not keys.issubset(truth):
        return out
    try:
        h = np.asarray(truth["height_m"], float)
        scalars = [np.asarray(truth[k], float) for k in ("lon_E", "lat_N", "spacing_m", "row_bias_px")]
    except (ValueError, TypeError):
        return out
    if (h.shape != (129, 129) or any(a.ndim != 0 or not np.isfinite(a) for a in scalars)
            or not np.isfinite(h[64, 64])):
        return out
    lon, lat, spacing, row = map(float, scalars)
    if (lon, lat, spacing) != (record["lon_E"], record["lat_N"], 1.5):
        out["status"] = "truth_grid_mismatch"
        return out
    z = float(h[64, 64])
    out.update(valid_cells=int(np.isfinite(h).sum()), center_m=z, bias_px=row)
    if pred["status"] != "ok":
        out["status"] = "refused"
        return out
    e = pred["height_m"]-z
    b = pred["row_bias_px"]-row
    passed = abs(e) <= 20 and abs(b) <= 1
    out.update(status="pass" if passed else "fail", scored=1, passed=int(passed),
               height_error_m=e, row_error_px=b)
    return out


def audit(shared):
    path = HERE/"prediction.json"
    if digest(path) != PREDICTION:
        raise ValueError("prediction lock changed")
    record = json.loads(path.read_bytes())
    if (record["driver_sha256"] != digest(HERE/"predict.py") or record["plan_sha256"] != LOCK
            or record["estimator_sha256"] != digest(HERE/"lunokhod_sparse.py")):
        raise ValueError("frozen source changed")
    truth = shared/"local/worktrees/stereo_validation/local/lunokhod_sim/dev/1/truth.npz"
    if not truth.is_file():
        return assess(record, None)
    if truth.is_symlink() or digest(truth) != TRUTH:
        raise ValueError("require original artificial development truth")
    with np.load(truth, allow_pickle=False) as f:
        data = {k: f[k] for k in ("height_m", "row_bias_px", "spacing_m", "lon_E", "lat_N")
                if k in f.files}
    return dict(prediction_sha256=PREDICTION, truth_sha256=TRUTH, **assess(record, data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared", default="../../..")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    with single_cpu():
        result = audit(Path(args.shared).resolve())
    if result["status"] in ("missing_truth", "truth_grid_mismatch"):
        print(result)
        raise SystemExit("unscored truth, audit left unchanged")
    data = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    dest = HERE/"audit.json"
    if args.write:
        dest.write_bytes(data)
    if dest.read_bytes() != data:
        raise ValueError("audit mismatch")
    print(data.decode())
