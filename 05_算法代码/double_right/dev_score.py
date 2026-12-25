"""Post-lock development scoring, never imported by the image-only solver."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from double_right import METHODS, N, SPACING
from double_right.dev_case import CASE, OUTPUT, digest, encode, verified


DEST = HERE/"development_score.json"


def compare_center(solution, center, bias):
    if solution is None:
        return None
    return dict(height_error_m=solution["height_m"]-center,
                row_error_px=solution["bias_px"]-bias)


def surface_errors(maps, ref):
    if not maps:
        return dict(n=0, methods={})
    valid = maps["common"] & np.isfinite(ref)
    if not valid.any():
        return dict(n=0, methods={})
    out = {}
    for method in METHODS:
        err = maps[method][valid]-ref[valid]
        if not np.isfinite(err).all():
            raise ValueError("nonfinite predicted height on common domain")
        out[method] = dict(signed_mean_m=float(np.mean(err)),
                           mae_m=float(np.mean(np.abs(err))),
                           rmse_m=float(np.sqrt(np.mean(err**2))),
                           p95_abs_m=float(np.percentile(np.abs(err), 95)))
    return dict(n=int(valid.sum()), methods=out)


def score():
    subprocess.run(["git", "ls-files", "--error-unmatch", OUTPUT.name],
                   cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", OUTPUT.name],
                   cwd=HERE, check=True)
    prediction, maps = verified()
    path = CASE/"truth.npz"
    if path.is_symlink():
        raise ValueError("unexpected symlink")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {"lon_E", "lat_N", "height_m", "spacing_m", "row_bias_px"}:
            raise ValueError("different development truth schema")
        if (float(z["lon_E"]) != prediction["lon_E"] or float(z["lat_N"]) != prediction["lat_N"]
                or float(z["spacing_m"]) != SPACING or z["height_m"].shape != (N, N)):
            raise ValueError("inconsistent coordinates or spacing")
        ref = z["height_m"].astype(float)
        line = float(z["row_bias_px"])
    middle = float(ref[N//2, N//2])
    if not np.isfinite((middle, line)).all():
        raise ValueError("no center height or row reference")
    result = prediction["result"]
    q = result["chosen"] if result["status"] == "ok" else None
    w = result["sparse"] if result["sparse"]["status"] == "ok" else None
    return dict(scope="E008 artificial development case 1 only",
                prediction_sha256_lf=digest(encode(prediction)),
                truth_sha256=digest(path.read_bytes()), reference_center_m=middle,
                reference_row_px=line, chosen=compare_center(q, middle, line),
                sparse=compare_center(w, middle, line), common=surface_errors(maps, ref))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    payload = encode(score())
    if args.verify:
        if DEST.read_bytes().replace(b"\r\n", b"\n") != payload:
            raise RuntimeError("changed scores")
        print("scores confirmed")
    else:
        with DEST.open("xb") as f:
            f.write(payload)
        print(payload.decode())


if __name__ == "__main__":
    main()
