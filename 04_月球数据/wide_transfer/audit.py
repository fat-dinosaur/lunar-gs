"""Score only the frozen development predictions. This script cannot run the estimator."""
import argparse
import json
from pathlib import Path

from wide_coarse import HERE, PLAN_HASH, digest, np, single_cpu

LOCK = "25dcaeef2792230cae70979ccb86233bed4add9893d105beadc6ff0c96908ae5"
TRUTH = (
    "82ca4420df1173c117f0266c1d6a8ebda85dea81eee2c85bd335c2cd1cc4bb45",
    "57eb0a5dd76074a44f1c1bd299f65ec7a4c71d1cfdf9c0b3a9886a0c2584d088",
    "3e213a6198d06a359f6f01aef3557d3069162f9b0d6159a8c95e1a839266cdcb",
)


def score(shared):
    path = HERE/"predictions.json"
    if digest(path) != LOCK:
        raise RuntimeError("prediction lock mismatch")
    stored = json.loads(path.read_bytes())
    if (stored["estimator_sha256"] != digest(HERE/"wide_coarse.py")
            or stored["driver_sha256"] != digest(HERE/"predict.py")
            or stored["plan_sha256"] != PLAN_HASH):
        raise RuntimeError("frozen source or plan changed")
    records = stored["predictions"]
    if [r["number"] for r in records] != [1, 2, 3]:
        raise RuntimeError("wrong case list")
    rows = []
    for i, r in enumerate(records, 1):
        truth = shared/"local/lalt_sim/dev"/str(i)/"truth.npz"
        if truth.is_symlink() or digest(truth) != TRUTH[i-1]:
            raise RuntimeError("wrong development truth")
        with np.load(truth, allow_pickle=False) as f:
            h = f["height_m"]
            if (h.shape != (97, 97) or float(f["spacing_m"]) != 2. or not np.isfinite(h).all()
                    or (r["lon_E"], r["lat_N"]) != (float(f["lon_E"]), float(f["lat_N"]))):
                raise ValueError("inconsistent grid or center")
            bias = float(f["row_bias_px"])
        row = dict(number=i, status=r["status"], truth_center_m=float(h[48, 48]),
                   truth_line_px=bias, passed=False)
        rows.append(row)
        if not r["candidates"]:
            continue
        prediction, = r["candidates"]
        dz = prediction["height_m"]-row["truth_center_m"]
        dl = prediction["line_delta_px"]-bias
        row.update(center_error_m=dz, line_error_px=dl, passed=abs(dz) <= 20 and abs(dl) <= 1)
        # Optional scale diagnostic. Rotation and axis reversal do not change these quantities.
        y, x = np.mgrid[-96:98:2, -96:98:2]
        support = prediction["support"]
        radius = support["radius_m"]
        if radius <= 96:
            mask = np.hypot(x, y) <= radius
            z = h[mask]
            slope = np.linalg.lstsq(np.stack([x[mask], y[mask]], axis=1), z-z.mean(), rcond=None)[0]
            row.update(radius_m=radius, grid_relief_p90_p10_m=float(np.ptp(np.quantile(z, [.1, .9]))),
                       grid_plane_slope=float(np.linalg.norm(slope)),
                       sparse_plane_slope=float(np.linalg.norm(support["gradient_en"])),
                       sparse_relief_p90_p10_m=support["relief_p90_p10_m"])
    return dict(prediction_sha256=LOCK, truth_sha256=TRUTH, cases=rows,
                passed=sum(r["passed"] for r in rows), scheduled=len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", default="../../..")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with single_cpu():
        obj = score(Path(args.shared).resolve())
        data = (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    target = HERE/"audit.json"
    if args.write:
        target.write_bytes(data)
    if data != target.read_bytes():
        raise ValueError("truth score mismatch")
    print(data.decode())
