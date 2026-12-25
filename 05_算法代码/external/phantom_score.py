"""Score three complete predictions only after a separately stored commitment."""
import argparse
import numpy as np

from footprints import footprint
from storage import BASE, ROOT, csv_bytes, digest, encoded, load, read_case, save, sha

METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
DEV = ROOT/"local/lalt_sim/dev"


def validate_predictions(folder, split, commitment):
    if digest(folder/"prediction.json") != commitment:
        raise ValueError("prediction list identity")
    index = load(folder/"prediction.json")
    if len(index) != 3:
        raise ValueError("denominator")
    validated = []
    for i, record in enumerate(index, start=1):
        addr = record["binding"]
        if addr["split"] != split or addr["key"] != str(i) or sha(encoded(addr)) != record["signature"]:
            raise ValueError("wrong case binding")
        receipt, maps = read_case(folder, str(i), record["signature"])
        if sha(encoded(receipt)) != record["sha256"]:
            raise ValueError("receipt changed")
        validated.append((addr, receipt["result"], maps))
    return validated


def values(pred, truth, mask, lon, lat):
    q = footprint(pred, mask, lon, lat)
    ref = footprint(truth, np.ones_like(mask), lon, lat)
    e = pred[mask]-truth[mask]
    if not np.isfinite(e).all():
        raise ValueError("finite comparison")
    def diff(field):
        return q[field]-ref[field] if q[field] is not None else None
    return dict(n=len(e), coverage=len(e)/truth.size, mae_m=np.mean(abs(e)) if len(e) else None,
                rmse_m=np.sqrt(np.mean(e**2)) if len(e) else None, bias_m=np.mean(e) if len(e) else None,
                q95_abs_m=np.quantile(abs(e), .95) if len(e) else None,
                max_abs_m=max(abs(e), default=None), center_error_m=diff("center_m"),
                disc40_error_m=diff("d40_m"), gaussian40_error_m=diff("g40_m"),
                nominal=q["nominal40"], guard=q["guard40"],
                shifted_mae_m=np.mean(abs(np.subtract(q["shifted40_m"], ref["shifted40_m"])))
                if q["guard40"] else None)


def evaluate(split, commitment, name="paired"):
    folder = BASE/split/name
    cases = validate_predictions(folder, split, commitment)
    target = DEV if split == "dev" else BASE/"released_truth"
    trial, metrics = [], []
    for addr, meta, maps in cases:
        key = addr["key"]
        lon, lat = addr["lon"], addr["lat"]
        with np.load(target/key/"truth.npz", allow_pickle=False) as t:
            z, beta = t["height_m"], float(t["row_bias_px"])
            if (float(t["spacing_m"]) != 2. or z.shape != (97, 97) or not np.isfinite(z).all()
                    or float(t["lon_E"]) != lon or float(t["lat_N"]) != lat or not np.isfinite(beta)):
                raise ValueError("wrong truth")
        chosen = meta["chosen"]
        alt = meta["sparse"]
        def errors(p):
            if p is None or p.get("height_m") is None:
                return None, None
            return float(p["height_m"]-z[48, 48]), float(p["bias_px"]-beta)
        dh, db = errors(chosen)
        ah, ab = errors(alt)
        bad = bool(chosen and (abs(dh) > 40. or abs(db) > 4.))
        ok = bool(chosen and meta["status"] == "ok" and abs(dh) <= 20. and abs(db) <= 1.)
        if maps:
            for mask_id in ("common", "fixed"):
                m = maps[mask_id]
                for method in METHODS:
                    r = values(maps[method], z, m, lon, lat)
                    if mask_id == "common":
                        ok &= r["coverage"] >= .80 and r["nominal"]
                    metrics.append(dict(case=key, mask=mask_id, method=method, **r))
        trial.append(dict(case=key, status=meta["status"], bootstrap_error_m=dh, bias_error_px=db,
                          sparse_status=alt["status"], sparse_error_m=ah, sparse_error_px=ab,
                          comparison=alt["comparison"], dangerous=bad, qualified=bool(ok)))
    count = sum(t["qualified"] for t in trial)
    dangerous = sum(t["dangerous"] for t in trial)
    summary = dict(split=split, prediction_sha256=commitment, n=len(trial), locations_ok=count,
                   dangerous=dangerous, proceed=count >= 2 and not dangerous)
    save(folder/"locations.csv", csv_bytes(trial))
    if metrics:
        save(folder/"methods.csv", csv_bytes(metrics))
    save(folder/"summary.json", encoded(summary))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("commitment")
    p.add_argument("--name", choices=["paired", "replay", "guarded", "guarded_replay"], default="paired")
    args = p.parse_args()
    evaluate(args.split, args.commitment, args.name)
