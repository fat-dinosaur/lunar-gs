"""Read only previously sealed public synthetic outputs. No optimizer imports."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import base64
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
N = 48
Y, X = np.indices((N, N))
CORE = (Y >= 12) & (Y < 36) & (X >= 12) & (X < 36)
MODE = 1.-2*(Y % 2)


def verify():
    seal = json.loads((HERE/"seal.json").read_bytes())
    for fn, sha in (seal["files"] | {"PLAN.md": seal["plan_sha256"],
                                   "experiment.py": seal["experiment_sha256"]}).items():
        if sha256((HERE/fn).read_bytes()).hexdigest() != sha:
            raise ValueError(fn)
    if seal["records"] != [144, 496, 125] or seal["cpu_threads"] != [1, 1]:
        raise ValueError("unexpected design")


def read_json(name):
    return json.loads((HERE/name).read_bytes())


def read_csv(name):
    return list(csv.DictReader(io.StringIO((HERE/name).read_text(encoding="ascii"))))


def unpack(k, value):
    blob = zlib.decompress(base64.b64decode(value, validate=True))
    array = np.frombuffer(blob, dtype="<f8") if k == "delta_m" else np.unpackbits(
        np.frombuffer(blob, dtype="u1")).astype(bool)
    return array.reshape(N, N)


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def metrics(cases, raw):
    out, profiles = [], []
    for cid, c in cases.items():
        # The same two input frames are consistent with any of these horizontal row translations.
        initial = c["init"]*.25*np.sin(2*np.pi*(Y+.5)/8)
        horizontal = c["texture"] == "horizontal"
        truth = .5 if horizontal else 0.
        ambiguity = .25*np.sin(2*np.pi*(Y+.5)/8)
        regularizer = unpack("delta_m", raw[cid]["regularizer"]["delta_m"])
        for method, record in raw[cid].items():
            data = {k: unpack(k, val) for k, val in record.items()}
            d, valid = data["delta_m"], data["valid"]
            h = initial+d
            if not np.isfinite(d).all() or np.any(d[~valid] != 0):
                raise ValueError("bad optimization field")
            if not np.array_equal(valid, unpack("valid", raw[cid]["forward"]["valid"])):
                raise ValueError("support differs")
            primary = d[CORE]
            n_valid = int(valid.sum())
            out.append(dict(case=cid, **c, method=method, n_valid=n_valid,
                            n_usable=int(data["usable"].sum()), core_valid=int(valid[CORE].sum()),
                            core_usable=int(data["usable"][CORE].sum()),
                            core_matched=int(data["matched"][CORE].sum()) if "matched" in data else "",
                            core_rms_m=rms(primary), core_sd_m=float(primary.std()),
                            core_mean_m=float(primary.mean()), core_max_abs_m=float(abs(primary).max()),
                            core_mode_m=float(np.mean(MODE[CORE]*primary)),
                            valid_rms_m=rms(d[valid]) if n_valid else "",
                            valid_sd_m=float(d[valid].std()) if n_valid else "",
                            valid_mean_m=float(d[valid].mean()) if n_valid else "",
                            valid_max_abs_m=float(abs(d[valid]).max()) if n_valid else "",
                            core_disp_rms_px=.4*rms(primary),  # relative: (0.4 - (-0.4)) / 2
                            core_minus_regularizer_rms_m=rms((d-regularizer)[CORE]),
                            init_rmse_m=rms(initial[CORE]-truth), final_rmse_m=rms(h[CORE]-truth),
                            world_plus_rmse_m="" if horizontal else rms((h-ambiguity)[CORE]),
                            world_minus_rmse_m="" if horizontal else rms((h+ambiguity)[CORE])))
            for y in range(12, 36):
                row = d[y, 12:36]
                profiles.append(dict(case=cid, method=method, y=y, mean_delta_m=float(row.mean()),
                                     col_sd_m=float(row.std())))
    return out, profiles


def decision(rows):
    verdict = {}
    for r in rows:
        if (not r["primary"] or r["texture"] != "A" or r["init"] or r["method"] != "forward"):
            continue
        group = {item["method"]: item for item in rows if r["case"] == item["case"]}
        complete = (all(item["core_valid"] == 576 for item in group.values())
                    and group["inverse_pair"]["core_matched"] == 576)
        limit = max(.001, 10*group["regularizer"]["core_sd_m"], 10*group["inverse_pair"]["core_sd_m"])
        verdict[r["case"]] = dict(psf=r["psf"], mask=r["mask"], core_complete=complete,
                                   threshold_m=limit, measured_sd_m=r["core_sd_m"], mode_m=r["core_mode_m"],
                                   artifact=bool(complete and r["core_sd_m"] > limit))
    return verdict


def probe_stats():
    fd, scan = read_csv("differences.csv"), read_csv("scan.csv")
    out = []
    keys = ("texture", "renderer", "psf")
    for group in sorted({tuple(r[k] for k in keys) for r in fd}):
        def match(row):
            return tuple(row[k] for k in keys) == group
        subset = [r for r in fd if match(r) and r["mode"] == "V" and r["sign"] == "1"]
        slopes = [float(x["rms_dI_per_m"]) for x in subset]
        s = subset[-1]
        grid = [x for x in scan if match(x)]
        loss = min(float(x["loss"]) for x in grid)
        # Treat differences below 1e-14 in half-MSE as numerical ties.
        ties = [float(x["amplitude_m"]) for x in grid if abs(float(x["loss"])-loss) <= 1.e-14]
        best = min(ties, key=lambda x: (abs(x), x))
        out.append(dict(**dict(zip(keys, group)), rms_dI_per_m=slopes[-1],
                        relative_span=(max(slopes)-min(slopes))/max(1.e-30, max(slopes)),
                        d_loss_per_m=float(s["d_loss_per_m"]), d_self_loss_per_m=float(s["d_self_loss_per_m"]),
                        fd_nonzero=min(slopes) > 1.e-6 and (max(slopes)-min(slopes)) < .01*min(slopes),
                        zero_loss=float(s["loss0"]), minimum_loss=loss,
                        minimum_a_m=best, boundary=abs(best) == 1.5, n_numerical_ties=len(ties)))
    return out


def csv_bytes(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("ascii")


def outputs():
    verify()
    rows, profiles = metrics(read_json("conditions.json"), read_json("fields.json"))
    return {"metrics.csv": csv_bytes(rows), "profiles.csv": csv_bytes(profiles),
            "probes.csv": csv_bytes(probe_stats()),
            "verdict.json": (json.dumps(decision(rows), sort_keys=True, indent=2, allow_nan=False)+"\n").encode()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    for name, blob in outputs().items():
        if args.create:
            with (HERE/name).open("xb") as f:
                f.write(blob)
        elif (HERE/name).read_bytes() != blob:
            raise ValueError("stored score differs: "+name)
    print("Metrics from frozen fields "+("created" if args.create else "verified"))
