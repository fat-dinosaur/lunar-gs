"""R024. Validate the five committed artificial pairs before loading the artificial truth."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
ROOT = TREE.parents[2] if TREE.parent.name == "worktrees" and TREE.parent.parent.name == "local" else TREE
LOCAL = ROOT/"local/external/E008"
REV = "616d6b3b959896c5aea408d733e3472735322b69"
PACK = "06_实验与结果/replication/E008_phantoms/pack"
SIM = "04_月球数据/lunokhod_sim_seal"
BLIND = "05_算法代码/double_right_blind"
BASE = "05_算法代码/double_right"
IDS = tuple("12345")
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
UPDATES = METHODS[2:]
SIZE, MID, STEP = 129, 64, 1.5
SHAPE = (SIZE, SIZE)
TOTAL = SIZE**2


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def committed(path):
    check(path.startswith(tuple(x+"/" for x in (SIM, PACK, BASE, BLIND))) and ".." not in path, "Git scope")
    return subprocess.check_output(["git", "cat-file", "blob", REV+":"+path], cwd=ROOT)


def plain(path):
    for p in (path, *path.parents):
        check(not (p.is_symlink() or p.is_junction()), "linked input")
    return path


def inventory(path, expected):
    check({p.name for p in plain(path).iterdir()} == set(expected), "inventory "+path.name)


def sha(data):
    return sha256(data).hexdigest()


def asjson(x):
    return (json.dumps(x, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def table(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def aid(a):
    return sha(asjson([a.dtype.str, list(a.shape)])+a.tobytes(order="C"))


def load_arrays(path, expected_hash, keys):
    blob = plain(path).read_bytes()
    check(sha(blob) == expected_hash, "npz SHA "+path.name)
    with zipfile.ZipFile(io.BytesIO(blob)) as f:
        check(len(f.namelist()) == len(keys) and set(f.namelist()) == {k+".npy" for k in keys}, "npz list")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k] for k in keys}


def image_stats(a):
    x = a[:, 24:5024].astype(float)
    return dict(finite_fraction=float(np.isfinite(x).mean()),
                p05_p50_p95=np.nanquantile(x, [.05, .5, .95]).tolist(),
                median_abs_col_step=float(np.nanmedian(abs(np.diff(x, axis=1)))),
                median_abs_row_step=float(np.nanmedian(abs(np.diff(x, axis=0)))))


def domains(a, counts):
    finite = np.isfinite(a["stereo"])
    fixed = finite.copy()
    ready = finite.copy()
    for k in UPDATES:
        valid, usable = a[k+"_valid"], a[k+"_usable"]
        check(np.array_equal(valid, a["gs_valid"]) and not (usable & ~valid).any(), "validity")
        check(np.array_equal(np.isfinite(a[k]), finite), "finite stereo support")
        check(abs(a[k][finite]-a["stereo"][finite]).max() <= 2.501, "trust region")
        fixed &= valid
        ready &= usable
    inside = np.logical_and.reduce([a[k+"_inside"] for k in METHODS[1:]])
    common = ready & inside
    check(all(np.isfinite(a[k][fixed|common]).all() for k in METHODS), "height support")
    check(np.array_equal(fixed, a["fixed"]) and np.array_equal(common, a["common"]), "domains")
    actual = dict(common=int(common.sum()), fixed=int(fixed.sum()), stereo=int(finite.sum()))
    actual.update({k: int(a[k+"_usable"].sum()) for k in UPDATES})
    actual.update({k+"_inside": int(a[k+"_inside"].sum()) for k in METHODS[1:]})
    check(counts == actual, "mask counts")
    return dict(common=common, fixed=fixed, ready=ready, finite=finite)


def predicted():
    sim = json.loads(committed(SIM+"/manifest.json"))
    check(sim["order"] == list(range(1, 6)) and len(sim["cases"]) == 5 and
          sim["phase"] == "image-only" and sim["evaluation"] == "E008 synthetic", "artificial whitelist")
    check(sha(committed(SIM+"/sources.json")) == sim["sources_sha256"], "generator index")
    header_bytes = committed(PACK+"/prediction.json")
    h = json.loads(header_bytes)
    check(h["split"] == "test" and h["schema"] == "E008.double-right.synthetic.1" and
          tuple(h["methods"]) == METHODS and h["n"] == 5 and len(h["cases"]) == 5, "forecast header")
    for name, pin in h["sources_sha256_lf"].items():
        check(sha(committed(BLIND+"/"+name)) == pin, "forecast source "+name)
    deps = json.loads(committed(BLIND+"/dependencies.json"))
    for name, pin in deps["sha256_lf"].items():
        if name.startswith(BASE+"/"):
            check(sha(committed(name)) == pin, "solver source "+name)
    pack, images = LOCAL/"pack", LOCAL/"images"
    inventory(pack, (*IDS, "prediction.json"))
    inventory(images, IDS)
    check(plain(pack/"prediction.json").read_bytes() == header_bytes, "forecast commit")
    cases, seen = [], set(deps["dev_array_ids"])
    for key, seal, link in zip(IDS, sim["cases"], h["cases"], strict=True):
        check(str(seal["order"]) == link["key"] == key and seal["image_path"] == f"images/{key}/image.npz"
              and seal["sources_sha256"] == sim["sources_sha256"], "ordered identity")
        inventory(pack/key, ["maps.npz", "receipt.json"])
        inventory(images/key, ["image.npz"])
        raw = committed(f"{PACK}/{key}/receipt.json")
        check(raw == plain(pack/key/"receipt.json").read_bytes() and sha(raw) == link["receipt_sha256"],
              "receipt identity")
        rec = json.loads(raw)
        binding, out = rec["binding"], rec["result"]
        check(sha(asjson(binding)) == rec["signature"] == link["signature"], "binding")
        image = load_arrays(images/key/"image.npz", seal["image_sha256"], ("if_image", "line0", "pid", "lon_E", "lat_N"))
        arr = image["if_image"]
        check(arr.shape == (2, 400, 5064) and arr.dtype.kind == "f" and not np.isinf(arr).any(), "strip")
        check(image["pid"].tolist() == ["M1113965174RC", "M1113986482RC"] and
              image["line0"].shape == (2,) and image["line0"].dtype.kind in "iu"
              and all(0 <= a <= 51824 for a in image["line0"]), "camera layout")
        ids = [aid(x) for x in arr]
        check(len(set(ids)) == 2 and not seen.intersection(ids), "repeated or development input")
        seen.update(ids)
        meta = dict(key=key, split="test", image_sha256=seal["image_sha256"], step_m=STEP, strip_ids=ids,
                    pids=image["pid"].tolist(), line0=image["line0"].tolist(), lon_E=image["lon_E"].item(),
                    lat_N=image["lat_N"].item(), strip_stats=[image_stats(x) for x in arr])
        check(binding == meta, "input versus receipt")
        check(out["status"] == "ok" and out["chosen"] == out["modes"]["balanced"]["refined"][0],
              "unexpected status in these five locked maps")
        a = load_arrays(pack/key/"maps.npz", rec["maps_sha256"], rec["arrays"])
        check(len(a) == 32 and all(aid(val) == rec["arrays"][k] for k, val in a.items()), "map array SHA")
        for k, val in a.items():
            shape = {"images": (2, 129, 129), "slopes": (2, 129, 129, 2), "plane_offset_es": (3,)}.get(k, SHAPE)
            boolean = k in ("fixed", "common") or k.endswith(("_valid", "_usable", "_inside"))
            check(val.shape == shape and val.dtype.kind == ("b" if boolean else "f"), "schema "+k)
        cases.append((key, seal, rec, a, domains(a, out["counts"])))
    return cases, sha(header_bytes)


def joined():
    cases, pin = predicted()
    truth = LOCAL/"truth"
    inventory(truth, IDS)
    joined_data, seen = [], set()
    for key, seal, rec, maps, masks in cases:
        inventory(truth/key, ["truth.npz"])
        fields = ("height_m", "row_bias_px", "spacing_m", "lon_E", "lat_N")
        z = load_arrays(truth/key/"truth.npz", seal["truth_sha256"], fields)
        h = z["height_m"]
        check(h.shape == SHAPE and h.dtype.kind == "f" and np.isfinite(h).all() and aid(h) not in seen,
              "artificial truth grid")
        seen.add(aid(h))
        check(all(z[k].ndim == 0 and np.isfinite(z[k]) for k in fields[1:]), "scalar")
        check(z["spacing_m"] == STEP and all(z[k] == rec["binding"][k] for k in ("lon_E", "lat_N")),
              "truth association")
        joined_data.append((key, rec, maps, masks, h, float(z["row_bias_px"])))
    return joined_data, pin
