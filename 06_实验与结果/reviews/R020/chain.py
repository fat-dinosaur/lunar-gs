"""R020 离线证据链。只读取硬编码的 Git 对象和三例已交接文件。"""
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = "630743fd022acda38b5e4d719d5b492b3a20b7a7"
GEN = "8b04521cc92f22b83d95535451a450699251de7d"
CODE = "cfbae928ea08c47f77ede0a733c8a82020a20d59"
SEAL = "9b85b593eb70d7fb886253a92fcad297bcae1dc0"
OPEN = "7103f3cdc9c97673f1087e02076032ce750bb79a"
SIM = "04_月球数据/lalt_sim/"
ARCH = "06_实验与结果/replication/E007_phantoms/test/"
VERSIONS = dict(paired="replay", guarded="guarded_replay")
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
IDS = ("1", "2", "3")
Y, X = np.indices((97, 97))
E, S = (X-48)*2., (Y-48)*2.


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False)+"\n").encode()


def unpack(blob):
    def unique(items):
        require(len(dict(items)) == len(items), "JSON key collision")
        return dict(items)
    return json.loads(blob, object_pairs_hook=unique)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE)


def artifact(commit, path):
    return git("show", commit+":"+path)


def publish(outputs, write):
    for name, data in outputs.items():
        if name.endswith(".csv"):
            stream = io.StringIO()
            keys = list(data[0])
            writer = csv.DictWriter(stream, keys, lineterminator="\n")
            writer.writeheader()
            for row in data:
                require(row.keys() == data[0].keys(), name)
                writer.writerow(row)
            raw = stream.getvalue().encode()
        else:
            raw = encoded(data)
        path = HERE/name
        if write and not path.exists():
            with path.open("xb") as fp:
                fp.write(raw)
        require(path.read_bytes().replace(b"\r\n", b"\n") == raw, "diff "+name)
        print(name, sha(raw))


def array_id(a):
    return sha(encoded([a.dtype.str, list(a.shape)])+a.tobytes(order="C"))


def archive(blob, names):
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        require(sorted(f.files) == sorted(names), "missing/duplicate/extra NPZ keys")
        return {k: f[k] for k in names}


def order(rows, ids):
    require([str(v["i"]) for v in rows] == list(ids), "blind order")


def trail():
    commits = (PROTOCOL, GEN, CODE, SEAL, OPEN)
    dates = [git("show", "-s", "--format=%cI", c).decode().strip() for c in commits]
    require(dates == sorted(set(dates)) and all(x.endswith("+08:00") for x in dates),
            "committer dates")
    def ancestor(a, b):
        return git("merge-base", a, b).decode().strip() == a
    require(ancestor(PROTOCOL, CODE) and ancestor(GEN, OPEN) and ancestor(PROTOCOL, GEN)
            and git("rev-parse", SEAL+"^").decode().strip() == CODE, "commit chain")
    cfg = unpack(artifact(PROTOCOL, SIM+"protocol.json"))
    meta = unpack(artifact(OPEN, SIM+"released/manifest.json"))
    lock = artifact(SEAL, ARCH+"receipt.json")
    held = artifact(OPEN, SIM+"released/held.json")
    for k, c in zip(("protocol", "generator", "solver", "receipt"), commits):
        require(meta[k+"_commit"] == c, k)
    require(sha(lock) == meta["receipt_sha256"] and sha(held) == cfg["held_sha256"]
            == meta["held_sha256"] and len(held) == meta["held_bytes"], "commitment")
    seal, cases = unpack(lock), unpack(held)["test"]
    require(seal["code"] == CODE and seal["split"] == "test" and seal["study"] == "E007_phantoms"
            and seal["predictions"].keys() == VERSIONS.keys(), "seal")
    order(cases, IDS)
    order(meta["files"], IDS)
    require(seal["images"] == [x["image_sha256"] for x in meta["files"]]
            and len(set(seal["images"])) == cfg["held_count"] == 3, "image order")
    report = dict(committer_times=dict(zip(commits, dates)), seal_ancestor_of_open=ancestor(SEAL, OPEN),
                  seal_sha=sha(lock), held_sha=sha(held), predictions=seal["predictions"])
    return cfg, cases, meta["files"], report


def regenerate(case, cfg):
    g = np.asarray(case["grade"])
    h = np.einsum("i,ijk->jk", g*2000, np.tanh(np.stack([E, S])/2000))
    if case["bowl"]:
        a, b, sigma, depth = case["bowl"]
        h -= depth*np.exp(-((E-a)**2+(S-b)**2)/(2*sigma**2))
    waves = cfg["waves_amplitude_period_angle_deg"]
    phases = np.random.default_rng(case["seed"]).random(len(waves))*2*np.pi
    for (amplitude, period, deg), phase in zip(waves, phases):
        along = E*np.cos(np.radians(deg))+S*np.sin(np.radians(deg))
        h += case["waves"]*amplitude*np.sin(phase+2*np.pi*along/period)
    return (h-h[48, 48])+case["base_m"]


def inputs(base, key, cfg, case, row):
    check = artifact(OPEN, SIM+"released/checks_"+key+".json")
    require(b"\r" not in check and sha(check.replace(b"\n", b"\r\n")) == row["checks_sha256"],
            "checks Git LF to released CRLF")
    checks = unpack(check)
    def load(folder, stem, keys):
        data = (base/folder/key/(stem+".npz")).read_bytes()
        require(len(data) == row[stem+"_bytes"] and
                sha(data) == checks[stem+"_sha256"] == row[stem+"_sha256"], stem)
        return archive(data, keys.split())
    image = load("anonymous", "image", "if_image pid line0 lon_E lat_N")
    truth = load("released_truth", "truth", "height_m spacing_m lat_N lon_E row_bias_px")
    lon, lat = cfg["anchors_E_N"][int(key)-1]
    require(all((a["lon_E"], a["lat_N"]) == (lon, lat) for a in (image, truth)), "anchor")
    f = image["if_image"]
    require(f.shape == tuple(cfg["shape"]) and f.dtype == np.float32
            and image["pid"].tolist() == cfg["camera"] and image["line0"].tolist() == checks["line0"]
            and image["line0"].dtype == np.int32 and checks["min_grid_margin_px"] > 0, "input")
    l, r = cfg["science_columns"]
    for im, cam in zip(f, checks["cameras"], strict=True):
        sci = im[:, l:r]
        require(np.isnan(im[:, :l]).all() and np.isnan(im[:, r:]).all()
                and np.isfinite(sci).all() and [sci.min(), sci.mean(), sci.max()] == cam["min_mean_max_IF"]
                and cam["max_surface_m"] <= cfg["check"]["max_surface_closure_m"]
                and cam["max_roundtrip_px"] <= cfg["check"]["max_roundtrip_px"], "image checks")
    z = truth["height_m"]
    require(z.shape == (97, 97) and z.dtype == np.float64 and truth["spacing_m"] == 2
            and truth["row_bias_px"] == case["bias_px"] and z[48, 48] == case["base_m"], "truth")
    delta = float(abs(regenerate(case, cfg)-z).max())
    require(delta < 1e-9, "synthetic height reconstruction")
    binding = dict(split="test", key=key, lon=lon, lat=lat, row=checks["line0"],
                   images=list(map(array_id, f)))
    log = dict(key=key, truth_max_delta_m=delta, image=row["image_sha256"],
               checks_git_lf=sha(check), checks_manifest_crlf=row["checks_sha256"],
               truth=row["truth_sha256"], binding=binding, signature=sha(encoded(binding)))
    return z, binding, log


def schema(v):
    fields = dict.fromkeys((*METHODS, "raw", "peak", "gap", "residual_init_m"), ((97, 97), "<f8"))
    fields.update(plane_offset_es=((3,), "<f8"), images=((2, 97, 97), "<f4"),
                  slopes=((2, 97, 97, 2), "<f8"))
    masks = ["fixed", "common"]
    for k in METHODS[2:]:
        fields[k+"_coverage"] = ((97, 97), "<f4")
        masks.extend([k+"_valid", k+"_usable"])
    if v == "guarded":
        masks.extend(k+"_inside" for k in METHODS[1:])
    return fields | dict.fromkeys(masks, ((97, 97), "|b1"))


def check_index(index, bindings):
    require([r["binding"] for r in index] == bindings and len(index) == len(IDS), "binding order")
    for item in index:
        require(item["signature"] == sha(encoded(item["binding"])), "binding signature")


def read_version(base, v, bindings, report, inventory):
    dirs = [base/"test"/k for k in (v, VERSIONS[v])]
    pred = artifact(SEAL, ARCH+v+"/prediction.json")
    require(sha(pred) == report["predictions"][v] and
            all((d/"prediction.json").read_bytes() == pred for d in dirs), "prediction index")
    index = unpack(pred)
    check_index(index, bindings)
    result = {}
    for key, entry in zip(IDS, index):
        receipt = artifact(SEAL, ARCH+v+"/"+key+"/receipt.json")
        rec = unpack(receipt)
        require(all((d/key/"receipt.json").read_bytes() == receipt for d in dirs) and
                rec["key"] == key and sha(receipt) == entry["sha256"] and
                rec["signature"] == entry["signature"], "receipt")
        fields = schema(v) if rec["result"]["status"] == "ok" else {}
        require(rec["maps"].keys() == fields.keys(), "prediction schema")
        a, b = (archive((d/key/"maps.npz").read_bytes(), fields) for d in dirs)
        for k, (shape, dtype) in sorted(fields.items()):
            sig = array_id(a[k])
            require(a[k].shape == b[k].shape == shape and a[k].dtype.str == b[k].dtype.str == dtype
                    and sig == rec["maps"][k] == array_id(b[k])
                    and a[k].tobytes() == b[k].tobytes(), (v, key, k))
            inventory.append(dict(version=v, case=key, array=k, shape="x".join(map(str, shape)),
                                  dtype=dtype, bytes=a[k].nbytes, finite=int(np.isfinite(a[k]).sum()),
                                  original_and_replay_sha256=sig))
        result[key] = rec["result"], a
    return result
