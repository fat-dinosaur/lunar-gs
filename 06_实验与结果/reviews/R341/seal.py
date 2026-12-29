"""R341 input verification and pre-score sealing. No reference or stereo images."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render import H, W, CAL, CTR, F, B, check, check_field, compare, eye, file_arrays, ply, project


HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "R333"
BASE = HERE.parents[2]
R330 = "28ed1b03179efd4f7b0d121b00ba90501432063c"
R333 = "b6797186142ec94d79400349dffbfc19dbfb2210"
E62_SHA = "4f6e3f68e89a042b814905e0b8abb7e2e82e590f409ff316545496d4ff1ab791"
INPUT = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
ARMS = ("fixed", "photo", "axis", "adaptive")
STAGES = ("init", "mid", "final")
STEPS = ("1", "601", "1201")
EYES = ("left", "right")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(data, path):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1, sort_keys=True)
        f.write("\n")


def obj(commit, rel):
    return subprocess.check_output(["git", "show", commit+":"+rel], cwd=BASE)


def check_scorer():
    out = {}
    for name in ("score333.py", "geometry333.py", "PLAN.md"):
        path = EVAL / name
        check(path.read_bytes() == obj(R333, path.relative_to(BASE).as_posix()), "R333 "+name)
        out[name] = sha(path)
    return out


def inventory(m1, m3):
    files, js = {}, {}

    def verify(tag, path, reference):
        h = sha(path)
        check(h == reference, "hash "+tag)
        files[tag] = h

    for key in ("upstream", "scene", "report", "cpu_projection", "preflight"):
        data = obj(R330, "06_实验与结果/reviews/R330/"+key+".json")
        files["R330/"+key+".json"] = hashlib.sha256(data).hexdigest()
        js[key] = json.loads(data)
    up, src = js["upstream"], js["scene"]
    check(up["pipeline"] == "54c035f7834b564019656c3e3fcc3646292f727d" and
          up["rasterizer"] == "9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0", "upstream")
    check(src["source"] == INPUT and src["stride"] == 6 and
          np.allclose(src["geometry"]["center_minus_principal_px"], np.subtract(CTR, CAL),
                      rtol=0, atol=1e-12), "R330 camera")
    r = js["report"]
    n = js["preflight"]["n"]
    check(n == src["geometry"]["points"] == r["train"]["snapshots"]["1"]["n"], "first")
    for rec, t in zip(r["train"]["topology"], range(600, 1201, 100), strict=True):
        check(t == rec["i"] and n == rec["before"] and rec["split_children"] ==
              2*rec["split_retired"], "event")
        n += rec["cloned"]+rec["split_children"]-rec["split_retired"]-rec["pruned"]
        check(n == rec["after"], "count")
        if str(t+1) in STEPS:
            check(n == r["train"]["snapshots"][str(t+1)]["n"], "save")
    check(n == r["events"]["final"], "last")
    for s in STEPS:
        snap = r["train"]["snapshots"][s]
        meta = r["phases"][s]
        conv = meta["exchange"]
        check(snap["sh"] == conv["sh_degree"] == int(s == "1201") and
              snap["n"] == meta["stats"]["n"] == conv["n"] and
              snap["ply"] == conv["ply_sha256"] == meta["stats"]["sha256"] and
              snap["lineage"] == conv["lineage_sha256"], "phase")
        names = {f"point_cloud/iteration_{s}/point_cloud.ply": snap["ply"],
                 f"field_{s}.npz": conv["field_sha256"], f"eyes_{s}.npz": conv["eyes_sha256"]}
        for side in EYES:
            rr = r["reload"]["views"][s][side]
            cpu = js["cpu_projection"][s][side]
            check(rr["max_abs"] == 0 and all(rr[k] == v for k, v in snap["views"][side].items())
                  and cpu["positive_tiles"] == rr["positive_radii"], "recorded reload")
            name = f"cpu_projection_{s}_{side}.npz"
            check(cpu["file"] == name, "CPU name")
            names[name] = cpu["sha256"]
            names[f"render_{s}_{side}.npy"] = conv["render_"+side]
        for name, h in names.items():
            verify("main/"+name, m1/name, h)
    record = HERE.parents[1] / "records/E062/predictions.json"
    verify("E062/predictions.json", record, E62_SHA)
    verify("run/predictions.json", m3/"predictions.json", E62_SHA)
    e = json.loads(record.read_bytes())
    cfg = e["config"]
    check(cfg["inputs"] == INPUT and cfg["method"] == list(ARMS) and
          cfg["camera"] == dict(base=B, cx=CAL[0], cy=CAL[1], fx=F, fy=F, width=W, height=H),
          "E062 camera")
    expected = {"settings.json"}
    for arm in ARMS:
        expected.update(f"{arm}/{p}{ext}.npz" for p in STAGES for ext in ("", "_view", "_right"))
        expected.update(f"{arm}/{part}" for part in ("change40.npz", "change80.npz", "stats.json"))
    check(set(e["files"]) == expected, "whole E062 batch")
    for name in sorted(expected):
        verify("run/"+name, m3/name, e["files"][name])
    check(json.loads((m3/"settings.json").read_bytes()) == cfg, "settings")
    return js, dict(files=files, source=INPUT, r330=R330, r333=R333, scorer=check_scorer(),
                    pipeline=up["pipeline"], rasterizer=up["rasterizer"],
                    outputs={}, diagnostics={}, budgets={})


def store(out, seal, key, z, alpha, image):
    packed = {k: np.ascontiguousarray(v, dtype="<f4") for k, v in
              (("z", z), ("alpha", alpha), ("image", image))}
    check(all(a.shape == (H, W) for a in packed.values()), key)
    ok = packed["alpha"] > 0
    check(np.isfinite(packed["alpha"]).all() and (packed["alpha"] >= 0).all() and
          (packed["alpha"] <= 1).all() and np.isfinite(packed["image"]).all() and
          np.all(np.isfinite(packed["z"][ok]) & (packed["z"][ok] > 0)), "render "+key)
    path = out / (key+".npz")
    with path.open("xb") as f:
        np.savez(f, **packed)
    seal["outputs"][key] = sha(path)


def cpu_pair(out, seal, label, raster):
    gray = raster["rgb"].mean(axis=2)
    for suffix, field in (("Z", "mean_m"), ("H", "depth_m")):
        store(out, seal, label+"_"+suffix, raster[field], raster["alpha"], gray)


def m1_stage(m1, out, seal, meta, s):
    print("GraphDeco", s, flush=True)
    ref = meta["report"]["train"]["snapshots"][s]
    cloud = ply(m1/f"point_cloud/iteration_{s}/point_cloud.ply", ref["n"], ref["sh"])
    data = file_arrays(m1/f"field_{s}.npz")
    check(check_field(data) == ref["n"], "R330 field size")
    for k in ("xyz", "scale", "quat", "alpha"):
        check(np.array_equal(cloud[k].astype("<f4"), data[k]), "field "+k)
    dc = np.clip(cloud["dc"], 0, 1).mean(1).astype("<f4")
    check(np.array_equal(dc, data["gray"]), "DC")
    values = file_arrays(m1/f"eyes_{s}.npz")
    for side in EYES:
        right = side == "right"
        gray = np.clip(eye(cloud, right, export=True)[1], 0, 1).mean(1).astype("<f4")
        check(np.array_equal(gray, values["gray_"+side]), "eyes "+side)
        rgb = np.load(m1/f"render_{s}_{side}.npy", allow_pickle=False).transpose(1, 2, 0)
        a = file_arrays(m1/f"cpu_projection_{s}_{side}.npz")
        raster = project(cloud, CTR, right)
        diag = compare(raster, a, rgb)
        diag.update(n=ref["n"], sh=ref["sh"], covered=int((a["alpha"] > 0).sum()),
                    am_hm_mean_mm=float(np.nanmean((a["mean_m"]-a["depth_m"]).astype(float))*1000))
        seal["diagnostics"]["m1_"+s+"_"+side] = diag
        if not right:
            for suffix, key in (("Z", "mean_m"), ("H", "depth_m")):
                store(out, seal, f"m1_{s}_{suffix}", a[key], a["alpha"], rgb.mean(2, dtype=float))
            if s == "1201":
                shifted = project(cloud, CAL)
                cpu_pair(out, seal, "m1_cal", shifted)
                seal["diagnostics"]["m1_cal"] = comparison(shifted, dict(
                    z=a["mean_m"], alpha=a["alpha"], image=rgb.mean(2, dtype=float)))
        del raster


def comparison(calc, archived):
    a, b = calc["alpha"] > 0, archived["alpha"] > 0
    row = {"both": int((a & b).sum()), "support_xor": int((a ^ b).sum())}
    err = (("z", calc["mean_m"], archived["z"]), ("harm", calc["depth_m"], archived["z"]),
           ("alpha", calc["alpha"], archived["alpha"]),
           ("gray", calc["rgb"].mean(2), archived["image"]))
    for k, u, v in err:
        e = abs(u-v)
        if k in ("z", "harm"):
            e = e[a & b]
        row[k+"_mae"] = float(e.mean())
        row[k+"_max"] = float(e.max())
    return row


def m3_arm(m3, out, seal, arm):
    print("E062", arm, flush=True)
    path = m3 / arm
    stats = json.loads((path/"stats.json").read_bytes())
    check(stats["method"] == arm and stats["trace"][-1][0] == 120 and
          [x["step"] for x in stats["changes"]] == [40, 80], "schedule")
    sizes = []
    for p in STAGES:
        cloud = file_arrays(path/(p+".npz"))
        n = check_field(cloud)
        check(n == stats["phases"][p]["shape"]["count"], "E062 field size")
        sizes.append(n)
        for side in EYES:
            key = "m3_"+arm+"_"+p
            right = side == "right"
            view = file_arrays(path/(p+("_right.npz" if right else "_view.npz")))
            # Compare registered z with both moment readouts of the same field.
            raster = project(cloud, CAL, right)
            row = comparison(raster, view)
            row["n"] = n
            seal["diagnostics"][key+"_"+side] = row
            if not right:
                store(out, seal, key, **view)
                if p == "final":
                    cpu_pair(out, seal, "m3_"+arm+"_cal", raster)
            del raster
    for a, b, c in zip(sizes[:-1], sizes[1:], stats["changes"], strict=True):
        check(a+c["split"]-c["removed"] == b == c["count"], "change count")
    seal["budgets"][arm] = dict(n=sizes, steps=stats["trace"][-1][0],
                                seconds=stats["training_and_io_seconds"],
                                max_alloc=stats["max_allocated"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("m1", "m3", "out"):
        ap.add_argument("--"+k, type=Path, required=True)
    a = ap.parse_args()
    meta, seal = inventory(a.m1, a.m3)
    a.out.mkdir(parents=True, exist_ok=False)
    tr = meta["report"]["train"]
    seal["budgets"]["m1"] = dict(n=[tr["snapshots"][k]["n"] for k in STEPS],
                                  steps=1201, seconds=tr["seconds"],
                                  max_alloc=tr["peak_bytes"]["allocated"])
    for step in STEPS:
        m1_stage(a.m1, a.out, seal, meta, step)
    for arm in ARMS:
        m3_arm(a.m3, a.out, seal, arm)
    check(inventory(a.m1, a.m3)[1]["files"] == seal["files"], "source changed")
    check(len(seal["outputs"]) == 28, "batch")
    dump(seal, a.out/"seal.json")
    dump(seal["outputs"], a.out/"hashes.json")


if __name__ == "__main__":
    main()
