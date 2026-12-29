"""公开表可离线验轨迹；--local 另核固定运行的输出和导出摘要。"""
import argparse
import hashlib
import json
from pathlib import Path

D = Path(__file__).resolve().parent


def check(flag, message):
    if not flag:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_bytes())


def main(local):
    scene = read(D/"scene.json")
    pre = read(D/"preflight.json")
    lock = read(D/"upstream.json")
    report = read(D/"report.json")
    projection = read(D/"cpu_projection.json")
    e012 = D.parents[2]/"05_算法代码/official_probe"
    check(lock["pipeline"] == read(e012/"lock.json")["parent"] and
          lock["rasterizer"] == read(e012/"lock.json")["rasterizer"], "E012")
    expected = read(D.parents[1]/"records/E044/predictions.json")["views"]["A_30"]
    check(scene["source"] == expected["input_sha256"], "T11")
    train = report["train"]
    snapshots = train["snapshots"]
    events = train["topology"]
    n = pre["n"]
    check(n == scene["geometry"]["points"] == snapshots["1"]["n"], "initial count")
    check([r["i"] for r in events] == list(range(600, 1201, 100)), "schedule")
    for r in events:
        check(n == r["before"] and r["split_children"] == 2*r["split_retired"], "split")
        n += r["split_children"]+r["cloned"]-r["split_retired"]-r["pruned"]
        check(n == r["after"], "count")
        if str(r["i"]+1) in snapshots:
            check(n == snapshots[str(r["i"]+1)]["n"], "saved count")
    check(n == report["events"]["final"], "final")
    base = D.parents[2]/"local/r330/main"
    hashes = {}
    for key in ("1", "601", "1201"):
        snap = snapshots[key]
        info = report["phases"][key]
        stats = info["stats"]
        conv = info["exchange"]
        check(snap["n"] == stats["n"] == conv["n"] and stats["sha256"] == conv["ply_sha256"]
              == snap["ply"] and conv["lineage_sha256"] == snap["lineage"], "snapshot")
        check(stats["min_median_max"]["eig_min_m2"][0] > 0 and
              snap["sh"] == conv["sh_degree"] == int(int(key) >= 1000), "ellipsoid")
        hashes[f"point_cloud/iteration_{key}/point_cloud.ply"] = snap["ply"]
        for tag in ("field", "lineage", "eyes"):
            hashes[f"{tag}_{key}.npz"] = conv[tag+"_sha256"]
        for eye in ("left", "right"):
            orig = snap["views"][eye]
            after = report["reload"]["views"][key][eye]
            cpu = projection[key][eye]
            check(after["max_abs"] == 0 and all(v == after[k] for k, v in orig.items()), "exact render")
            check(cpu["positive_tiles"] == orig["positive_radii"] and cpu["pixels_above_1dn"] == 0
                  and cpu["rgb_check_max"] < 1/255., "CPU cross-check for this run")
            hashes[f"render_{key}_{eye}.npy"] = conv["render_"+eye]
            hashes[cpu["file"]] = cpu["sha256"]
    if local:
        check(read(base/"report.json") == report and read(base/"cpu_projection.json") == projection,
              "model summary")
        for name, digest in hashes.items():
            with (base/name).open("rb") as f:
                check(hashlib.file_digest(f, "sha256").hexdigest() == digest, "mismatch "+name)
        print("local matched", len(hashes))
    print("public ledger", pre["n"], "->", n)
    for name, digest in hashes.items():
        if "1201" in name:
            print(digest, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local", action="store_true")
    main(p.parse_args().local)
