"""把LOLA RDR 光斑投影到已下载的 4 个 NAC-R 真实窗口，统计可用范围。"""
import argparse
from collections import Counter
import json
from pathlib import Path

from fetch_spice import inventory
from pushbroom import CACHE, HERE, SCENES, camera_set, geocentric
from recompute import RIGHT, digest, read_csv, write_csv


def run(args):
    inventory(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    ranges = {r["product"]: (int(r["first_line"]), int(r["stop_line"]))
              for r in read_csv(args.strips)}
    ignored_orbits = {int(row["ORBIT_NUMBER"]) for row in SCENES.values()}
    # 只在着陆区纬向子集内求根，主动排除四条 NAC 对应轨号，不用 NAC 或 DTM 高程代替实测半径。
    candidates = [r for r in read_csv(args.points) if 0.64 <= float(r["lat_n"]) <= 0.71
                  and int(r["orbit"]) not in ignored_orbits]
    overlapping = []
    with camera_set(args.cache, "grail") as cameras:
        for obs in candidates:
            xyz = geocentric(float(obs["lat_n"]), float(obs["lon_e"]), int(obs["radius_mm"])/1000)
            result = {k: obs[k] for k in ("orbit", "record", "spot", "lat_n", "lon_e", "h_m", "status")}
            flags = []
            for pid in RIGHT:
                cam = cameras[pid]
                sample, line = cam.project(xyz)
                lo, hi = ranges[pid]
                keep = cam.inside(sample, line) and lo-0.5 <= line < hi-0.5
                flags.append(keep)
                result[pid+"_sample"] = sample if keep else None
                result[pid+"_line"] = line if keep else None
            result["both_2011"] = int(all(flags[:2]))
            result["both_2013"] = int(all(flags[2:]))
            result["all_four"] = int(all(flags))
            if result["both_2011"] or result["both_2013"]:
                overlapping.append(result)
    write_csv(args.out/"lola_in_strips.csv", overlapping)
    out = dict(points_sha256=digest(args.points), strips_sha256=digest(args.strips),
               latitude_deg=[0.64, 0.71], excluded_orbits=sorted(ignored_orbits),
               candidate_points=len(candidates))
    for k in ("both_2011", "both_2013", "all_four"):
        pts = [r for r in overlapping if r[k]]
        out[k] = dict(n=len(pts), orbits=dict(sorted(Counter(int(r["orbit"]) for r in pts).items())),
                      dtm_conf_pass=sum(r["status"] == "ok" for r in pts))
    (args.out/"lola_strips.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--points", type=Path, default=CACHE.parent/"altimetry"/"results"/"points.csv")
    parser.add_argument("--strips", type=Path, default=HERE.parent/"imagery"/"strips.csv")
    parser.add_argument("--out", type=Path, default=CACHE/"results")
    run(parser.parse_args())
