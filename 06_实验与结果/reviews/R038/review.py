"""E014 已提交公开几何的离线复核，不访问工作树数据和网络。"""
import argparse
import json
from itertools import combinations

from batch import approximation, check_batch
from legacy import survey
from objects import HERE, PLAN, BASE, GEOM, MAIN, OLD, digest, load, printed, require
from space import K, km
from windows import audit_windows


def run():
    d = load()
    sources, exposure, legacy, labels = survey(d)
    region, sides, caps, batch, catalog_rows = check_batch(d)
    current = d["public"]["checked"][0]
    logs = d["public"]["selection"]
    selected = current["sides"]["RR"]
    orbits = [r["orbit"] for r in caps if r["rank"] == 3 and r["side"] == "RR"]
    detail, geometry = audit_windows(d, region, sorted(orbits))
    require(sorted(orbits) == logs["orbits"] and len(orbits) == logs["N"] == 16
            and logs["site"] == current["site"] == "JACKSONPK01" and logs["rank"] == 3
            and logs["side"] == "RR" and not d["public"]["authorized_rdr"], "提名")
    require(all(geometry[k] == logs[k] for k in ("windows", "same", "cross")) and
            geometry["unique_clock_keys"] == logs["spots"] and
            abs(logs["max_abs_axis_m"]-geometry["max_axis_m"]) < 1e-6 and
            geometry["bound_half_m"] >= logs["perimeter_lower_m"] > 0, "公布统计或周界")
    require({str(t["orbit"]): t["windows"] for t in detail} == selected["chosen"],
            "逐轨窗口数")
    names = [set(item["observations"]) for item in d["public"]["checked"]]
    require(all(a.isdisjoint(b) for a, b in combinations(names, 2)), "批次内复用影像")
    require(not batch["cross_site_orbits"], "批次内跨站重轨，需标出")
    require(all(not r["old_orbits"] and not r["old_observations"] and r["old_disk_gap_km"] > 0 and
                r["disk_to_8deg_gap_km"] > 0 and r["box_to_old_center_km"] > 8*K/1000 and
                r["nearest_other_disk_gap_km"] > 0 and
                min(r["nearest_center_km"], r["nearest_envelope_km"]) > r["radius_km"] and
                r["coarse_envelope_cap_km"] < r["radius_km"] for r in exposure), "历史或地理冲突")
    require(not legacy["lock_only_images"] and not legacy["lock_only_orbits"], "历史锁漏核")
    q = d["queue"][0]
    jackson = dict(primary={r["pid"][:-2]: int(r["orbit"]) for r in d["cameras"] if r["rank"] == "3"},
                   associated=current["related_orbits"],
                   estimated_neighbor_center_km={k: km(approximation(k), current["xy"])
                                                 for k in q["near"].split("|")},
                   selected=sorted(orbits), other_query=sorted(set(current["all_query_orbits"])-set(orbits)),
                   corner_envelope_with_50km=exposure[0]["coarse_envelope_cap_km"]+50,
                   declared_lower_bound_m=logs["perimeter_lower_m"],
                   all_query_count=len(current["all_query_orbits"]))
    registrations = dict(main=MAIN, candidate=GEOM, commitment=PLAN, common_parent=BASE, earlier=OLD)
    out = {"history.csv": printed(sources), "sites.csv": printed(exposure), "sides.csv": printed(sides),
           "identifiers.csv": printed(labels),
           "catalog.csv": printed(catalog_rows), "caps.csv": printed(caps), "orbits.csv": printed(detail)}
    report = dict(revisions=registrations, input_sha256=d["pins"], metadata=legacy,
                  catalog=batch, jackson=jackson, geometry=geometry,
                  output_sha256={k: digest(v) for k, v in out.items()})
    out["review.json"] = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
                          +"\n").encode()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="仅当结果均不存在时首次写入")
    args = parser.parse_args()
    results = run()
    if args.save:
        require(not any((HERE/k).exists() for k in results), "禁止覆盖")
    for k, data in results.items():
        if args.save:
            with (HERE/k).open("xb") as f:
                f.write(data)
        require((HERE/k).read_bytes() == data, "复算差异 "+k)
        print(k, digest(data))
