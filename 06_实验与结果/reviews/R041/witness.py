"""R041. Independent read-only audit of a complete E014 image-only prediction package.
This program cannot approve, publish, acquire or score a prediction.
"""
import argparse
import stat
from collections import Counter
from pathlib import Path

from identity import (GEO, HERE, IDS, NAMES, PINS, check, decode, encode, exact, expected_binding,
                      manifest, pin, sensor, sha, specification, unpack)
from horizontal import roster
from discs import observable
from logic import audit_maps, decide
from support import Ledger

PARTS = ("maps.npz", "pressure.npz", "receipt.json")
LIMITS = [
    "仅检查外部摘要约束下的交付、水平几何和声明的一致性，未授权签收。",
    "未见原图、相机与作业资产，不能重投影或验证姿态、64 px 区间和裁片内容。",
    "不能独立重建未保存的候选、光度、有效率、稀疏匹配、拒判现场及优化步骤。",
    "作业内只核门禁摘要声明，不会按声明路径取回或批准汇总。",
    "共同域以已保存的有效性、可用性和覆盖字段为条件。无测高或评分。",
]


def plain(path):
    check(path.is_absolute() and ".." not in path.parts and not path.anchor.startswith("\\\\")
          and not any(":" in p or p.endswith((".", " ")) for p in path.parts[1:]), "absolute path required")
    for p in (*reversed(path.parents), path):
        try:
            info = p.lstat()
        except FileNotFoundError:
            continue
        check(not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400,
              "linked or reparse path")
    return path


def read_only(path, limit):
    p = plain(path)
    check(p.is_file() and p.stat().st_nlink == 1 and p.stat().st_size < limit, "unsafe input")
    with p.open("rb") as f:
        result = f.read(limit)
    check(len(result) < limit, "oversized file")
    return result


class Sources:
    """Only fixed names below the explicitly provided out and optional public mirror."""
    def __init__(self, out, published=None):
        check(out.name == "out", "supply absolute path to out")
        self.out = plain(out)
        self.sealed = plain(out/"sealed")
        self.mirror = plain(published) if published is not None else None
        check({p.name for p in out.iterdir()} == set(IDS) | {"sealed"}, "missing or extra windows")
        for directory in (self.sealed, self.mirror):
            if directory is not None:
                check({p.name for p in directory.iterdir()} == NAMES, "seal inventory")

    def public(self, name):
        check(name in NAMES, "unlisted receipt")
        raw = read_only(self.sealed/name, 2_000_000)
        if self.mirror is not None:
            check(raw == read_only(self.mirror/name, 2_000_000), "published copy differs")
        return raw

    def local(self, key, name):
        check(key in IDS and name in PARTS, "unlisted private product")
        directory = plain(self.out/key)
        if name == "receipt.json":
            check({f.name for f in directory.iterdir()} == set(PARTS), "station contents")
        return read_only(directory/name, 12_000_000 if name == "maps.npz" else 2_000_000)


def station_check(src, station, rec, job, seen):
    pos = station["position"]
    key = pos["key"]
    raw = src.public(key+".json")
    check(sha(raw) == rec["receipt_sha256"] and raw == src.local(key, "receipt.json"), "receipt differs")
    r = decode(raw)
    check(set(r) == {"binding", "signature", "sensor", "result", "projected_images_sha256",
                     "files", "center", "spots", "same_edges"}, "receipt keys")
    b = expected_binding(pos, job)
    exact(r["binding"], b, "evaluation role, spot identity, grid, camera or method order")
    check(sha(encode(b)) == r["signature"], "binding digest")
    sensor(r["sensor"], seen)
    result = r["result"]
    check(result["status"] == rec["status"], "ledger status")
    phase = decide(result)
    ok = phase == "mapped"
    if ok:
        pin(r["projected_images_sha256"])
        check(min(r["sensor"]["finite"]) > 0, "empty input mapped")
    else:
        check(r["projected_images_sha256"] is None, "image retained after refusal")
    shapes = specification(ok, pos["point_keys"])
    check(set(r["files"]) == set(shapes), "artifact inventory")
    files = {f: unpack(src.local(key, f), r["files"][f], layout) for f, layout in shapes.items()}
    maps = files["maps.npz"]
    details = audit_maps(maps, result) if ok else {}
    stats, flags = observable(station, maps, r, files["pressure.npz"])
    return dict(key=key, site=pos["site"], orbit=pos["orbit"], phase=phase, status=result["status"],
                frames=pos["frames"], spots=len(pos["point_keys"]), same=pos["same_edges"],
                cross=len(station["cross"]), receipt_sha256=sha(raw),
                files={f: v["sha256"] for f, v in r["files"].items()},
                projected_images_sha256=r["projected_images_sha256"],
                clock_keys_sha256=sha(encode(station["clock_keys"])),
                array_count=sum(map(len, files.values())), sparse=result["sparse"]["status"],
                comparison=result["sparse"]["comparison"], chosen=result["chosen"],
                common_reasons=dict(Counter(x["common"]["reason"] or "full" for x in r["spots"])),
                competitor_gap=result.get("competitor_gap"), **details, **stats), flags


def examine(src, stations, job, expected):
    obj, audit = manifest(src.public("prediction.json"), expected, job, stations)
    ledger, reviews, seen = Ledger(), [], {}
    for station, entry in zip(stations, obj["records"], strict=True):
        try:
            row, support = station_check(src, station, entry, job, seen)
            row["bits"] = ledger.add(station, support, mapped=row["phase"] == "mapped")
            reviews.append(row)
        except Exception as exc:
            raise ValueError(f"window {entry['key']} {entry['site']} failed: {exc}") from exc
    totals = {k: sum(row[k] for row in reviews)
              for k in ("frames", "spots", "same", "cross", "valid_nodes", "total_nodes", "array_count")}
    check(totals["spots"]*289 == totals["total_nodes"], "lost pressure stations")
    maxima = {k: max(row["maxima"].get(k, 0.) for row in reviews)
              for k in set().union(*(r["maxima"] for r in reviews))}
    coverage = ledger.finish()
    reasons = sum((Counter(r["common_reasons"]) for r in reviews), Counter())
    check(sum(reasons.values()) == totals["spots"] and
          reasons["full"] == coverage["all_tracks"]["spots"]["full_ten"], "disc reason totals")
    coverage.update(common_disc_reasons=dict(reasons), pressure_checked=True)
    return dict(study="E014", n=len(reviews), prediction_sha256=expected,
                job_sha256=job, freeze_sha256=obj["job"]["freeze_sha256"],
                job_audit=audit, status="unapproved", public_mirror=src.mirror is not None,
                geometry_sha256={k: PINS["files"][k] for k in GEO},
                verifier_sha256={k: sha((HERE/k).read_bytes()) for k in
                                 ("identity.py", "logic.py", "discs.py", "horizontal.py",
                                  "support.py", "witness.py", "pins.json", "PLAN.md")},
                limits=LIMITS, reviews=reviews, support=coverage,
                failures={r["key"]: r["status"] for r in reviews if r["phase"] != "mapped"},
                mapped_missing_common={r["key"]: r["bits"]["common"].count("0")
                                       for r in reviews if r["phase"] == "mapped" and "0" in r["bits"]["common"]},
                status_counts=dict(Counter(r["status"] for r in reviews)),
                phase_counts=dict(Counter(r["phase"] for r in reviews)),
                sparse_comparison=dict(Counter(r["comparison"] for r in reviews)),
                max_pressure_error_m=max(r["max_pressure_error_m"] for r in reviews),
                maxima=maxima, totals=totals)


def save_review(data):
    path = plain(HERE/"review.json")
    if path.exists():
        check(read_only(path, 8_000_000) == data, "existing review differs")
    else:
        with path.open("xb") as f:
            f.write(data)


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    folder = parser.add_mutually_exclusive_group(required=True)
    folder.add_argument("--out", type=Path, help="正式影像输出目录 out 的绝对路径")
    folder.add_argument("--stage", type=Path, help="out 的上级目录，仅访问其 out 子目录")
    parser.add_argument("--published", type=Path, help="另发的公开封存副本，逐文件比对")
    parser.add_argument("--job-sha256", "--job", required=True, dest="job")
    parser.add_argument("--prediction-sha256", "--prediction", "--expected", required=True, dest="expected")
    parser.add_argument("--save-review", action="store_true", help="仅保存未签的 review.json")
    opt = parser.parse_args(args)
    pin(opt.job)
    pin(opt.expected)
    stations = roster()
    src = Sources(opt.out or opt.stage/"out", opt.published)
    report = examine(src, stations, opt.job, opt.expected)
    data = encode(report)
    print(encode({k: report[k] for k in ("n", "status", "job_sha256", "prediction_sha256",
                 "totals", "status_counts", "max_pressure_error_m", "maxima")} |
                 {"support": report["support"]["overall"]}).decode())
    print("review_sha256", sha(data))
    if opt.save_review:
        save_review(data)


if __name__ == "__main__":
    main()
