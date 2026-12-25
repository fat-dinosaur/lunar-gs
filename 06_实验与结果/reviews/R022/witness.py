"""R022 独立入口。四个必需参数仅检查，额外步骤须由总控明确授权。"""
import argparse
from collections import Counter
import os
from pathlib import Path

from aperture import verify_estimands
from decisions import decision, proxy
from domains import recompute
from identity import (HERE, KEYS, Sources, arrays, digest, encode, ledger, receipt, require, sha)


def examine(src, expected, revision):
    roster = src.index()
    header, records = ledger(src.sealed("prediction.json"), expected, revision, roster)
    reviews = []
    failures, unsupported, seen = {}, {}, {}
    for key, rec, (pos, lines) in zip(KEYS, records, roster, strict=True):
        try:
            result, ids = receipt(src.sealed(key+".json"), key, rec)
            group = proxy(result, lines)
            for j, pair in enumerate(zip(lines, result["finite"], result["strip_hashes"])):
                line, count, sig = pair
                require(seen.setdefault((j, line), (count, sig)) == (count, sig), "同景同起行内容矛盾")
            stage = decision(result)
            data = src.maps(key)
            maps = arrays(data, ids)
            item = dict(key=key, position=pos, status=result["status"], phase=stage, proxy=group,
                        sparse_status=result["sparse"]["status"], comparison=result["sparse"]["comparison"],
                        line0=lines, finite=result["finite"], strip_hashes=result["strip_hashes"],
                        competitor_gap=result.get("competitor_gap"), receipt_sha256=rec["receipt_sha256"],
                        maps_zip_sha256=sha(data), array_count=len(ids), masks=rec["masks"])
            if stage == "mapped":
                native, details = recompute(result, maps)
                estimates = verify_estimands(result, maps, native)
                item.update(details, **estimates)
                coverage = estimates["domains"]["common"]
                if not coverage["guard40"]:
                    unsupported[key] = ("no_nominal40" if not coverage["nominal40"] else "no_guard40")
            else:
                failures[key] = item["status"]
            reviews.append(item)
        except Exception as exc:
            raise ValueError(f"{key} {pos['date']}/{pos['row']} {exc}") from exc
    header.update(status_counts=dict(Counter(r["status"] for r in reviews)),
                  phase_counts=dict(Counter(r["phase"] for r in reviews)),
                  proxy_counts=dict(Counter(r["proxy"] for r in reviews)),
                  array_count=sum(r["array_count"] for r in reviews), failures=failures,
                  mapped_without_guard40=unsupported, reviews=reviews)
    return header


def save_once(name, data):
    path = HERE/name
    if path.exists():
        require(not path.is_symlink() and path.read_bytes() == data, "禁止覆盖 "+name)
        return
    with path.open("xb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())


def reviewed(prior_blob, current_blob, expected):
    require(prior_blob == current_blob and digest(expected) == sha(current_blob),
            "须先逐项复核完全相同的审查记录")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, required=True, help="主仓 local/external/E007/image_run")
    p.add_argument("--published", type=Path, required=True, help="主仓 06_实验与结果/replication/E007_predictions")
    p.add_argument("--expected", required=True, help="总控核定的 prediction.json 精确 SHA-256")
    p.add_argument("--revision", required=True, help="总控核定的完整 40 位预测发布提交")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--save-review", action="store_true", help="仅保存未签审查记录")
    action.add_argument("--sign-reviewed", metavar="SHA256", help="仅另获明确签收指示后传入已审 review.json 摘要")
    args = p.parse_args()
    digest(args.expected)
    src = Sources(args.stage, args.published, args.revision)
    review = examine(src, args.expected, args.revision)
    blob = encode(review)
    print(encode({k: v for k, v in review.items() if k != "reviews"}).decode())
    print("review_sha256", sha(blob))
    if args.save_review:
        save_once("review.json", blob)
    elif args.sign_reviewed is not None:
        prior = HERE/"review.json"
        require(prior.is_file() and not prior.is_symlink(), "无未签审查记录")
        reviewed(prior.read_bytes(), blob, args.sign_reviewed)
        summary = {k: review[k] for k in ("study", "n", "prediction_sha256", "freeze_sha256",
                                         "job_sha256", "revision", "status_counts", "phase_counts")}
        summary.update(approved=True, review_sha256=sha(blob))
        save_once("witness.json", encode(summary))


if __name__ == "__main__":
    main()
