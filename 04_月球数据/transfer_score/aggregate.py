"""Paired site summaries only. No pooling of pixels, model selection or registration."""
import argparse
from collections import Counter
import csv
import json

from score_source import HERE, ORDER, PLAN, emit, np, sha, single_cpu, table


def paired(values):
    a = np.asarray(values, float)
    if len(a) == 0:
        return dict(n=0, missing=len(ORDER))
    return dict(n=len(a), missing=len(ORDER)-len(a), positive=int((a>0).sum()), tied=int((a==0).sum()),
                p10=np.percentile(a, 10), median=np.median(a), p90=np.percentile(a, 90),
                mean=np.mean(a))


def summarize(data):
    rows = {(r["site"], r["model"]): r for r in data}
    models = PLAN["models"]
    if len(data) != len(rows) or set(rows) != {(i,m) for i in ORDER for m in models}:
        raise ValueError("denominator mismatch")
    def values(a, field, b=None, field2=None):
        for key in ORDER:
            r = rows[key, a].get(field)
            s = rows[key, b].get(field2 or field) if b else "0"
            if r and s:
                yield float(r)-float(s)
    records, contrasts = [], []
    fields = ("ncc01", "ncc23", "rank23", "ncc02", "ncc13", "ncc03", "ncc12",
              "similar_phase", "wide", "permuted")
    for m in models:
        result = dict(model=m)
        for field in fields:
            p = paired(list(values(m, field)))
            result[field+"_n"] = p["n"]
            result[field+"_median"] = p.get("median")
        records.append(result)
        contrasts.append(dict(first=m, second=m, field="ncc23-minus-permuted",
                              **paired(list(values(m, "ncc23", m, "permuted")))))
        for first, second in (("stereo", m), ("flat", m)):
            if first != second:
                for f in ("ncc23", "rank23", "ncc01", "similar_phase", "wide"):
                    contrasts.append(dict(first=first, second=second, field=f,
                                          **paired(list(values(first, f, second)))))
    status = {m: dict(Counter(rows[k,m]["status"] for k in ORDER)) for m in models}
    return records, contrasts, status


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--write", action="store_true")
    args = arg.parse_args()
    with single_cpu(), (HERE/"scores.csv").open(encoding="utf8", newline="") as f:
        records, tests, status = summarize(list(csv.DictReader(f)))
        lock = json.loads((HERE/"source_lock.json").read_text(encoding="utf8"))
        slopes = [r["slope_deg"] for r in lock.values() if r["source_status"] == "ok"]
        sat = [r["boundary_fraction"] for r in lock.values() if r["source_status"] == "ok"]
        meta = dict(stereo_slope_deg_p10_p50_p90=np.percentile(slopes, [10,50,90]),
                    disparity_boundary_fraction_p50_max=[np.median(sat), max(sat)],
                    status=status, sha256={p:sha((HERE/p).read_bytes()) for p in (
                        "plan.json", "proposal.json", "source_lock.json", "scores.csv", "geometry.csv")})
        for filename, text in (("medians.csv", table(records)), ("contrasts.csv", table(tests)),
                               ("summary.json", emit(meta))):
            if args.write:
                (HERE/filename).write_bytes(text.encode())
            elif (HERE/filename).read_bytes() != text.encode():
                raise ValueError(filename)
        for r in records:
            print(r["model"], *(round(r[k+"_median"], 4) for k in ("ncc01", "ncc23", "rank23", "wide", "similar_phase", "permuted")))
        for r in tests:
            if (r["first"] == "flat" or r["second"] in ("flat", "inverted")) and r["field"].startswith("ncc23"):
                print(r["first"], r["second"], r["field"], r["n"], r["positive"], round(r["median"], 5))
