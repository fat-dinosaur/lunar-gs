"""R105 after disclosure. Aggregate paired diagnostic rows without modifying primary votes."""
import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from post_replay import CUT, FAMILIES, GROUPS, METHODS, REGIMES, require, run, sha


def pair(x, base):
    h, d = base["h"]-x["h"], base["d"]-x["d"]
    both = min(h,d) > CUT
    useful = both and h >= .01*base["h"] and d >= .01*base["d"]
    require(useful == x["useful"] and base["a"] == x["a"], "vote or truth")
    dp, du, dl = (x[k]-base[k] for k in ("p","u","ell"))
    require(abs(dp+du-dl) < 1e-12, "paired energy")
    worse = dp > CUT
    atten = worse and 0 <= x["b"] < base["b"] <= x["a"]
    row = dict(x, dp=dp, du=du, dl=dl, amp_better=dp < -CUT, amp_worse=worse, strict=atten,
               unmatch_better=du < -CUT, unmatch_worse=du > CUT, detail_better=dl < -CUT,
               detail_worse=dl > CUT, same_scores=dp == du == dl == h == d == 0 and x["b"] == base["b"])
    for name, flag in (("both", both), ("useful", useful)):
        row[name] = flag
        row[name+"_amp_worse"] = flag and worse
        row[name+"_atten"] = flag and atten
        row[name+"_detail_worse"] = flag and dl > CUT
        row[name+"_betterL_amp_worse"] = flag and dl < -CUT and worse
        row[name+"_betterL_atten"] = flag and dl < -CUT and atten
    return row


def comparison(rows):
    pairs, examples = {}, []
    for f in FAMILIES:
        for r in REGIMES:
            for m in METHODS:
                found = False
                for g in range(GROUPS):
                    key = g, f, r, m
                    x, base = rows[key], rows[g,f,r,"plane"]
                    y = pair(x, base)
                    pairs[key] = y
                    if not found and y["useful_betterL_atten"]:
                        found = True
                        example = dict(method=m, family=f, regime=r, group=g, case=x["case"], a=x["a"])
                        for k in ("b","h","d","p","u","ell"):
                            example[k+"_plane"], example[k+"_method"] = base[k], x[k]
                        examples.append(example)
    return pairs, examples


def mean(v):
    return math.fsum(v)/len(v)


def cluster(values):
    """Equal weight per simulated group, never one replicate per method or scene."""
    n = len(values)
    require(n == GROUPS, "support")
    mu = mean(values)
    se = math.sqrt(math.fsum((v-mu)**2 for v in values)/(n*(n-1)))
    return mu, se, (n*mu-max(values))/(n-1), (n*mu-min(values))/(n-1)


def summarize(cells, fs, rs, method, family, regime):
    blocks = [[cells[g,f,r,method] for f in fs for r in rs] for g in range(GROUPS)]
    ans = dict(method=method, family=family, regime=regime,
               groups=GROUPS, n=sum(map(len,blocks)))
    for k in ("a","b","p","u","ell","dp","du","dl"):
        group_values = [mean([v[k] for v in block]) for block in blocks]
        mu, se, lo, hi = cluster(group_values)
        ans[k] = mu
        if k in ("dp","du","dl"):
            ans[k+"_se"], ans[k+"_loo_min"], ans[k+"_loo_max"] = se, lo, hi
    require(abs(ans["dp"]+ans["du"]-ans["dl"]) < 1e-12, "grouped energy")
    for name in ("same_scores","amp_better","amp_worse","strict","unmatch_better","unmatch_worse",
                 "detail_better","detail_worse","both","both_amp_worse","both_atten","both_detail_worse",
                 "both_betterL_amp_worse","both_betterL_atten","useful","useful_amp_worse","useful_atten",
                 "useful_detail_worse","useful_betterL_amp_worse","useful_betterL_atten"):
        counts = [sum(v[name] for v in block) for block in blocks]
        ans[name] = sum(counts)
        ans[name+"_groups"] = sum(k > 0 for k in counts)
    return ans


def aggregate(rows):
    cells, examples = comparison(rows)
    result = []
    for m in METHODS:
        for family, fs in ([(f, (f,)) for f in FAMILIES]+[("nonflat",FAMILIES[1:]),("all",FAMILIES)]):
            conditions = [(r,(r,)) for r in REGIMES]+[("all",REGIMES)]
            if family == "nonflat":
                conditions.append(("middle_stress", REGIMES[1:]))
            for regime, rs in conditions:
                result.append(summarize(cells, fs, rs, m, family, regime))
    require(len(result) == 350 and len(cells) == 10752, "stratum count")
    return result, examples


def table(rows):
    def fmt(v):
        return format(v, ".12g") if type(v) is float else v
    out = StringIO()
    header = list(rows[0]) if rows else ["method","family","regime","group","case","a"] + [
        k+t for k in ("b","h","d","p","u","ell") for t in ("_plane","_method")]
    w = csv.DictWriter(out, fieldnames=header, lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:fmt(v) for k,v in row.items()})
    return out.getvalue().encode("utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit", action="store_true", help="first write of aggregate diagnostics only")
    args = ap.parse_args()
    names = ["post_summary.csv","post_examples.csv","post_manifest.json"]
    if args.emit:
        require(not any((HERE/k).exists() for k in names), "refusing to replace files")
    rows, info = run()
    summary, examples = aggregate(rows)
    from test_post import audit
    audit(rows, summary, examples)
    out = {names[0]:table(summary), names[1]:table(examples)}
    info.update(plan="9469979", strata=len(summary), examples=len(examples),
                csv_sha256={k:sha(v) for k,v in out.items()})
    out[names[2]] = (json.dumps(info, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    for name, raw in out.items():
        path = HERE/name
        if args.emit:
            with path.open("xb") as file:
                file.write(raw)
        else:
            require(path.read_bytes().replace(b"\r\n", b"\n") == raw, name)
        print(name, sha(raw))


if __name__ == "__main__":
    main()
