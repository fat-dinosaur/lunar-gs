"""先执行独立核账，再与固定版本的披露记录对照。不导入实验程序。"""
from collections import Counter
import csv
import hashlib
import io
import json
import math
from statistics import fmean

from recount import (BASE, BOUNDS, DATA, FAMILIES, GROUPS, METHODS, REGIMES, TARGETS,
                     blob, recount, report, require, summarize, table)


def parse(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def check(want, actual, label):
    if isinstance(want, float):
        ok = actual is not None and math.isclose(want, actual, rel_tol=0, abs_tol=1e-14)
    else:
        ok = want == actual
    require(ok, (label, want, actual))


def derived(x, p):
    # 仅在对照阶段检查旧诊断列。此表中平方误差增加超 1e-8 与旧标记吻合。
    return dict(useful=x["whole"], central=x["central"], shape=x["shape"], same=x["same"],
                strict=x["atten"], lossy=x["atten"], B_worse=x["B_down"],
                amp_abs_worse=x["amp_down"], amp_worse=x["p"]-p["p"] > 1e-8,
                worse=x["l"]-p["l"] > 1e-8,
                gap=None if x["action"] is None else (x["h_gap"] or x["d_gap"]),
                B_gap=x["B_gap"], amp_gap=x["amp_gap"])


def compare(rows, votes, info):
    original = parse(blob(DATA))
    planes = {x["case"]: x for x in rows if x["method"] == "plane"}
    gain_keys = ("gain_h", "gain_d", "B_gain_m", "amp_gain_m")
    for x, y in zip(rows, original, strict=True):
        tag = (x["case"], x["method"])
        check(tag, (y["case"], y["method"]), tag)
        x.update(zip(gain_keys, x["gains"]))
        x.update(zip(BOUNDS, x["lb"]))
        x["marks"] = derived(x, planes[x["case"]])
        for k, a in x["marks"].items():
            check("" if a is None else str(int(a)), y[k], (tag, k))
        for k in (*gain_keys, "p", "l"):
            check(x[k], float(y[k]), (tag, k))
        # 表内编码检查。signed 停步的幅度下界为零，行动时缺失。
        supplied = {"plane": 0, "full": 2, "signed": 4 if x["stop"] else 3, "strict": 4}
        check([i < supplied[x["method"]] for i in range(4)],
              [b is not None for b in x["lb"]], tag)
        require(all(b is None or b >= 0 for b in x["lb"]), tag)
        require(not any(x[k+"_gap"] for k in TARGETS), tag)

    records = {k: blob("records/E027/"+k) for k in ("summary.json", "trials.csv")}
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in records.items()}
    check(digests, json.loads(blob("records/E027/manifest.json"))["outputs"], "manifest")
    result = json.loads(records["summary.json"])
    trials = parse(records["trials.csv"])
    check(list(GROUPS), sorted(int(t["group"]) for t in trials), "groups")
    counts = info["counts"]
    check((64, 768, 3072), (result["n"], result["scenes"], result["rows"]), "panel")
    check(counts["H1_fail"], result["failures"], "failures")
    check(counts["upper_95"], result["upper"], "upper")
    check(dict(zip(("H1", "H2", "H3", "H4", "H5"), counts["passed"])), result["passed"], "H")
    for h in ("H4", "H5"):
        for k, n in (("lost", -1), ("tied", 0), ("gained", 1)):
            check([v["group"] for v in votes if v[h] == n], result["pairs"][h][k], (h, k))
        check(counts[h]["net"], result["pairs"][h]["net"], h)
        check(counts[h]["both"]+counts[h]["neither"], result["pairs"][h]["ties"], h)

    # 对照记录的附加分项。central 和 shape 的描述性组票各需两景。
    keys = dict(useful="whole", central="central", shape="shape", same="same",
                useful_B_1mm="B_mm_whole", useful_amp_1mm="amp_mm_whole")
    scene_counts = 0
    for m in METHODS:
        part = [x for x in rows if x["method"] == m]
        six = [x for x in part if x["primary"]]
        group_sums = [summarize([x for x in six if x["group"] == g]) for g in GROUPS]
        for name, col in keys.items():
            threshold = 2 if name in ("useful", "central", "shape") else 1
            field = m+"_"+name
            flags = [int(s[col] >= threshold) for s in group_sums]
            check(sum(flags), result["votes"][name][m], field)
            for trial in trials:
                g = int(trial["group"])
                check(flags[g], int(trial[field]), (field, g))
                check(group_sums[g][col], int(trial[field+"_count"]), (field, g, "count"))
        for trial in trials:
            g = int(trial["group"])
            check(group_sums[g]["atten"], int(trial[m+"_lossy"]), (m, g, "lossy"))
        compare_cell(six, result["relief"][m])
        scene_counts += 1
        for r in REGIMES:
            regime_rows = [x for x in part if x["regime"] == r]
            block = result["details"][r]
            if m == "strict":
                failures = {x["group"] for x in regime_rows if x["fail"]}
                check(len(failures), block["failure_groups"], (r, "failures"))
                for trial in trials:
                    check(int(trial["group"]) in failures, int(trial[r+"_failure"]), r)
            for f in (*FAMILIES, "all"):
                compare_cell([x for x in regime_rows if f == "all" or x["family"] == f],
                             block[f][m])
                scene_counts += 1
    strict = [x for x in rows if x["primary"] and x["method"] == "strict"]
    wrong = [x for x in strict if x["amp_mm"] and not x["whole"]]
    examples = [dict(group=x["group"], case=x["case"], regime=x["regime"],
                     d_reduction_pct=100*x["gains"][1]/planes[x["case"]]["d"],
                     gain_mm=1000*x["gains"][3], lb_mm=1000*x["lb"][3], whole=x["whole"])
                for x in strict if x in wrong or (x["whole"] and not x["amp_mm"])]
    return dict(records_sha256=digests, rows_checked=len(rows), summary_cells=scene_counts,
                groups_checked=len(trials), full_p_up_only_at_1e_10=
                [x["case"] for x in rows if x["p_up"] and not x["marks"]["amp_worse"]],
                H2_if_drop_whole=len({x["group"] for x in strict if x["amp_mm"]}),
                H2_cases=examples)


def compare_cell(rows, ref):
    n = len(rows)
    check(n, ref["n"], "n")
    check(dict(Counter(x["why"] for x in rows)), ref["why"], "why")
    for k in ("action", *rows[0]["marks"]):
        vals = [x["action"] if k == "action" else x["marks"][k] for x in rows]
        check(sum(v for v in vals if v is not None) if any(v is not None for v in vals)
              else None, ref[k], k)
    for k in (*BASE, "p", "l", "gain_h", "gain_d", "amp_gain_m", "B_gain_m", *BOUNDS):
        vals = [x[k] for x in rows if x[k] is not None]
        if k in BOUNDS:
            check(len(vals), ref[k+"_n"], k)
        check(fmean(vals) if len(vals) == n else None, ref[k], k)
    for k in ("B", "amp"):
        check(sum(x[k+"_mm"] for x in rows), ref[k+"_1mm"], k)
        check(sum(x[k+"_mm"] and x["whole"] for x in rows), ref["useful_"+k+"_1mm"], k)


def target_table(rows):
    # 只给全覆盖的分层写下界均值，避免只算停步行而产生误导。
    for method in METHODS:
        panel = [x for x in rows if x["method"] == method]
        for scope, subset in (("all", panel), ("six", [x for x in panel if x["primary"]]),
                              ("pressure", [x for x in panel if x["regime"] == "stress"])):
            for i, k in enumerate(TARGETS):
                reported = [x for x in subset if x["lb"][i] is not None]
                move = [x for x in reported if x["action"]]
                diffs = [(x["gains"][i]-x["lb"][i], x["case"]) for x in move]
                margin, case = min(diffs, default=(None, None))
                yield dict(method=method, scope=scope, target=k, unit="m2" if i < 2 else "m",
                           n=len(subset), mean_gain=fmean(x["gains"][i] for x in subset),
                           negative=sum(x[k+"_down"] for x in subset),
                           missing=len(subset)-len(reported), present=len(reported),
                           zero_stop=sum(x["stop"] for x in reported),
                           with_action=len(move),
                           mean_lb=(fmean(x["lb"][i] for x in reported)
                                    if len(reported) == len(subset) else None),
                           missed=sum(x[k+"_gap"] for x in reported),
                           min_moving_margin=margin, case=case)


def availability(rows):
    cells = {}
    for x in rows:
        row = cells.setdefault(x["case"], {"case": x["case"], "group": x["group"],
                                           "family": x["family"], "regime": x["regime"]})
        state = "".join("-" if b is None else "0" if b == 0 else "+" for b in x["lb"])
        row[x["method"]] = (x["why"] or "base") + "/" + state
    return [cells[key] for key in sorted(cells)]


if __name__ == "__main__":
    rows, votes, info, _ = recount()
    out = compare(rows, votes, info)
    report("comparison.json", json.dumps(out, indent=2)+"\n")
    report("targets.csv", table(list(target_table(rows))))
    report("availability.csv", table(availability(rows)))
    print("OK", out["rows_checked"], out["summary_cells"], out["groups_checked"])
