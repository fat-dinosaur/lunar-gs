"""R155 second phase. Compare the locked recount to the release and frozen offline scorer."""

import csv
import io
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recount as rc
from recount import check, digest

REPO = rc.ROOT.parent
D = rc.DATA
H = rc.HERE
P = rc.ROOT / "protocols"
GATE = REPO / "05_算法代码/shape_gate/gate.py"
GATE_SHA = "ee411ed41c5f116e9050ffb409024a31d991955ee95a6fabc0f2b6477cea203c"
REVS = ["9ab15ebf30ca4b4da78bbc1d1da955c71dda84e1", "5b53bb0c6013665048b2b857d19c3ebb39b3a3bb",
        "d75008e6a1cc8ef6ee1c2a7f0ec4416fd05c89bb", "88795c9b50c9ab2991599497b698076185177642"]


def js(file):
    return json.loads(file.read_bytes())


def eq(a, b, label):
    if a != b:
        raise ValueError(f"{label}: mismatch")


def git(*args):
    return subprocess.check_output(["git", "-c", "core.quotepath=false", *args], cwd=REPO)


def tree(rev, paths):
    # Compare tracked object identifiers only, without opening unlisted working files.
    raw = git("ls-tree", "-z", rev, "--", *paths)
    items = dict(x.split("\t", 1)[::-1] for x in raw.decode().split("\0") if x)
    eq(set(items), set(paths), "git inputs")
    check(all(val.startswith("100644 blob ") for val in items.values()), "regular files")
    return items


def history(s):
    eq(Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve(), REPO.resolve(), "tree")
    eq(s["revision"], REVS[0], "frozen revision")
    for prev, after in zip(REVS, REVS[1:]):
        git("merge-base", "--is-ancestor", prev, after)
    names = list(s["inputs"])
    check(len(names) == 58 and all(".." not in x and not x.startswith(("local", "/", ":"))
                                   for x in names), "inventory")
    eq(tree(REVS[0], names), tree(REVS[-1], names), "unchanged frozen blobs")
    for rev, name in zip(REVS[1:3], ("seeds.lock.json", "predictions.lock.json"), strict=True):
        paths = [(D/name).relative_to(REPO).as_posix()]
        eq(tree(rev, paths), tree(REVS[-1], paths), name)
        eq(git("show", rev + ":" + paths[0]), (D/name).read_bytes(), name)
    return dict(ancestry=REVS, same_git_blobs=len(names), earlier_lock_bytes=2)


def locks():
    s, p, draw = (js(D / n) for n in ("seeds.lock.json", "predictions.lock.json", "draw.json"))
    cfg = js(P / "E030.json")
    sd, pd, dd = (digest((D / n).read_bytes()) for n in
                  ("seeds.lock.json", "predictions.lock.json", "draw.json"))
    eq((s["id"], p["id"], cfg["id"], p["pilot"]), ("E030", "E030", "E030", False), "id")
    eq((cfg["groups"], cfg["calibration"], cfg["split"], cfg["primary"], cfg["reference"],
        cfg["primary_classes"]), (128, 160, "evaluation", rc.PRIMARY, rc.REF, list(rc.TARGET)), "axes")
    eq(cfg["axes"], dict(world=list(rc.WORLD), law=list(rc.LAW), second_sun_rotation_deg=[0, 85]), "axes")
    eq((s["sha256"], p["run"], s["revision"]), (dd, sd, draw["revision"]), "draw")
    eq(cfg["registration"], dict(frozen_revision=s["revision"], draw_digest=sd,
                                 prediction_digest=pd), "registration")
    eq((s["calibration"], s["evaluation"], p["rows"]), (160, 128, 9728), "counts")
    seeds = draw["seeds"]
    check(len(seeds) == 288 and all(type(z) is int and 0 <= z < 2**128 for z in seeds), "range")
    # Invert the public texture labels back to draw identifiers and namespace.
    for role, subset in (("control", seeds[:160]), ("evaluation", seeds[160:]),
                         ("development", list(range(8)))):
        ids = []
        for label in cfg["roles"][role]:
            a, x = label.split("-")
            tag, x = divmod(int(x), 2**192)
            seed, ns = divmod(x, 2**64)
            eq((a, tag, ns), ("texture", 4, 30 + (2**32 if role == "development" else 0)), "role")
            ids.append(seed)
        eq(ids, list(dict.fromkeys(subset)), "seed order")
    verified = []
    for file in (P/"E030_实施.md", P/"E030_开发.md", GATE):
        name = file.relative_to(REPO).as_posix()
        eq(digest(file.read_bytes().replace(b"\r\n", b"\n")), s["inputs"][name], name)
        verified.append(name)
    return p, dict(draw_sha256=dd, seeds_lock_sha256=sd, predictions_lock_sha256=pd,
                   unique_seeds=len(set(seeds)), overlap=len(set(seeds[:160]) & set(seeds[160:])),
                   frozen_sha256_rechecked=verified, **history(s))


def restore(p):
    manifest = js(rc.TABLES / "tables.json")
    names = dict(predictions="predictions", truth="sidecar", cost="cost", maxima="calibration_maxima")
    eq(set(manifest), {k + ".csv" for k in names}, "manifest")
    info = {}
    for name, lock in names.items():
        rec = manifest[name + ".csv"]
        count = 3 if name == "predictions" else 1
        eq(len(rec["parts"]), count, "parts")
        header = None
        chunks = []
        rows = 0
        for i, part in enumerate(rec["parts"], 1):
            filename = f"{name}_{i:02d}.csv"
            eq(part["name"], filename, filename)
            blob = (rc.TABLES / filename).read_bytes()
            eq(digest(blob), part["sha256"], filename)
            check(b"\r" not in blob and blob.endswith(b"\n"), filename)
            h, data = blob.split(b"\n", 1)
            if header is None:
                header = h
            eq(h, header, "header")
            eq(data.count(b"\n"), part["rows"], "part size")
            chunks.append(data)
            rows += part["rows"]
        whole = header + b"\n" + b"".join(chunks)
        eq(rows, rec["rows"], name)
        eq(digest(whole), rec["sha256"], name)
        eq(digest(whole), p[lock + "_sha256"], name)
        info[name] = dict(rows=rows, parts=count, sha256=digest(whole))
    costs = rc.read("cost_01.csv")
    eq([int(r["group"]) for r in costs], list(range(288)), "times")
    check(all(0 < float(r["seconds"]) < 10**8 for r in costs), "times")
    return info


def alias(m):
    return m[4:] + "_raw" if m.startswith("raw_") else m


def detail_check():
    # Use the committed first pass, not the scoring code, to predict every public field.
    cells = rc.csv_data((H / "cells.csv").read_bytes())
    expected = {}
    for row in cells:
        w = row["world"]
        if w not in rc.WORLD:
            continue
        m = row["method"]
        key = (alias(m), w, row["law"], -1 if row["turn"] == "all" else int(row["turn"]))
        check(key not in expected, key)
        expected[key] = dict(n=int(row["n"]), mae_mm=1000 * float(row["mae_m"]),
                             worst_mm=1000 * float(row["worst_ae_m"]), recovered=int(row["hit"]),
                             zero=int(row["zero"]), negative=int(row["negative"]),
                             under_half=0 if w in rc.FLAT else int(row["below"]),
                             over_150=0 if w in rc.FLAT else int(row["over"]),
                             fired=int(row["trigger"]) if m in rc.RULE else -1)
    blob = (D / "details.csv").read_bytes()
    actual = rc.csv_data(blob)
    eq(len(actual), 14*7*5*3, "details")
    for row in actual:
        key = row["method"], row["world"], row["law"], int(row["turn"])
        values = expected.pop(key)
        eq(set(row), set(values) | {"method", "law", "world", "turn"}, key)
        for field, value in values.items():
            eq(type(value)(row[field]), value, (key, field))
    eq(expected, {}, "unmatched")
    return dict(rows=len(actual), key_fields=4*len(actual), integer_fields=7*len(actual),
                errors_mm_fields=2*len(actual), max_abs_difference_mm=0, sha256=digest(blob))


def audit_cutoffs(groups):
    different, changed, ulps = 0, 0, 0
    for i in rc.EVAL:
        for x in groups[i]:
            if x["w"] != "P":
                continue
            v = x["hi"]
            y = 1.5*x["d"]
            different += v != y
            ulps = max(ulps, abs(y-v) / math.ulp(v))
            changed += sum((z <= v) != (z <= y) for z in x["raw"].values())
    return dict(P_cutoffs_different=different, max_ulp=ulps, raw_class_changes=changed)


def expected_groups():
    out = {g: dict(group=g) for g in rc.EVAL}
    for row in rc.csv_data((H / "groups.csv").read_bytes()):
        m = row["method"]
        g = int(row["group"])
        item = out[g]
        key = alias(m)
        check(key + "_hits" not in item, "repeated method")
        item[key + "_hits"] = int(row["hit"])
        if m in rc.RULE:
            item[key + "_false"] = int(row["flat_rows"])
    return list(out.values())


def expected_summary(groups, locked):
    # Reformat already committed independent counts using the author's field names.
    r = locked["main"]
    results = {}
    for m in rc.ALL:
        k = alias(m)
        v = [g[k+"_hits"] for g in groups]
        delta = [g[k+"_hits"] - g["profile_abs_hits"] for g in groups]
        a = dict(primary_success=sum(v), rate=sum(v)/2048, worst_group_hits=min(v),
                 best_group_hits=max(v), gain_vs_profile=sum(delta)/2048,
                 wins=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta),
                 ties=delta.count(0))
        if m in rc.RULE:
            alerts = [g[k + "_false"] for g in groups]
            a.update(flat_alerts=sum(alerts), flat_groups=sum(f > 0 for f in alerts))
        results[k] = a
    failures, status = {}, Counter()
    for role, key in (("calibration", "status_cal"), ("evaluation", "status_eval")):
        part = locked[key]
        for k, errors in part["errors"].items():
            failures[k + "_error"] = failures.get(k + "_error", 0) + errors
            if role == "evaluation":
                failures["evaluation_" + k + "_error"] = errors
        states = part["states"]
        status["total"] += part["n"]
        for k, label in (("winner", "winner"), ("converged", "all")):
            status[role+"_"+label] = states[k].get("1", 0)
            status[label] += states[k].get("1", 0)
        for k in ("flat0", "flat", "neg", "pos", "status"):
            for name, num in states[k].items():
                status[role + "_" + ("" if k == "status" else k + "_") + name] = num
        for k in ("at_gain", "at_depth"):
            status[role + "_" + k] = states[k].get("1", 0)
        status[role+"_evals"] = part["evals"]
        # Check this extra diagnostic separately on all input rows in compare_scorer.
        status[role+"_negative"] = 0
    bound = dict(lower_millionths=r["lower_tick"], positive=r["lower_tick"] >= 0,
                 above_tenth=r["lower_tick"] >= 100000,
                 e_at_zero=r["e_at_tick"]["0"], e_at_tenth=r["e_at_tick"]["100000"])
    return dict(id="E030", mean_gain_check=bound, passed_and_positive_mean=r["supports_gt_0"],
                passed_and_above_tenth_mean=r["supports_gt_10pp"], calibration_groups=160,
                evaluation_groups=128, rows=9728, primary=rc.PRIMARY, reference=rc.REF,
                primary_per_group=16, main_p_one_sided=r["sign_p"], main_p_fraction=r["sign_exact"],
                criteria=dict(gain=r["gain_pass"], paired_sign=r["sign_pass"],
                              false_groups=r["flat_groups"] <= 6, no_exception=r["errors"] == 0),
                formal_size=True, passed=r["pass_main"], met_75_and_passed=r["absolute_75"] and r["pass_main"],
                thresholds=locked["thresholds"], errors=failures, convergence=dict(status), methods=results)


def scalars(x):
    return sum(scalars(v) for v in x.values()) if isinstance(x, dict) else 1


def encoded(rows):
    out = io.StringIO(newline="")
    csv_out = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    csv_out.writeheader()
    csv_out.writerows(rows)
    return out.getvalue().encode("ascii")


def compare_scorer(p, independent):
    # Phase two only. Execute only the reviewed, hash-pinned, offline standard-library
    # module. Use its bytes directly, never a cached import or a simulator.
    source = GATE.read_bytes().replace(b"\r\n", b"\n")
    eq(digest(source), GATE_SHA, "scorer source")
    namespace = {"__name__": "published_e030_gate"}
    exec(compile(source, "gate.py", "exec"), namespace)
    pred = [item for i in (1, 2, 3) for item in rc.read(f"predictions_0{i}.csv")]
    truth = rc.read("truth_01.csv")
    check(all(float(item["negative_fraction"]) == 0 for item in pred), "negative fractions")
    groups, summary, details, maxima = namespace["score"](pred, truth, p["thresholds"])
    expected = expected_groups()
    eq(groups, expected, "per group counts")
    eq(summary, expected_summary(expected, js(H/"locked.json")), "summary fields")
    eq(encoded(details), (D/"details.csv").read_bytes(), "details exact bytes")
    eq(maxima, [independent[k] for k in rc.CAL], "maxima recomputation")
    return dict(gate_sha256=GATE_SHA, group_count_values=128*(14+8),
                group_rows=len(groups), groups_csv_sha256=digest(encoded(groups)),
                summary_fields=scalars(summary), summary_equal=True,
                summary_json_sha256=digest((json.dumps(summary, indent=2, sort_keys=True,
                                                       ensure_ascii=False)+"\n").encode("utf-8")),
                detail_bytes_equal=True, negative_fraction_zeros=len(pred))


def compare():
    p, chain = locks()
    info = restore(p)
    locked = js(H / "locked.json")
    for name, sha in locked["inputs"].items():
        check(name in {f"predictions_0{i}.csv" for i in (1, 2, 3)} |
              {"truth_01.csv", "cost_01.csv"}, "input")
        eq(digest((rc.TABLES / name).read_bytes()), sha, name)
    groups = rc.load()
    maxima, _, q = rc.calibrate(groups)
    eq(q, locked["thresholds"], "first thresholds")
    eq(q, p["thresholds"], "published thresholds")
    out = [dict(group=g, **maxima[g]) for g in rc.CAL]
    eq(encoded(out), (rc.TABLES / "maxima_01.csv").read_bytes(), "maxima bytes")
    details = detail_check()
    cutoffs = audit_cutoffs(groups)
    replay = compare_scorer(p, maxima)
    return dict(history=chain, whole_tables=info, thresholds=8, calibration_values=1280,
                published_details=details, conventional_P=cutoffs, offline_only=replay)


if __name__ == "__main__":
    report = json.dumps(compare(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    dest = H / "comparison.json"
    if sys.argv[1:] == ["--create"]:
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            f.write(report)
    eq(dest.read_text(encoding="utf-8"), report, dest.name)
    print(dest.name, digest(report.encode()))
