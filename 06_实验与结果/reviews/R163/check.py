"""R163 phase two. Recount E033 released labels, support fields and transfer decisions."""
import ast
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep as s
from sweep import require, HERE, TRACKS, WIDTHS, PAIR, AXES

SIDE = (7, 6)
PHASE = s.GEO/"phase_transfer/phase33.py"
ARCHIVE = s.PANELS.parent/"archive33.py"
PHASE_HASH = "0250d2d2d00a150b228498fc8f62ba821251c61fc654f4401fee709a703dcec5"
ARCHIVE_HASH = "a44f2a7504bdaa48bffb895fdf9a6b2568cf65e2efc69b236798ecb660c0175c"


def isolated(path, digest, funcs, **scope):
    # Only pure, explicitly listed functions. Never import the image pipeline.
    source = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(source).hexdigest() == digest, "unexpected author source")
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in funcs]
    require(len(tree.body) == len(funcs), "missing function")
    exec(compile(tree, path.name, "exec"), scope)
    return scope


def permutations(n):
    points = [complex(x, y) for y in AXES[n] for x in AXES[n]]
    # Mirror x to -x before rotating counterclockwise in the east/north plane.
    result = {}
    for code in PAIR:
        r = int(code.removesuffix("M").removeprefix("R"))//90 if code.startswith("R") else 0
        result[code] = tuple(points.index((1j**r)*(-z.conjugate() if "M" in code else z))
                             for z in points)
    actions = set(result.values())
    require(len(actions) == 8 and all(len(set(p)) == n*n for p in actions), "bijections")
    require(all(tuple(p[i] for i in q) in actions for p, q in product(actions, repeat=2)), "D4")
    return result


def d4():
    author = isolated(PHASE, PHASE_HASH, ["transforms"], np=np, require=require)["transforms"]
    report = {}
    for n in SIDE:
        maps = permutations(n)
        require(np.array_equal(author(n), list(maps.values())), "D4 source mismatch")
        report[str(n)] = {code: sum(j == i for i, j in enumerate(perm)) for code, perm in maps.items()}
    return report


def counts():
    blob = (HERE/"counts.csv").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(blob).hexdigest() ==
            "fef396da2e305be210f35a8bab7477d27fa0055e042261751e32eb89c2f92822", "first pass")
    result = {}
    for row in csv.DictReader(blob.decode().splitlines()):
        key = (int(row["width"]), int(row["k"]), row["pair"], int(row["select"]), row["track"])
        require(key not in result, key)
        result[key] = row
    require(len(result) == 1920, "size")
    return result


def med(xs):
    v = sorted(xs)
    return (v[(len(v)-1)//2] + v[len(v)//2])/2 if v else "NA"


def decision(w, k, code, panel, grid, support):
    n = len(grid)
    pair = panel["pairs"][code]

    def peak(obj, ok):
        if obj is None:
            require(ok == 0, "missing")
            return None
        i = obj["index"]
        require(type(i) is int and 0 <= i < n and grid[i] == obj["label"], "grid")
        require(type(obj["ties"]) is int and 1 <= obj["ties"] <= ok, "ties")
        require(-1 <= obj["score"] <= 1, "score")
        return obj["score"]

    joint = peak(pair["joint"], panel["ok_both"])
    out = dict(width=w, k=k, pair=code, joint=joint, joint_high=int(joint is not None and joint >= .96))
    used = []
    tests = []
    for side in SIDE:
        key = f"from{side}_"
        selected = pair[str(side)]
        score = peak(selected, panel[f"ok{side}"])
        require(score is not None, "all released selections expected")
        test = selected["transfer"]
        if joint is not None:
            require(joint <= score + 1.e-12, "joint dominates individual")
        if test is not None:
            require(-1 <= test <= 1 and joint is not None and min(score, test) <= joint + 1.e-12,
                    "transfer")
            require(test <= pair[str(13-side)]["score"] + 1.e-12, "transfer above maximum")
            tests.append(test)
        out[key+"score"] = score
        out[key+"test"] = test if test is not None else "NA"
        out[key+"label"] = selected["label"]
        out[key+"ties"] = selected["ties"]
        out[key+"hit"] = int(test is not None and score >= .96 and test >= .96)
        require(len(selected["native"]) == 2, "two cameras")
        for i, pid in enumerate(TRACKS):
            r = support.pop((w, k, code, side, pid))
            require(int(r["index"]) == selected["index"] and float(r["label_m"]) == selected["label"],
                    "wrong label")
            require(int(r["points"]) == (13-side)**2, "wrong count")
            values = dict(n=int(r["native"]), any_native=int(r["scan"]), here_native=int(r["same"]),
                          any_points=int(r["scan_points"]), here_points=int(r["same_points"]))
            logged = selected["native"][i]
            require(values == logged and all(type(z) is int for z in logged.values()),
                    (w, k, code, side, pid, values, logged))
            used.append(values["any_native"])
            out.update({key + f"a{i+1}_" + col: count for col, count in values.items()})

    out["gap_m"] = abs(out["from7_label"] - out["from6_label"])
    out["lower_test"] = min(tests) if len(tests) == 2 else "NA"
    out["both_high"] = out["from7_hit"] * out["from6_hit"]
    out["witness"] = int(out["both_high"] and out["gap_m"] <= 4)
    out["disjoint"] = int(sum(used) == 0)
    out["clean"] = out["witness"] * out["disjoint"]
    require(out["witness"] <= out["joint_high"], "joint implication")
    return out


def aggregate(rows):
    tests = [r["lower_test"] for r in rows if r["lower_test"] != "NA"]
    joint = [r["joint"] for r in rows if r["joint"] is not None]
    result = dict(n=len(rows), both=len(tests), joint=len(joint), joint_max=max(joint, default="NA"),
                  med_lower_test=med(tests))
    for field in ("joint_high", "witness", "disjoint", "clean"):
        result[field] = sum(r[field] for r in rows)
    for side in ("from7", "from6"):
        prefix = side+"_"
        valid = [r for r in rows if r[prefix+"test"] != "NA"]
        x = dict(selected=len(rows), tested=len(valid), hit=sum(r[prefix+"hit"] for r in rows),
                 selected_median=med([r[prefix+"score"] for r in rows]),
                 test_median=med([r[prefix+"test"] for r in valid]),
                 drop_median=med([r[prefix+"score"] - r[prefix+"test"] for r in valid]))
        for p in ("here", "any"):
            x[p+"_reuse"] = sum(r[prefix+"a1_"+p+"_native"] + r[prefix+"a2_"+p+"_native"] > 0
                                for r in rows)
        for track in ("a1", "a2"):
            x[track] = {c: sum(r[prefix+track+"_"+c] for r in rows)
                        for c in ("n", "here_native", "any_native", "here_points", "any_points")}
        result[side] = x
    return result


def breakdown(rows):
    result = {k: sum(r[k] for r in rows) for k in ("from7_hit", "from6_hit", "both_high",
              "witness", "joint_high", "disjoint", "clean")}
    good = [r for r in rows if r["lower_test"] != "NA"]
    return dict(n=len(rows), test7=sum(r["from7_test"] != "NA" for r in rows),
                test6=sum(r["from6_test"] != "NA" for r in rows), valid=len(good),
                valid_disjoint=sum(r["disjoint"] for r in good),
                close=sum(r["gap_m"] <= 4 for r in rows),
                valid_close=sum(r["gap_m"] <= 4 for r in good),
                selected_high7=sum(r["from7_score"] >= .96 for r in rows),
                selected_high6=sum(r["from6_score"] >= .96 for r in rows),
                ties=sum(r["from7_ties"] > 1 or r["from6_ties"] > 1 for r in rows), **result)


def audit():
    reference = isolated(ARCHIVE, ARCHIVE_HASH, ["med", "overall"], median=median,
                         NA="NA", SIDE=SIDE)["overall"]
    registrations = json.loads((HERE.parents[1]/"protocols/E033.json").read_bytes())
    require(registrations["transforms"] == list(PAIR) and registrations["side"] == list(SIDE)
            and registrations["roles"]["evaluation"] == list(TRACKS)
            and registrations["widths_m"] == list(WIDTHS) and registrations["threshold"] == .96
            and registrations["contrast"] == .003 and registrations["max_gap_m"] == 4, "metadata")
    summary = dict(fixed_points=d4(), widths={})
    detail, by_method = [], []
    support = counts()
    grids = s.grids()
    for w in WIDTHS:
        rows = []
        margins = {}
        valid_masks = [0, 0, 0]
        wrong_joint = wrong_witness = 0
        for k, h in grids.items():
            panel = json.loads((s.PANELS/f"k{k+7:02d}_w{w:03d}.json").read_bytes())
            require((panel["width"], panel["k"], panel["n"]) == (w, k, len(h)), "panel")
            require(set(panel["pairs"]) == set(PAIR), "codes")
            a, b, c = (panel[z] for z in ("ok7", "ok6", "ok_both"))
            require(max(0, a+b-len(h)) <= c <= min(a, b) <= max(a, b) <= len(h), "intersection")
            valid_masks = [x+y for x, y in zip(valid_masks, [a, b, c])]
            block = {t: decision(w, k, t, panel, h, support) for t in PAIR}
            rows.extend(block.values())
            base = block.pop("I")
            wrong_joint += any(z["joint_high"] for z in block.values())
            wrong_witness += any(z["witness"] for z in block.values())
            control = [z["lower_test"] for z in block.values()]
            if base["lower_test"] != "NA" and "NA" not in control:
                margins[k] = base["lower_test"] - max(control)
        for code in PAIR:
            batch = [r for r in rows if r["pair"] == code]
            result = aggregate(batch)
            require(result == reference(batch), ("author overall", w, code))
            small = {key: v for key, v in result.items() if key not in ("from6", "from7")}
            for side in SIDE:
                for key, v in result["from"+str(side)].items():
                    if not isinstance(v, dict):
                        small[f"from{side}_{key}"] = v
            by_method.append(dict(width=w, pair=code, **small))
        summary["widths"][str(w)] = dict(
            ok7=valid_masks[0], ok6=valid_masks[1], ok_both=valid_masks[2],
            physical=breakdown([r for r in rows if r["pair"] == "I"]),
            controls=breakdown([r for r in rows if r["pair"] != "I"]), all=breakdown(rows),
            any_wrong_joint=wrong_joint, any_wrong_witness=wrong_witness,
            complete=len(margins), strict_wins=sum(x > 0 for x in margins.values()),
            median_margin=med(list(margins.values())), complete_margin=margins)
        detail.extend(rows)
    require(len(detail) == 480 and not support, "support ledger")
    summary.update(all=breakdown(detail), physical=breakdown([r for r in detail if r["pair"]=="I"]),
                   checks=dict(native_fields=9600, track_rows=1920, author_method_summaries=32,
                               index_permutations=16, author_phase_sha256=PHASE_HASH,
                               author_archive_sha256=ARCHIVE_HASH))
    return dict(zip(("check.json", "decisions.csv", "methods.csv"),
                    (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n",
                     s.text(detail), s.text(by_method))))


if __name__ == "__main__":
    for name, data in audit().items():
        path = HERE / name
        if sys.argv[1:] == ["--create"]:
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(data)
        require(path.read_text(encoding="utf-8") == data, name)
        print(name, hashlib.sha256(data.encode()).hexdigest())
