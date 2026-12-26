"""E027 披露后核账。只取固定提交的实施约定和逐景基础数值。"""
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SHA = "5dfc1f9db5a9d9289b48706543bff64951d333d9"
SPEC = "protocols/E027_实施.md"
DATA = "replication/E027/tables/scenes_01.csv"
FAMILIES = ("smooth", "crater", "rim", "rough")
REGIMES = ("nominal", "middle", "stress")
METHODS = ("plane", "full", "signed", "strict")
GROUPS = range(64)
BASE = ("h", "d", "inner_h", "inner_d", "a", "b", "c")
TARGETS = ("h", "d", "B", "amp")
BOUNDS = ("lb_h", "lb_d", "B_gain_lb_m", "amp_gain_lb_m")
TOL = 1e-10
MM = 0.001


def blob(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{SHA}:06_实验与结果/{name}"], cwd=HERE
    )


def require(ok, key):
    if not ok:
        raise ValueError(key)


def read(data):
    rows = {}
    for src in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        key = (int(src["group"]), src["family"], src["regime"], src["method"])
        require(key not in rows and src["case"], key)
        # 投票前丢弃原作者的所有派生增益、标记和缺口。
        r = {k: src[k] for k in ("case", "family", "regime", "method", "why")}
        r["group"] = key[0]
        r.update({k: float(src[k]) for k in BASE})
        r["lb"] = tuple(float(src[k]) if src[k] else None for k in BOUNDS)
        require(all(math.isfinite(x) for x in (*[r[k] for k in BASE], *r["lb"])
                    if x is not None), key)
        require(all(r[k] >= 0 for k in BASE if k != "b"), key)
        require(src["action"] in (("",) if key[-1] == "plane" else ("0", "1")), key)
        r["action"] = {"": None, "0": False, "1": True}[src["action"]]
        r["p"] = (r["b"] - r["a"]) ** 2
        r["l"] = r["p"] + r["c"] ** 2
        rows[key] = r
    require(set(rows) == set(itertools.product(GROUPS, FAMILIES, REGIMES, METHODS)), "panel")
    require(len({r["case"] for r in rows.values()}) == 768, "case IDs")
    for (*idx, method), r in rows.items():
        calc(r, rows[(*idx, "plane")], method)
    return list(rows.values())


def calc(r, p, method):
    require(r["case"] == p["case"] and r["a"] == p["a"], r["case"])
    same_values = all(p[k] == r[k] for k in BASE)
    stop = r["action"] is False
    require((r["action"] is True) != same_values, r["case"])
    require(r["why"] in (("risk", "gap") if stop else
                         ("",) if method == "plane" else ("moved",)), r["case"])
    r["stop"] = stop
    r["primary"] = r["family"] != "smooth" and r["regime"] != "nominal"
    gains = (p["h"] - r["h"], p["d"] - r["d"], r["b"] - p["b"],
             abs(p["b"] - p["a"]) - abs(r["b"] - r["a"]))
    r["gains"] = gains
    for k, gain, lb in zip(TARGETS, gains, r["lb"]):
        r[k+"_down"] = gain < -TOL
        r[k+"_gap"] = None if lb is None else gain < lb - TOL
        if stop and lb is not None:
            require(lb == 0, (r["case"], k))
    r["fail"] = any(lb is None or val < -TOL or val < lb - TOL
                    for val, lb in zip(gains, r["lb"]))
    for i in (2, 3):
        val = r["lb"][i]
        r[TARGETS[i]+"_mm"] = val is not None and val >= MM

    def improves(k):
        delta = p[k] - r[k]
        return delta >= 0.01 * p[k] and delta > 1e-8

    r["whole"] = improves("h") and improves("d")
    r["inner"] = improves("inner_h") and improves("inner_d")
    r["morph"] = improves("p") and improves("l")
    r["central"] = r["whole"] and r["inner"]
    r["shape"] = r["whole"] and r["morph"]
    r["same"] = r["central"] and r["shape"]
    r["p_up"] = r["p"] > p["p"] + TOL
    r["l_up"] = r["l"] > p["l"] + TOL
    # E027 仅回指旧定义。此处显式列出可观察的衰减口径，后续核对逐景标签。
    r["atten"] = (r["whole"] and r["family"] != "smooth" and
                  0 < r["b"] < p["b"] - TOL and p["b"] < p["a"])


def summarize(rows):
    s = {"n": len(rows), "move": sum(x["action"] is True for x in rows),
         "stop": sum(x["stop"] for x in rows),
         "na": sum(x["action"] is None for x in rows)}
    for why in ("risk", "gap"):
        s[why] = sum(x["why"] == why for x in rows)
    for k in ("whole", "inner", "morph", "central", "shape", "same", "p_up", "l_up", "atten"):
        s[k] = sum(x[k] for x in rows)
    for i, k in enumerate(TARGETS):
        s[k+"_down"] = sum(x[k+"_down"] for x in rows)
        s[k+"_missing"] = sum(x["lb"][i] is None for x in rows)
        s[k+"_zero_stop"] = sum(x["stop"] and x["lb"][i] == 0 for x in rows)
        s[k+"_gap"] = sum(x[k+"_gap"] is True for x in rows)
        if i >= 2:
            s[k+"_mm"] = sum(x[k+"_mm"] for x in rows)
            s[k+"_mm_whole"] = sum(x[k+"_mm"] and x["whole"] for x in rows)
            s[k+"_actual_mm_whole"] = sum(x["gains"][i] >= MM and x["whole"] for x in rows)
    return s


def ballot(group, panel):
    stress = [x for x in panel if x["method"] == "strict" and x["regime"] == "stress"]
    primary = [x for x in panel if x["primary"]]
    require(len(stress) == 4 and len(primary) == 24, group)
    v = {"group": group, "H1_fail": int(any(x["fail"] for x in stress))}
    for m in METHODS[1:]:
        rows = [x for x in primary if x["method"] == m]
        v[m+"_whole"] = sum(x["whole"] for x in rows)
        v[m+"_joint"] = int(any(x["same"] for x in rows))
        v[m+"_B"] = int(any(x["whole"] and x["B_mm"] for x in rows))
    strict = [x for x in primary if x["method"] == "strict"]
    v["H2"] = int(any(x["whole"] and x["amp_mm"] for x in strict))
    v["H3"] = int(v["strict_whole"] >= 2)
    v["H4"] = v["strict_joint"] - v["full_joint"]
    v["H5"] = v["signed_B"] - v["strict_B"]
    v["wrong_H2_actual"] = int(any(x["whole"] and x["gains"][3] >= MM for x in strict))
    v["wrong_H2_nominal"] = int(any(x["whole"] and x["amp_mm"] and x["method"] == "strict"
                                    for x in panel))
    return v


def paired(votes, tag, first, other):
    return {"first": sum(v[first] for v in votes), "other": sum(v[other] for v in votes),
            "new": sum(v[tag] == 1 for v in votes), "lost": sum(v[tag] == -1 for v in votes),
            "both": sum(v[first] == v[other] == 1 for v in votes),
            "neither": sum(v[first] == v[other] == 0 for v in votes),
            "net": sum(v[tag] for v in votes)}


def recount():
    data = blob(DATA)
    rows = read(data)
    votes = [ballot(g, [x for x in rows if x["group"] == g]) for g in GROUPS]
    counts = {k: sum(v[k] for v in votes) for k in
              ("H1_fail", "H2", "H3", "wrong_H2_actual", "wrong_H2_nominal")}
    counts["H4"] = paired(votes, "H4", "strict_joint", "full_joint")
    counts["H5"] = paired(votes, "H5", "signed_B", "strict_B")
    if counts["H1_fail"] == 0:
        counts["upper_95"] = 1 - 0.05 ** (1 / len(votes))
    counts["passed"] = [counts["H1_fail"] == 0, counts["H2"] >= 16, counts["H3"] >= 32,
                        counts["H4"]["net"] >= 8, counts["H5"]["net"] >= 8]
    info = {"source": SHA, "sha256": {k: hashlib.sha256(b).hexdigest()
                                     for k, b in ((SPEC, blob(SPEC)), (DATA, data))},
            "counts": counts}
    tables = []
    for m in METHODS:
        group = [x for x in rows if x["method"] == m]
        for scope, selected in [("all", group), ("six", [x for x in group if x["primary"]]),
                                ("pressure", [x for x in group if x["regime"] == "stress"])]:
            tables.append(dict(method=m, scope=scope, **summarize(selected)))
        for f, r in itertools.product(FAMILIES, REGIMES):
            pick = [x for x in group if x["family"] == f and x["regime"] == r]
            tables.append(dict(method=m, scope=f+"_"+r, **summarize(pick)))
    return rows, votes, info, tables


def table(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


def report(name, value):
    file = HERE / name
    if sys.argv[1:] == ["--write"]:
        file.write_text(value, encoding="utf-8", newline="\n")
    else:
        require(file.read_text(encoding="utf-8") == value, name)


if __name__ == "__main__":
    rows, votes, info, tables = recount()
    report("groups.csv", table(votes))
    report("coverage.csv", table(tables))
    report("recount.json", json.dumps(info, indent=2, ensure_ascii=False)+"\n")
    print(info)
