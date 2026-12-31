"""E074 汇总表回放。仅 Python 标准库，不访问相机、参考或训练输出。"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT/"06_实验与结果"
REV = EXP/"reviews"
HOME = EXP/"records/E074"
BASE = ("zer", "depth", "zero", "ablation")
EXTRA = ("photo", "photo_zero", "photo_simple", "original", "legacy")
METHODS = ("field", *BASE, *EXTRA)
DIRECTIONS = ("x4", "y4", "x1", "y1", "diag1", "anti1")
ID = ("kind", "method", "band", "scope", "part")
EPS = 1.e-8


def need(cond, key):
    if not cond:
        raise ValueError(key)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def doc(p):
    return json.loads(p.read_bytes())


def binary(x):
    return (json.dumps(x, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n").encode()


def table(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, [*ID, *sorted(set().union(*(r.keys() for r in rows))-set(ID))],
                       lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def parse(blob):
    def num(x):
        v = float(x) if any(i in x for i in ".eE") else int(x)
        need(math.isfinite(v), "finite")
        return v
    return [{k: v if k in ID else num(v) for k, v in r.items() if v != ""}
            for r in csv.DictReader(io.StringIO(blob.decode()))]


def summary(rows):
    index = {tuple(row[k] for k in ID): row for row in rows}
    need(len(rows) == len(index), "duplicate keys")

    def get(method, scope, kind="score", part="all", band="pooled"):
        return index[kind, method, band, scope, part]

    def report(row, fields):
        return {k: row.get(k) for k in fields.split()}

    def total(method, scope):
        return report(get(method, scope), "n answered missing fail gt1_answered capped_mm "
                      "complete_mae_mm conditional_mae_mm fine_hits near_gt1m far_gt1m")

    for key, r in index.items():
        kind, name, band, group, part = key
        n = r["n"]
        if kind in ("score", "split"):
            need(0 <= r["gt1_answered"] <= r["answered"] <= n
                 and r["answered"]+r["missing"] == n
                 and r["gt1_answered"]+r["missing"] == r["fail"], "point accounting")
            need(("complete_mae_mm" in r) == (r["missing"] == 0 and n > 0), "conditional")
            if n:
                need(0 <= r["capped_mm"] <= 1000+EPS, "cap")
            if kind == "score" and band == "pooled":
                a, b = (get(name, group, band=t) for t in ("480", "672"))
                for k in ("n", "answered", "missing", "fail"):
                    need(a[k]+b[k] == r[k], "bands")
                need(abs(sum(j["n"]*j.get("capped_mm", 0.) for j in (a, b))
                         - n*r.get("capped_mm", 0.)) < 1e-4, "band weighted")
        if kind in ("pair", "cut"):
            need(r["both"]+r["added"]+r["lost"]+r["neither"] == n
                 and r["better"]+r["worse"]+r["tie"] == n
                 and r["raw_better"]+r["raw_worse"]+r["raw_tie"] == r["both"], "pair")
            if n:
                need(abs(r["gain_mm"]-sum(r[k] for k in
                         ("paired_gain_mm", "added_gain_mm", "lost_gain_mm"))) < EPS, "gain")
    for name in METHODS:
        need(tuple(get(name, k)["n"] for k in ("main", "fine", "edge_fine"))
             == (75660, 50703, 47778), "denominators")
        for band in ("pooled", "480", "672"):
            a = get(name, "relief", band=band)
            each = [get(name, "h_"+k, band=band) for k in DIRECTIONS]
            for k in ("n", "missing", "fail", "answered"):
                need(a[k] == sum(b[k] for b in each), "pooled stencils")
            need(abs(a["n"]*a["capped_mm"]-sum(b["n"]*b["capped_mm"] for b in each))
                 < 1e-4, "weighted stencils")
        for group in ("tt", "main", "fine", "edge_fine", "relief"):
            a = get(name, group)
            b = [get(name, group, "split", label) for label in ("crop_yes", "crop_no")]
            need(all(a[k] == sum(e[k] for e in b) for k in ("n", "missing", "fail")), "crop")
    # 与 R359.compare 独立的表上重建。只在无已知参考硬界的 E074 使用。
    a = get("field", "main")
    gates = {"main_complete": "complete_mae_mm" in a}
    for name in BASE:
        t = get(name, "tt", "pair")
        gates[name+"/new_holes"] = t["lost"] == 0
        gates[name+"/unsafe_fill"] = t["new_gt1m"] == 0
        for g in ("tt", "main", "fine", "x4f"):
            k = "edge_fine" if g == "x4f" else g
            c, o = get("field", k), get(name, k)
            gates[name+"/"+g] = (c["fail"] <= o["fail"] and
                                 c["capped_mm"] <= o["capped_mm"]+EPS)
        gates[name+"/kept"] = get("field", "fine")["fine_hits"] >= get(name, "fine")["fine_hits"]
        x, y = (get(v, "main").get("complete_mae_mm") for v in ("field", name))
        gates[name+"/full"] = x is not None and (y is None or x <= y+EPS)
        x, y = (get(v, "tt").get("complete_mae_mm") for v in ("field", name))
        gates[name+"/full_tt"] = y is None or (x is not None and x <= y+EPS)
    for name in ("flat", *BASE):
        r = get(name, "relief", "pair")
        gates[name+"/contrast"] = r["gain_mm"] > EPS
        gates[name+"/paired"] = r["paired_gain_mm"] > EPS
    failed = [k for k, v in gates.items() if not v]
    screen = "fail" if failed else "nominal_only"
    old, new = (get(v, "edge_fine").get("complete_mae_mm") for v in ("legacy", "field"))
    fine = get("field", "fine")
    kept = dict(old_fine_mean=bool(fine["mean_protected"]),
                old_x4f=old is not None and new is not None and new <= old+EPS,
                old_fine_all=fine["fine_hits"] == fine["n"])
    cases = {name: {scope: total(name, scope)
                    for scope in ("main", "tt", "fine", "outside", "edge_fine", "relief")}
             for name in METHODS}
    fields = ("n both added lost neither better worse tie raw_better raw_worse raw_tie "
              "gain_mm paired_gain_mm added_gain_mm lost_gain_mm fixed_gt1m introduced_gt1m")
    pairs = {name: {k: report(get(name, k, "pair"), fields)
                    for k in ("main", "tt", "fine", "edge_fine", "relief")}
             for name in (*BASE, *EXTRA)}
    pairs["flat"] = {"relief": report(get("flat", "relief", "pair"), fields)}
    for name, sub in pairs.items():
        for k, p in sub.items():
            need(p["n"] == cases["field"][k]["n"], "paired n")
            if name != "flat":
                need(abs(p["gain_mm"]-cases[name][k]["capped_mm"]
                         + cases["field"][k]["capped_mm"]) < EPS, "paired means")
    for group in ("main", "tt", "fine"):
        for prefix in ("slot_", "reset_", "origin_"):
            parts = [v for (k, m, b, g, s), v in index.items()
                     if k == "cut" and g == group and s.startswith(prefix)]
            row = get("ablation", group, "pair")
            for stat in ("n", "better", "worse", "tie"):
                need(sum(q[stat] for q in parts) == row[stat], "partition "+prefix)
    legacy = {name: report(get(name, "closure", "check"), "n max_abs_mm delta_count")
              for name in ("legacy", "zer")}
    return dict(id="E074", split="development", selection_screen=screen, screen=screen,
                bound_m=None, unresolved=None, failed=failed, gates=gates, preservation=kept,
                cases=cases, field_vs=pairs, closure=legacy)


def replay(target):
    meta = doc(HOME/"manifest.json")
    need(meta["id"] == "E074" and set(meta["outputs"]) == {"trials.csv", "summary.json"},
         "record")
    for parent, key in ((ROOT, "inputs"), (HOME, "outputs")):
        for k, h in meta[key].items():
            need(not Path(k).is_absolute() and ".." not in Path(k).parts and
                 "local" not in Path(k).parts and digest(parent/k) == h, "changed "+k)
    csv_data = (HOME/"trials.csv").read_bytes()
    rows = parse(csv_data)
    need(len(rows) == meta["rows"], "row count")
    out = binary(summary(rows))
    need(out == (HOME/"summary.json").read_bytes(), "replay result")
    target.mkdir(parents=True, exist_ok=False)
    (target/"trials.csv").write_bytes(csv_data)
    (target/"summary.json").write_bytes(out)


def archive(rows, verdict):
    """提交程序之后才运行。已有清单不可替换。"""
    paths = [HOME/n for n in ("trials.csv", "summary.json", "manifest.json")]
    need(not any(p.exists() for p in paths), "existing record")
    csv_data = table(rows)
    out = summary(parse(csv_data))
    for k in ("failed", "selection_screen", "screen", "preservation", "unresolved"):
        need(out[k] == verdict[k], "R359 "+k)
    lock = doc(HOME/"predictions.json")
    chain = lock["config"]["code"].copy()
    files = [Path(__file__).resolve(), HOME/"predictions.json", EXP/"records/E073/trials.csv",
             EXP/"records/E073/manifest.json", REV/"R364/audit.json", REV/"R364/replay.json",
             REV/"R359/score359.py", REV/"R333/score333.py", REV/"R333/geometry333.py"]
    files.extend(REV/"R278"/p for p in ("reader1.json", "reader2.json", "terrain278.py"))
    files.extend(REV/"R365"/p for p in ("PLAN.md", "PREFLIGHT.md", "preflight.json",
                 "verify365.py", "score365.py", "test365.py", "REGISTER.md"))
    for path in files:
        chain[path.relative_to(ROOT).as_posix()] = digest(path)
    need(all(digest(ROOT/k) == v for k, v in chain.items()), "source")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()
    need(not git("status", "--porcelain", "--", *chain), "uncommitted input")
    data = [csv_data, binary(out)]
    meta = dict(schema=1, id="E074", kind="observation", revision=git("rev-parse", "HEAD"),
                dirty_inputs=False, inputs=chain, rows=len(rows), run=dict(split="development",
                registration="899f90c1", implementation="d8a8b2ef", frozen="afa63c3e",
                photo_lock="192f7126", assessment="R359/R365", scope="T11_A_30"),
                outputs={p.name: hashlib.sha256(blob).hexdigest() for p, blob in zip(paths, data)})
    for p, blob in zip(paths, [*data, binary(meta)], strict=True):
        with p.open("xb") as f:
            f.write(blob)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "replay":
        raise SystemExit("archive74.py replay NEW_DIR")
    replay(Path(sys.argv[2]))
    print("E074 public table replay OK")
