"""Auditable experiment records. All public paths are repository relative."""
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
import scipy


ROOT = Path(__file__).resolve().parents[3]
EX = ROOT / "06_实验与结果"
RECORDS = EX / "records"
PROTOCOLS = EX / "protocols"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encode(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)+"\n"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encode(obj), encoding="utf-8", newline="\n")


def write_csv(path, rows):
    if not rows:
        raise ValueError("empty experiment")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            if set(r) != set(rows[0]):
                raise ValueError("row field mismatch")
            writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                             for k, v in r.items()})


def check_roles(roles):
    """Use source observation IDs (also inherited by derived products)."""
    if not isinstance(roles, dict) or not roles.get("evaluation"):
        raise ValueError("nonempty evaluation split required")
    seen = {}
    for role, ids in roles.items():
        if role not in {"evaluation", "development", "training", "control", "tuning"}:
            raise ValueError(f"unknown role {role}")
        if not isinstance(ids, list):
            raise ValueError("each role requires a list")
        for key in ids:
            if not isinstance(key, str) or key.strip() != key or not key:
                raise ValueError("invalid identifier")
            k = key.casefold()
            if k.startswith("texture") and not re.fullmatch(r"texture-(?:0|[1-9][0-9]*)",key):
                raise ValueError(f"noncanonical synthetic seed {key!r}")
            if k in seen:
                raise ValueError(f"repeated source {key}: {seen[k]} / {role}")
            seen[k] = role


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, text=True,
                          encoding="utf-8", capture_output=True).stdout.strip()


def config(experiment):
    if len(experiment) != 4 or not experiment.startswith("E") or not experiment[1:].isdigit():
        raise ValueError("expected E and three digits")
    cfg = read_json(PROTOCOLS / f"{experiment}.json")
    if cfg.get("id") != experiment or cfg.get("kind") not in ("simulation", "observation"):
        raise ValueError("protocol ID or kind mismatch")
    check_roles(cfg["roles"])
    if cfg["kind"] == "simulation":
        for ids in cfg["roles"].values():
            if any(not re.fullmatch(r"texture-(?:0|[1-9][0-9]*)",s) for s in ids):
                raise ValueError("synthetic textures require canonical IDs")
        for key, scale in (("diameter_m",100), ("half_angles_deg",1000)):
            if key in cfg:
                values = cfg[key]
                if not values or len({int(round(x*scale)) for x in values}) != len(values):
                    raise ValueError("duplicate random stream keys: "+key)
    return cfg


def write_result(cfg, rows, summary, out, modules, *, extra=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"trials.csv", rows)
    write_json(out/"summary.json", summary)
    files = [PROTOCOLS/(cfg["id"]+".json"), *[Path(__file__).parent/f for f in modules]]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    try:
        revision = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--", *hashes.keys()))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    evidence = dict(id=cfg["id"], kind=cfg["kind"], schema=1, revision=revision,
                    dirty_inputs=dirty, inputs=hashes, rows=len(rows),
                    environment=dict(python=platform.python_version(), numpy=np.__version__,
                                     scipy=scipy.__version__, os=platform.system()),
                    outputs={n:digest(out/n) for n in ["trials.csv","summary.json"]})
    if extra:
        evidence["run"] = extra
    write_json(out/"manifest.json", evidence)


def verify_record(folder):
    path = Path(folder)
    record = read_json(path/"manifest.json")
    if path.name in ("E003","E006") and (record.get("run",{}).get("split") != "evaluation" or
            read_json(path/"summary.json").get("split") != "evaluation"):
        raise ValueError("development data must not enter the evaluation record")
    if record["id"] != path.name or record["kind"] != config(path.name)["kind"]:
        raise ValueError(f"{path.name}: inconsistent evidence")
    if not record["inputs"] or set(record["outputs"]) != {"summary.json", "trials.csv"}:
        raise ValueError(f"{path.name}: missing evidence")
    if record.get("dirty_inputs") is not False or not record.get("revision"):
        raise ValueError("release requires committed input code")
    for base, group in [(ROOT, record["inputs"]), (path, record["outputs"])]:
        for rel, signature in group.items():
            target = (base / rel).resolve()
            if not target.is_relative_to(base.resolve()) or digest(target) != signature:
                raise ValueError(f"{path.name}: changed {rel}, revalidate")
    with (path/"trials.csv").open(encoding="utf-8", newline="") as f:
        if sum(1 for _ in csv.DictReader(f)) != record["rows"] or record["rows"] < 1:
            raise ValueError(f"{path.name}: unexpected row count")
    return record


def close_tree(a, b, atol=1.e-9, rtol=1.e-7, ref="root"):
    """Compare JSON summaries without relying on JSON formatting."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for key in a:
            close_tree(a[key], b[key], atol, rtol, f"{ref}/{key}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for idx, (v, w) in enumerate(zip(a, b)):
            close_tree(v, w, atol, rtol, f"{ref}/{idx}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        tail = ref.endswith(("/median_error","/median_lower_bound_m","/optimal_error","/mae_floor_m"))
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=0 if tail else atol):
            raise ValueError(f"{ref}: {a!r} != {b!r}")
    elif a != b:
        raise ValueError(f"{ref}: mismatch")


def compare_trials(ref, new, *, atol=1.e-9, rtol=1.e-7):
    """Strict row keys and order, never give a zero probability a free pass."""
    with Path(ref).open(encoding="utf8",newline="") as src, Path(new).open(encoding="utf8",newline="") as dst:
        original=list(csv.DictReader(src))
        observed=list(csv.DictReader(dst))
    if not original or len(original)!=len(observed):
        raise ValueError("trial count")
    ids={"seed","diameter_m","half_angle_deg","texture","views","method","kind","init","case","id"}
    for i,(a,b) in enumerate(zip(original,observed)):
        if set(a)!=set(b) or None in a:
            raise ValueError("trial schema")
        for k,s in a.items():
            if s==b[k]:
                continue
            if k in ids or not s or not b[k]:
                raise ValueError(f"row {i}: {k}")
            close_tree(float(s),float(b[k]),atol,rtol,f"trial/{i}/{k}")
