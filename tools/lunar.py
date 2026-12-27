"""Single CLI for the versioned experiment contracts."""
import argparse
import csv
import importlib.util
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "05_算法代码/src"
sys.path.insert(0, str(SRC))
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "2")

from lunargs.records import (RECORDS, EX, close_tree, compare_trials, config, read_json,
                             digest, verify_record as verify_standard_record, write_result)


# E039/E040 predate CLI integration. Their existing manifests and markdown
# protocols must remain byte-identical; neither has a protocols/E0xx.json.
PUBLIC = {
    "E039": ("6ac8e6db4a99dce480250b510cd66840c4eca9bf68388e60910dba333f1c39f6",
             "trials.csv", 930, "fe451688e70785cd9d42a6c5b75f0ad52bb95333"),
    "E040": ("8b1f31d0fef810c1d01406b6fe8e1af7a9d4abee49262be02dbe4b38b564fd4f",
             "windows.csv", 75, "baf7bedd5980e7253ac50ee9e49aa908ba991643"),
}


def verify_record(folder):
    folder = Path(folder)
    study = folder.name
    if study not in PUBLIC:
        return verify_standard_record(folder)
    expected, table, count, commit = PUBLIC[study]
    path = folder/"manifest.json"
    if folder != RECORDS/study or digest(path) != expected:
        raise ValueError(f"{study}: unexpected public manifest")
    manifest = read_json(path)
    # E039 also lists its panels as outputs, relative to the repository.
    for base, files in [(ROOT, manifest["inputs"]),
                        (ROOT if study == "E039" else folder, manifest["outputs"])]:
        for name, h in files.items():
            f = base/name
            if f.resolve() != f or digest(f) != h:
                raise ValueError(f"{study}: changed {name}")
    with (folder/table).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    field = "relation" if study == "E039" else "shift"
    if (len(rows) != count or {int(r["k"]) for r in rows} != set(range(-7, 8))
            or len({(r["k"], r[field]) for r in rows}) != count):
        raise ValueError(f"{study}: unexpected rows")
    return dict(id=study, kind="observation", revision=commit, rows=count)


def replay_public(study, target):
    """Run the pinned public algebra. Never import an acquisition module."""
    record = verify_record(RECORDS/study)
    local = ROOT/"local"
    if (not target.is_relative_to(local) or target == local or
            any(target.is_relative_to(local/d) for d in
                ("worktrees", "observations", "external", "thesis", "05_私人记录"))):
        raise ValueError("use a dedicated local scratch directory")
    here = EX/"replication"/study
    # E039 imports its sibling core by bare name; isolate it across CLI calls.
    previous = sys.modules.pop("core", None)
    sys.path.insert(0, str(here))
    try:
        ns = runpy.run_path(str(here/"replay.py"), run_name="__main__")
        # E039 keeps its rebuilt products, E040 retains the parsed rows.
        built = ns["products"] if study == "E039" else ns["products"](ns["rows"])
    finally:
        sys.path.pop(0)
        sys.modules.pop("core", None)
        if previous is not None:
            sys.modules["core"] = previous
    source = RECORDS/study
    files = {p.name:b for p, b in built.items() if p.parent == source}
    if study == "E040":
        files["trials.csv"] = files["windows.csv"]  # CLI alias in scratch only
    target.mkdir(parents=True, exist_ok=True)
    for p in target.iterdir():
        if (p.name not in files or p.is_symlink() or not p.is_file()
                or p.stat().st_nlink != 1 or p.read_bytes() != files[p.name]):
            raise ValueError("expected empty or identical scratch output")
    for name, body in files.items():
        p = target/name
        if not p.exists():
            with p.open("xb") as f:
                f.write(body)
        if p.read_bytes() != body:
            raise ValueError(f"{study}: output differs")
    close_tree(read_json(source/"summary.json"), read_json(target/"summary.json"), atol=0, rtol=0)
    compare_trials(source/PUBLIC[study][1], target/"trials.csv", atol=0, rtol=0)
    print(study, record["rows"], "records, 15 windows", target)
    print("summary and rows verified")
    return 0


def read_plan():
    import yaml
    return yaml.safe_load((ROOT / "PROJECT.yaml").read_text(encoding="utf8"))


def doctor():
    from importlib.metadata import version
    print(platform.system(), platform.machine(), platform.python_version())
    for name in ["numpy", "scipy", "PyYAML", "pytest", "torch", "rasterio", "spiceypy"]:
        try:
            val = version(name)
        except importlib.metadata.PackageNotFoundError:
            val = "unavailable"
        print(f"{name:14s} {val}")
    if importlib.util.find_spec("torch"):
        import torch
        print("CUDA", torch.version.cuda, "ready", torch.cuda.is_available())
        if torch.cuda.is_available():
            print(torch.cuda.get_device_name(0), "free MiB", torch.cuda.mem_get_info()[0]//2**20)
    return 0


def validate_tasks(project):
    tasks = project["tasks"]
    owners = project.get("owners", [])
    if (not owners or len(set(owners)) != len(owners) or
            not all(isinstance(x, str) and re.fullmatch("[0-9]{2}", x) for x in owners)):
        raise ValueError("a unique list of two-digit owner IDs is required")
    ids = {x["id"] for x in tasks}
    if not tasks or len(ids) != len(tasks):
        raise ValueError("task IDs must be unique and nonempty")
    done = {x["id"] for x in tasks if x["state"] == "verified"}
    graph = {}
    for t in tasks:
        title = t["id"]
        if not re.fullmatch(r"(?:T[0-9]{2,}|E[0-9]{3})", title):
            raise ValueError(f"{title}: unexpected id")
        if t["owner"] not in owners:
            raise ValueError(f"{title}: unknown owner")
        folder = (ROOT/t["scope"]).resolve()
        if not folder.is_relative_to(ROOT) or not folder.is_dir():
            raise ValueError(f"{title}: invalid task scope")
        if t["state"] not in {"planned","active","review","verified","blocked"}:
            raise ValueError(f"{title}: unknown state")
        if not set(t["depends"]) <= ids:
            raise ValueError(f"{title}: unknown dependency")
        if title in done:
            if not set(t["depends"]) <= done:
                raise ValueError(f"{title}: unverified dependencies")
            if not t.get("evidence") or not (ROOT/t["evidence"]).is_file():
                raise ValueError(f"{title}: missing evidence")
            if t["check"] == "reproduce":
                verify_record(RECORDS/title)
        graph[title] = set(t["depends"])
    while graph:
        ready = {k for k,v in graph.items() if not v}
        if not ready:
            raise ValueError(f"task dependency cycle: {sorted(graph)}")
        graph = {k:v-ready for k,v in graph.items() if k not in ready}


def check_claims():
    for p in sorted((EX/"claims").glob("*.json")):
        c = read_json(p)
        if p.stem != c["id"] or not c.get("limitations") or not c.get("checks"):
            raise ValueError(f"incomplete claim {p.stem}")
        for check in c["checks"]:
            path = RECORDS/check["run"]
            rec = verify_record(path)
            if rec["kind"] != c["kind"]:
                raise ValueError(f"{p.stem}: scope mismatch")
            val = read_json(path/"summary.json")
            for part in check["path"]:
                val = val[part]
            close_tree(val, check["value"], atol=check.get("atol", 1e-9), ref=p.stem)


def check(light=False):
    validate_tasks(read_plan())
    for p in sorted((EX/"protocols").glob("E[0-9][0-9][0-9].json")):
        config(p.stem)
    for p in sorted(RECORDS.glob("E[0-9][0-9][0-9]")):
        verify_record(p)
    check_claims()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    args = [sys.executable, "-m", "pytest", "-q", str(SRC.parent/"tests")]
    if light:
        # The lightweight job must be runnable without PyTorch or CUDA.
        args.extend(["--ignore-glob=*test_splat*.py", "--ignore-glob=*test_pyramid*.py"])
    return subprocess.run(args, cwd=ROOT, env=env).returncode


def experiment(args):
    if args.id in PUBLIC:
        dest = ROOT/args.out if args.out else ROOT/"local/04_训练输出"/args.id
        return replay_public(args.id, dest.resolve())
    cfg = config(args.id)
    target = ((ROOT / args.out) if args.out else (ROOT / "local/04_训练输出"/args.id)).resolve()
    if not target.is_relative_to((ROOT / "local").resolve()) or target in [
            (ROOT/"local").resolve(), (ROOT/"local/thesis").resolve()] or target.is_relative_to(
            (ROOT/"local/worktrees").resolve()) or target.is_relative_to((ROOT/"local/thesis").resolve()):
        raise ValueError("run to local/ first, then review evidence before publication")
    if args.id == "E000":
        from lunargs.oracle import run
        rows, stats = run(cfg)
        write_result(cfg, rows, stats, target, ["oracle.py","scene.py"])
    elif args.id == "E001":
        from lunargs.evaluate import run
        rows, stats = run(cfg, target)
    elif args.id == "E002":
        from lunargs.apollo import run
        rows, stats = run(cfg, target)
    elif args.id == "E003":
        from lunargs.score_challenge import run
        rows, stats = run(cfg, target)
    elif args.id == "E004":
        from lunargs.score_field import run
        rows, stats = run(cfg, target)
    elif args.id == "E005":
        from lunargs.preflight import run
        rows, stats = run(cfg, target)
    elif args.id == "E006":
        from lunargs.score_cohort import run
        rows, stats = run(cfg, target)
    elif args.id == "E007":
        sys.path.insert(0, str(SRC.parent/"external"))
        from score_track import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E008":
        sys.path.insert(0, str(SRC.parent/"laser_pairs"))
        from score_public import replay
        rows, stats = replay(cfg, target)
    elif args.id in ("E009", "E010"):
        sys.path.insert(0, str(EX/"replication"))
        from paired_archive import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E014":
        sys.path.insert(0, str(EX/"replication/E014"))
        from archive14 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E035":
        sys.path.insert(0, str(EX/"replication/E035"))
        from archive35 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E036":
        sys.path.insert(0, str(EX/"replication/E036"))
        from archive36 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E037":
        sys.path.insert(0, str(EX/"replication/E037"))
        from archive37 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E038":
        sys.path.insert(0, str(EX/"replication/E038"))
        from archive38 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E034":
        sys.path.insert(0, str(EX/"replication/E034"))
        from archive34 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E033":
        sys.path.insert(0, str(EX/"replication/E033"))
        from archive33 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E032":
        sys.path.insert(0, str(EX/"replication/E032"))
        from archive32 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E030":
        sys.path.insert(0, str(EX/"replication/E030"))
        from archive30 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E029":
        sys.path.insert(0, str(EX/"replication/E029"))
        from archive29 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E027":
        sys.path.insert(0, str(EX/"replication/E027"))
        from archive27 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E026":
        sys.path.insert(0, str(EX/"replication/E026"))
        from archive26 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E025":
        sys.path.insert(0, str(EX/"replication/E025"))
        from archive25 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E024":
        sys.path.insert(0, str(EX/"replication/E024"))
        from archive24 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E022":
        sys.path.insert(0, str(EX/"replication/E022"))
        from archive22 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E021":
        sys.path.insert(0, str(EX/"replication/E021"))
        from archive21 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E019":
        sys.path.insert(0, str(EX/"replication/E019"))
        from archive19 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E018":
        sys.path.insert(0, str(EX/"replication/E018"))
        from archive18 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E017":
        sys.path.insert(0, str(EX/"replication/E017"))
        from archive17 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E016":
        sys.path.insert(0, str(EX/"replication/E016"))
        from archive16 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E011":
        sys.path.insert(0, str(EX/"replication/E011"))
        from archive11 import replay
        rows, stats = replay(cfg, target)
    else:
        raise ValueError(f"no runner for {args.id}")
    print(args.id, len(rows), "records", target)
    if args.command == "reproduce":
        source = RECORDS / args.id
        verify_record(source)
        tol = dict(atol=1.e-9,rtol=1.e-7) if args.id=="E000" else dict(atol=2.e-5,rtol=1.e-5)
        close_tree(read_json(source/"summary.json"), stats, **tol)
        compare_trials(source/"trials.csv",target/"trials.csv",**tol)
        print("summary and rows verified")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ["doctor","resume","report"]:
        commands.add_parser(cmd)
    commands.add_parser("check").add_argument("--light",action="store_true")
    for cmd in ["run","reproduce"]:
        item = commands.add_parser(cmd)
        item.add_argument("id")
        item.add_argument("--out", help="separate output directory")
    args = parser.parse_args()
    if args.command == "doctor":
        return doctor()
    if args.command == "check":
        return check(args.light)
    if args.command == "resume":
        project = read_plan()
        validate_tasks(project)
        print(project["question"])
        for t in project["tasks"]:
            if t["state"] != "verified":
                print(t["id"], t["owner"], t["state"], t["scope"], t.get("next",t["check"]))
        return 0
    if args.command == "report":
        check_claims()
        for p in sorted(RECORDS.glob("E[0-9][0-9][0-9]")):
            obj = verify_record(p)
            print(obj["id"], obj["kind"], obj["rows"], obj["revision"][:10])
        for p in sorted((EX/"claims").glob("*.json")):
            claim = read_json(p)
            print(p.stem, claim["statement"], claim["limitations"])
        return 0
    return experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
