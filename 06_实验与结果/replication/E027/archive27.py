"""Public, post-disclosure E027 archive. Never opens the original run or held seed."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT/"05_算法代码/src")]
import custody27 as owner
from lunargs import records
from tabular import check, put, restore

TABLES = {"scenes.csv": 3072, "weights.csv": 2304}
STANDARD = {"trials.csv", "summary.json"}
SCORES = set(TABLES) | STANDARD | {"receipt.json"}


def nameplate():
    """A retrospective split index. The original criteria live in the frozen plan."""
    seed = bytes.fromhex(records.read_json(HERE/"reveal.json")["master"])
    check(len(seed) == 32 and seed != owner.DEV, "evaluation seed")
    roles = {"development": [owner.stream_id(owner.DEV, i) for i in range(4)],
             "evaluation": [owner.stream_id(seed, i) for i in range(64)]}
    records.check_roles(roles)
    for exp in ("E025", "E026"):
        previous = records.config(exp)["roles"]
        check(previous["development"] == roles["development"] and
              not set(previous["evaluation"]).intersection(roles["evaluation"]), "stream reuse "+exp)
    return dict(id="E027", kind="simulation", version=1, groups=64, scenes=768,
                unit="paired group", methods=list(owner.METHODS), roles=roles,
                registration="06_实验与结果/protocols/E027_实施.md",
                record_type="retrospective index of precommitted code and protocol")


def archive():
    """Validate exact scores and ledger without recomputing predictions."""
    record = records.RECORDS/"E027"
    check(records.encode(records.config("E027")) == records.encode(nameplate()), "split")
    manifest = records.read_json(record/"manifest.json")
    for rel in manifest["inputs"]:
        p = Path(rel)
        check(p.parts and not p.anchor and ".." not in p.parts and
              p.parts[0].casefold() not in (".git", "local"), "invalid source")
    check(records.verify_record(record)["rows"] == 64 and
          manifest["run"]["split"] == "evaluation", "group record")
    data = {n: (record/n).read_bytes() for n in STANDARD}
    data["receipt.json"] = (HERE/"receipt.json").read_bytes()
    receipt = json.loads(data["receipt.json"])
    check(receipt["id"] == "E027" and receipt["prediction"] == records.digest(HERE/"prediction.json")
          and set(receipt["files"]) == STANDARD | set(TABLES), "receipt")
    data.update(restore(HERE/"tables", {n: receipt["files"][n] for n in TABLES}))
    for n, signature in receipt["files"].items():
        check(owner.sha(data[n]) == signature, "score digest "+n)
    for n, count in {**TABLES, "trials.csv": 64}.items():
        check(len(data[n].splitlines()) == count+1, "row count "+n)
    summary = json.loads(data["summary.json"])
    check(summary["split"] == "evaluation" and summary["n"] == 64 and
          summary["scenes"] == 768 and summary["rows"] == TABLES["scenes.csv"], "score dimensions")
    return data


def replay(cfg, target):
    """Generate and predict all cases from scratch, then require exact bytes."""
    check(records.encode(cfg) == records.encode(nameplate()), "configuration changed")
    data = archive()
    target = Path(target).resolve()
    check(target.is_relative_to(ROOT/"local") and target != ROOT/"local" and
          all(not target.is_relative_to(ROOT/"local"/d)
              for d in ("external", "thesis", "worktrees")), "target outside scratch")
    target.mkdir(exist_ok=True, parents=True)
    check(all(p.name in SCORES and p.is_file() and not p.is_symlink()
              for p in target.iterdir()), "unexpected output")
    with TemporaryDirectory(dir=target) as tmp:
        base = Path(tmp)
        subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()),
                        "--regenerate", str(base)], check=True, cwd=base)
        scores = base/"scores"
        check({p.name for p in scores.iterdir()} == SCORES, "file count")
        for n in SCORES:
            check((scores/n).read_bytes() == data[n], "replay differs "+n)
        check(archive() == data, "archive changed during replay")
        for n in sorted(SCORES):
            put(target/n, data[n])
    return list(csv.DictReader(io.StringIO(data["trials.csv"].decode()))), json.loads(data["summary.json"])


if __name__ == "__main__":
    check(len(sys.argv) == 3 and sys.argv[1] == "--regenerate" and sys.flags.isolated
          and sys.dont_write_bytecode, "use tools/lunar.py reproduce E027")
    tmp = Path(sys.argv[2]).resolve()
    check(tmp == Path.cwd() and tmp.is_relative_to(ROOT/"local") and not any(tmp.iterdir()),
          "expected clean temporary workspace")
    owner.replay(tmp, False)
