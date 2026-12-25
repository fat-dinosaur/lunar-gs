"""One E010 simulation draw. No accounts, external services or calibration files."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
WORK=ROOT/"local/e010_run"
COMMIT=HERE/"draw.json"
SEED=WORK/"master.bin"  # 32 random bytes used only as a synthetic sampling seed.
sys.path.insert(0,str(ROOT/"04_月球数据/physical_holdout"))


def write(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    if path.read_bytes()!=raw:
        raise ValueError(path.name)


def git(*options):
    return subprocess.run(["git","-C",str(ROOT),"--no-replace-objects",*options],
                          capture_output=True,check=True).stdout


def anchored(revision):
    if (len(revision)!=40 or git("rev-parse","HEAD").decode().strip()!=revision or
            git("rev-parse","origin/main").decode().strip()!=revision or
            git("ls-remote","origin","refs/heads/main").decode().split()!=[revision,"refs/heads/main"]
            or git("status","--porcelain","--untracked-files=normal").strip()):
        raise ValueError("published clean revision required")


def draw(revision):
    if WORK.exists() or COMMIT.exists():
        raise FileExistsError("no second draw")
    anchored(revision)
    WORK.mkdir(parents=True,exist_ok=False)
    master=os.urandom(32)
    write(SEED,master)
    record=dict(study="E010",source_revision=revision,utc=datetime.now(timezone.utc).isoformat(),
                master_sha256=sha256(master).hexdigest(),seeds=96,pairs=864,inputs=1728,
                generator="04_月球数据/physical_holdout/holdout.py",
                prediction="05_算法代码/identifiability_blind/predict.py",
                policy="Single draw. No replacement. Publish the seed with the first score.")
    write(COMMIT,(json.dumps(record,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode())
    return record["master_sha256"]


def assemble(revision):
    import holdout
    anchored(revision)
    if git("show",revision+":"+COMMIT.relative_to(ROOT).as_posix())!=COMMIT.read_bytes():
        raise ValueError("draw binding")
    record=json.loads(COMMIT.read_bytes())
    git("merge-base","--is-ancestor",record["source_revision"],revision)
    if record["source_revision"]==revision or git("diff","--name-only",record["source_revision"],
             revision,"--","04_月球数据","05_算法代码","06_实验与结果/protocols",str(HERE/"decide.py"),
             str(HERE/"custodian.py")).strip():
        raise ValueError("changed design")
    master=SEED.read_bytes()
    if len(master)!=32 or sha256(master).hexdigest()!=record["master_sha256"]:
        raise ValueError("changed master")
    orig,public=WORK/"source",WORK/"public"
    manifest=holdout.build(orig,master)
    if manifest["count"]!=1728 or manifest["master_sha256"]!=record["master_sha256"]:
        raise ValueError("different assignment")
    holdout.export_public(orig,public)
    holdout.verify_public(public)
    raw=(public/"input.json").read_bytes()
    if len(raw)>=1_800_000 or raw!=(orig/"input.json").read_bytes():
        raise ValueError("public size or integrity")
    write(HERE/"input.json",raw)
    return sha256(raw).hexdigest()


def regenerate(folder):
    """Offline rerun after the input secret has become a public simulation seed."""
    import holdout
    master=bytes.fromhex((HERE/"seed.hex").read_text(encoding="ascii"))
    if sha256(master).hexdigest()!=json.loads(COMMIT.read_bytes())["master_sha256"]:
        raise ValueError("master mismatch")
    path=Path(folder).resolve()
    if not path.is_relative_to((ROOT/"local").resolve()) or path.exists():
        raise ValueError("give a new local directory")
    holdout.build(path/"source",master)
    holdout.export_public(path/"source",path/"public")
    if (path/"public/input.json").read_bytes()!=(HERE/"input.json").read_bytes():
        raise ValueError("input mismatch")
    return sha256((HERE/"input.json").read_bytes()).hexdigest()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("draw","assemble","regenerate"))
    parser.add_argument("revision_or_directory")
    args=parser.parse_args()
    print({"draw":draw,"assemble":assemble,"regenerate":regenerate}[args.step](args.revision_or_directory))
