"""Offline R042 runner. Place this file under <worktree>/06_实验与结果/reviews/R042/."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "local/R042"
SRC = BASE / "src"
RUN = SRC / "local/e010_run"
REV = "35c37c01497944b27248e1d8a7b65658a1c7cd6a"
REP = "06_实验与结果/replication/E010"
REC = "06_实验与结果/records/E010"
ALG = "05_算法代码/identifiability_blind"
INP = "515cb971110bc2c31059711d327ba7fd3700c4857ed26bb0cae92459ea41e597"
LIMIT = 12600
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
           PYTHONUTF8="1", GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
ENV.pop("PYTHONPATH", None)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(*args):
    return sp.check_output(["git", "--no-replace-objects", *args], cwd=ROOT, env=ENV)


def sources(export):
    # Only the E010 release, the scripts invoked and their transitive locked dependencies.
    blind = json.loads(git("show", f"{REV}:{ALG}/sources.json"))
    old = json.loads(git("show", f"{REV}:05_算法代码/identifiability/sources.json"))
    deps = blind["sha256_lf"] | blind["anonymous_sources"] | old["sha256_lf"]
    paths = [REP, REC, *deps, *(f"{ALG}/{s}" for s in
             "PROTOCOL.md AMENDMENT.md sources.json archive.py predict.py replay.py source.py".split())]
    check(all(p.startswith(("04_月球数据/", "05_算法代码/", "06_实验与结果/"))
              and ".." not in p.split("/") for p in paths), "source scope")
    names = git("ls-tree", "-rz", "--name-only", REV, "--", *paths).decode().split("\0")[:-1]
    with ZipFile(io.BytesIO(git("archive", "--format=zip", REV, "--", *paths))) as z:
        check(sorted(x.filename for x in z.infolist() if not x.is_dir()) == sorted(names),
              "archive inventory")
        src_hash = {}
        for name in names:
            dest = SRC / name
            check(dest.resolve().is_relative_to(SRC) and ":" not in name, "archive path")
            raw = z.read(name)
            check(raw == git("show", f"{REV}:{name}"), name)
            if export:
                dest.parent.mkdir(exist_ok=True, parents=True)
                with dest.open("xb") as f:
                    f.write(raw)
            check(raw == dest.read_bytes(), name)
            src_hash[name] = sha(raw)
    check(all(src_hash[k] == v for k, v in deps.items()), "dependency")
    check(src_hash[f"{REP}/input.json"] == INP, "input pin")
    return src_hash


def usage():
    n = 0
    for root, _, files in os.walk(BASE):
        for f in files:
            try:
                n += ((os.stat(os.path.join(root, f)).st_size + 4095) // 4096) * 4096
            except FileNotFoundError:  # temporary file renamed during scan
                continue
    free = shutil.disk_usage(ROOT).free
    check(n < 3_800_000_000 and free > 45 * 2**30 + 200_000_000, "space guard")
    return n, free


def main(resume):
    check(sys.prefix.lower().endswith("py312") and sys.version_info[:2] == (3, 12), "py312")
    check(Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() == ROOT, "root")
    check(BASE.resolve() == BASE and not BASE.is_symlink() and not BASE.is_junction(), "path")
    usage()
    if resume:
        start = float((BASE/"start.txt").read_text("ascii"))
        check((RUN/"package/cases").is_dir() and not (RUN/"package/prediction.json").exists(),
              "resume only interrupted prediction")
    else:
        start = time.time()
        BASE.mkdir(parents=True, exist_ok=False)
        (BASE/"start.txt").write_text(str(start), encoding="ascii")
    trace = BASE/"run.jsonl"

    def event(stage, **values):
        n, free = usage()
        elapsed = round(time.time() - start, 3)
        info = dict(stage=stage, seconds=elapsed, size_4k=n, free=free, **values)
        with trace.open("a", encoding="utf8", newline="\n") as f:
            print(json.dumps(info, ensure_ascii=False), file=f)
        if stage != "monitor":
            print(info, flush=True)
        check(0 <= elapsed < LIMIT, "time budget")

    def batch(labels, commands):
        children, logs = [], []
        try:
            event("launch", tasks=labels, resume=resume)
            for label, cmd in zip(labels, commands, strict=True):
                log = (BASE/(label + (".resume" if resume else "") + ".log")).open("xb")
                logs.append(log)
                children.append(sp.Popen([sys.executable, "-B", "-X", "utf8", "-u", *cmd],
                                         env=ENV, cwd=SRC, stdin=sp.DEVNULL, stdout=log,
                                         stderr=sp.STDOUT))
            while True:
                codes = [p.poll() for p in children]
                check(all(c in (None, 0) for c in codes), (labels, codes))
                if None not in codes:
                    break
                event("monitor")
                time.sleep(max(0, min(10, start+LIMIT-time.time())))
            event("done", tasks=labels, exit=codes)
        finally:
            for p in children:
                if p.poll() is None:
                    p.kill()
                p.wait()
            for f in logs:
                f.close()

    event("start", revision=REV)
    hashes = sources(not resume)
    event("archive", files=len(hashes), digest=sha(json.dumps(hashes, sort_keys=True).encode()))
    w = "local/e010_run"
    if not resume:
        batch(["generate"], [[f"{REP}/custodian.py", "regenerate", w]])
    for role in ("public", "source"):
        check(sha((RUN/role/"input.json").read_bytes()) == INP, role)
    args = ["--public", f"{w}/public", "--out", f"{w}/package"]
    prog = [f"{ALG}/predict.py", INP]
    batch(["worker0", "worker1"], [[*prog, "predict", *args, "--worker", str(i),
                                    "--workers", "2"] for i in range(2)])
    batch(["seal"], [[*prog, "seal", *args]])
    digest = sha((RUN/"package/prediction.json").read_bytes())
    check(next(BASE.glob("seal*.log")).read_text("utf8").strip().splitlines()[-1] == digest, "seal")
    with (RUN/"prediction.sha256").open("xb") as f:
        f.write(digest.encode("ascii"))
    event("pin", digest=digest)
    batch(["replay"], [[f"{ALG}/replay.py", "--package", f"{w}/package", "--commitment",
                        f"{w}/prediction.sha256", "--root", f"{w}/source", "--out", f"{w}/report"]])
    batch(["decide"], [[f"{REP}/decide.py", f"{w}/report", digest, f"{w}/decision"]])
    check(hashes == sources(False), "changed sources")
    event("complete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--resume", action="store_true", help="one restart of an interrupted prediction")
    main(cli.parse_args().resume)
