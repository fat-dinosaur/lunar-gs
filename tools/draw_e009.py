"""Custodian: single draw after public freeze, or deterministic verification after release."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT/"02_高斯泼溅学习/renderer_confirmation"
sys.path.insert(0, str(TASK))
from common import locked, np, sha, encoded, require  # noqa: E402

DIGEST = "771457a17cf3542c9c4f72f55cd066a7b7e149f6e38f4e2ca2eb29c08021bea7"
RUN = TASK/"runs/E009"


def create(path, record):
    with path.open("xb") as f:
        f.write(encoded(record))
        f.flush()
        os.fsync(f.fileno())


def sample(g):
    return (g.choice(90000000, size=40, replace=False, shuffle=True)+210000000).tolist()


def prior():
    group = set()
    for p in (ROOT/"06_实验与结果/protocols").glob("E???.json"):
        obj = json.loads(p.read_bytes())
        if obj["id"] == "E009" or obj["kind"] != "simulation":
            continue
        for ids in obj["roles"].values():
            group.update(int(i.split("-")[1]) for i in ids)
    require(group and not any(210000000 <= i < 300000000 for i in group), "check old seed domains")
    return len(group)


def draw():
    require(locked() == DIGEST and np.__version__ == "1.26.4", "frozen version")
    count = prior()
    RUN.mkdir(parents=True, exist_ok=False)
    g = np.random.Generator(np.random.PCG64())
    meta = dict(utc=datetime.now(timezone.utc).isoformat(), before=g.bit_generator.state,
                registered_older_texture_ids=count, freeze=DIGEST, numpy=np.__version__)
    create(RUN/"before.json", meta)
    seeds = sample(g)
    require(len(set(seeds)) == 40, "draw error")
    create(RUN/"generate.json", dict(study="E009", action="generate", freeze=DIGEST, seeds=seeds))
    create(RUN/"after.json", g.bit_generator.state)
    print(json.dumps({p: sha((RUN/p).read_bytes()) for p in ("before.json", "generate.json", "after.json")}))


def replay(folder):
    require(locked() == DIGEST, "wrong version")
    meta = json.loads((folder/"before.json").read_bytes())
    g = np.random.Generator(np.random.PCG64(0))
    g.bit_generator.state = meta["before"]
    order = sample(g)
    require(encoded(dict(study="E009", action="generate", freeze=DIGEST, seeds=order))
            == (folder/"generate.json").read_bytes(), "draw mismatch")
    require(encoded(g.bit_generator.state) == (folder/"after.json").read_bytes(), "wrong terminal state")
    print("verified 40 original indices, in order")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--draw", action="store_true")
    g.add_argument("--replay", type=Path)
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.draw:
        draw()
    elif a.replay:
        replay(a.replay)
    else:
        print(locked(), prior())
