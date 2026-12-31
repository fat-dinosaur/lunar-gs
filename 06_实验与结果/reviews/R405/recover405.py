"""Keep the first release immutable. Supply the missing frozen calibration name only."""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score405 as original
from lock405 import np, DELTA, FB, require, work, lf

original.permit()
require(lf(original.RELEASE) == "c271adb35ad1a070d44e76a931d6a1c0454b54c5fd575d01e968d431b637bc2c"
        and DELTA == 209.059 and FB == 733423.523692, "original prescription")
original.DELTA = DELTA


def selftest():
    d = np.full((160, 200), 30., dtype=float)
    mm = FB/(DELTA+d)
    o = np.ones(d.shape, bool)
    o.flat[-5:] = False
    planes = {name: mm for pair in original.flow_keys() for name in pair}
    planes.update({k: mm for k in original.ROLES})
    old = mm.copy()
    old[~o] = np.nan
    planes["old"] = old
    x, y = o[:, 4:].copy(), o[1:].copy()
    x[:] = True
    y[:] = True
    point = dict(all=np.ones_like(o), H=~o, O=o)
    edges = lambda m: dict(all=m, OO=m, HH=m, contrast=m)
    data, decisions = original.records(d, planes, {}, (point, edges(x), edges(y)))
    require(not decisions["main"]["mix"]["passes"] and all(original.export(v) for v in data.values()),
            "integration test")
    print("synthetic entry point passed")


def recover(root):
    out = root/"R405"
    prior = [json.loads(line) for line in (out/"score.jsonl").read_text("utf8").splitlines()]
    require(len(prior) == 2 and prior[0]["state"] == "start" and prior[1]["state"] == "NameError"
            and prior[1]["gate"] == "statistics" and not (out/"tables").exists(), "first failure")
    work(root, "score_recovered", original.run)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--test":
        selftest()
    elif len(sys.argv) == 3 and sys.argv[1] == "--local":
        from verify405 import public, repeat
        public()
        repeat(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == "--recover":
        recover(Path(sys.argv[2]))
    else:
        raise SystemExit("recover405.py --test | --local ROOT | --recover ROOT")
