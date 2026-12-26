"""Public E026 replay only. Run in a new directory of this worktree."""
from pathlib import Path
import hashlib
import os
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT/"06_实验与结果/replication/E026"
LOCK = {
    "freeze": "a555ff3ee42d5099b9767c1e0544eb8ef90b35c822cd508126c6123eeaf6e3f4",
    "commitment": "be55eb11f93c32b6803a830f95471293f26011bf3269c349ce2cc1442d8052d6",
    "input": "7113cc67dc036458ab9355c41fc93d0ab276adaab5f258faf92a44f2ab17c27c",
    "prediction": "bf5c9f92d2d0ec3c82fc069a5eb2074d1c35422eb0bd3b3309333e37ae9779e2",
    "reveal": "907eb1ddc259f71a559445db615aa366414d14caa1ed25fbcb6d92c9d20d1071",
}
CHECK = {
    "measure": "f93b39eb28af1fc318d8d8dd95b8907f171e955920ca823334080f2e4b076cb6",
    "vote": "17b493f7dd7cc3dcc9676242e88bedd2d15db7c38f48af09e49b08575aee2c40",
    "batch": "a49cbca28b845b24e66369bcbcfcd45072143ad8ac005831a21e0503db2fafe3",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def plain(path):
    check(not path.is_symlink() and not path.is_junction() and path.resolve() == path, path.name)
    return path


def prepare(tag):
    check(sys.flags.isolated and sys.dont_write_bytecode and sys.flags.utf8_mode, "-I -B -X utf8")
    check(re.fullmatch("[a-z0-9]{1,16}", tag), "short alphanumeric tag")
    check("numpy" not in sys.modules, "import order")
    for base, pins, ext in ((SOURCE, LOCK, ".json"), (HERE, CHECK, ".py")):
        for name, sig in pins.items():
            check(hashlib.sha256((base/(name+ext)).read_bytes()).hexdigest() == sig, name)
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ.update(MKL_CBWR="AVX2", MKL_DYNAMIC="FALSE")
    sys.path[:0] = [str(HERE), str(SOURCE)]
    import custody26
    folder = plain(plain(ROOT/"local")/("r115-e026-"+tag))
    return folder, custody26


def capture(model, folder):
    """Observe the original input mapping on its return to grade, without changing any calls."""
    import json
    truth = {}

    def observe(frame, event, value):
        if (event == "return" and frame.f_code is model.inputs.__code__
                and frame.f_back.f_code is model.grade.__code__):
            sys.setprofile(None)
            for key, (pin, g, t, _) in value.items():
                truth[key] = (pin, g, t["family"], t["regime"], t["x"].tobytes())

    check(sys.getprofile() is None, "unexpected profiler")
    sys.setprofile(observe)
    try:
        model.replay(folder, False)
    finally:
        sys.setprofile(None)
    check(set(truth) == {f"{j:04d}" for j in range(768)}, "truth capture")
    mapping = {}
    with (folder/"r115_truth.bin").open("xb") as dest:
        for key, (pin, g, family, regime, b) in sorted(truth.items()):
            check(len(b) == 4225*8, key)
            mapping[key] = [pin, g, family, regime, hashlib.sha256(b).hexdigest()]
            dest.write(b)
    with (folder/"r115_index.json").open("xb") as f:
        f.write((json.dumps(mapping, separators=(",", ":"), sort_keys=True)+"\n").encode())


if __name__ == "__main__":
    check(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "--seal-only"),
          "replay.py NEW_TAG [--seal-only]")
    path, model = prepare(sys.argv[1])
    path.mkdir(parents=True, exist_ok=False)
    if len(sys.argv) == 3:
        model.replay(path, False)
    else:
        capture(model, path)
    for name in LOCK:
        if name != "freeze":
            check((path/(name+".json")).read_bytes() == (SOURCE/(name+".json")).read_bytes(), name)
    print("matched published bytes", LOCK["prediction"])
