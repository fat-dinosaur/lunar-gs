"""R320. No scene API, scene metadata, reference access, gate or tuning."""
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parent
ROOT = HERE.parents[2] / "local" / "R320"
OLD = ("none", "box2", "gauss2", "witness", "panel", "unseen", "free")
READ = ("main", "point", "open", "texture", "median", "unit", "rival")
BASE = (*OLD, "seed", "reverse")
LABELS = (*BASE, *READ, "pure")
AUX = ("eye", "xyz", "cov")
CAM = ("f", "b", "cx", "cy")
CROP = np.s_[4:52, 18:86]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(arr):
    result = {}
    for key, val in sorted(arr.items()):
        a = np.asarray(val)
        assert a.dtype.kind in "fiub"
        prefix = json.dumps([a.dtype.str, list(a.shape)]).encode("ascii") + b"\0"
        result[key] = hashlib.sha256(prefix + a.tobytes(order="C")).hexdigest()
    return result


def read(path):
    with np.load(path, allow_pickle=False) as a:
        assert len(a.files) == len(set(a.files))
        return {k: a[k] for k in a.files}


def put(path, obj):
    with path.open("x", encoding="ascii", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def files(sub):
    paths = sorted((ROOT / sub).iterdir())
    assert paths and [p.name for p in paths] == [f"{i:04}.npz" for i in range(len(paths))]
    return paths


def runtime():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


def lock():
    assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
    spec = json.loads((HERE / "identity.json").read_text(encoding="ascii"))
    for name, desc in spec["sources"].items():
        assert sha(REVIEWS / name) == desc["sha256"], name
    assert runtime() == spec["runtime"]
    return sha(HERE / "identity.json")


def algorithms():
    lock()
    sys.path[:0] = [str(REVIEWS / "R286"), str(REVIEWS / "R309"), str(REVIEWS)]
    import predict as base
    from R285 import stereo
    import transfer
    import r273_algorithm
    import R273.upstream
    import solver
    modules = (base, solver, stereo, transfer, transfer.method, R273.upstream, r273_algorithm)
    paths = {Path(m.__file__).resolve().relative_to(REVIEWS).as_posix() for m in modules}
    assert paths == set(json.loads((HERE/"identity.json").read_text())["sources"])
    assert tuple(base.ARMS) == OLD and tuple(transfer.ARMS) == READ and transfer.CROP == CROP
    assert not any(k.split(".")[-1] in {"generator", "pipeline", "bench", "score"} for k in sys.modules)
    return base, stereo, transfer


def observed(path):
    arr = read(path)
    assert set(arr) == {"images", *CAM}
    x = arr["images"]
    assert x.shape == (3, 56, 104) and x.dtype == np.float64
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    assert all(arr[k].shape == () and np.isfinite(arr[k]) for k in CAM)
    params = np.array([float(arr[k]) for k in CAM])
    assert min(params[:2]) > 0
    x.setflags(write=False)
    return x, params


def constrained(d, q):
    z = np.pad(d[CROP], 1, mode="edge")
    supports = (d[CROP], z[2:, 1:-1], z[:-2, 1:-1], z[1:-1, :-2], z[1:-1, 2:])
    assert np.logical_or.reduce([q[CROP] == v for v in supports]).all()
    outside = np.ones(d.shape, bool)
    outside[CROP] = False
    assert np.array_equal(d[outside], q[outside])


def run(stage):
    base, stereo, transfer = algorithms()
    assert stage in ("donors", "pred")
    inputs = files("input")
    out = ROOT / stage
    out.mkdir(exist_ok=False)
    if stage == "pred":
        before = json.loads((ROOT / "donors.json").read_text(encoding="ascii"))
        assert list(before) == [p.stem for p in files("donors")] == [p.stem for p in inputs]
    rows, elapsed = {}, {}
    for path in inputs:
        x, params = observed(path)
        if stage == "donors":
            data, timing = base.predict_one(x, params)
            for name, fn in (("seed", lambda: stereo.winner(stereo.image_costs(x).mean(0), x[0])),
                             ("reverse", lambda: stereo.predict(x))):
                start = perf_counter()
                data[name] = fn()
                timing[name] = perf_counter()-start
            assert np.array_equal(data["none"], data["seed"])
            arms = BASE
        else:
            timing = {}
            previous = ROOT / "donors" / path.name
            got = before.pop(path.stem)
            assert got["input"] == sha(path) and got["archive"] == sha(previous)
            data = read(previous)
            assert hashes(data) == got["fields"]
            for name in (*READ, "pure"):
                donor = data["panel" if name == "pure" else "witness"]
                donor.setflags(write=False)
                start = perf_counter()
                data[name] = transfer.choose(x, donor, "main" if name == "pure" else name)
                timing[name] = perf_counter()-start
                constrained(donor, data[name])
            arms = LABELS
        assert set(data) == set(arms) | set(AUX)
        assert all(data[k].shape == (56, 104) and np.isin(data[k], base.D).all() for k in arms)
        dest = out / path.name
        with dest.open("xb") as f:
            np.savez(f, **data)
        rows[path.stem] = dict(input=sha(path), archive=sha(dest), fields=hashes(data))
        elapsed[path.stem] = timing
        print(stage, len(rows), "/", len(inputs), flush=True)
    if stage == "pred":
        assert not before
    assert {k for k in sys.modules if k.endswith("generator")} <= {"numpy.random._generator", "numpy.random.bit_generator"}
    put(ROOT / (stage + ".json"), rows)
    put(ROOT / (stage + "_timing.json"), elapsed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["test"]:
        base, stereo, transfer = algorithms()
        x = np.zeros((3, 56, 104), dtype=np.float64)
        x.setflags(write=False)
        a, _ = base.predict_one(x, np.array([96., .15, 51.5, 27.5]))
        assert np.array_equal(a["none"], stereo.winner(stereo.image_costs(x).mean(0), x[0]))
        assert stereo.predict(x).shape == (56, 104)
        for name in READ:
            constrained(a["witness"], transfer.choose(x, a["witness"], name))
        constrained(a["panel"], transfer.choose(x, a["panel"]))
        print("constant input interface OK")
    else:
        run(sys.argv[1])
