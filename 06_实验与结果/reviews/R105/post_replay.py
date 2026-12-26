"""Read only the disclosed E025 experiment and a new private-to-this-run replay."""
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
import os
from pathlib import Path
import sys
import tempfile

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PUBLIC = HERE.parents[1]/"replication"/"E025"
SOURCE = "83218e075a3b24379c93451e97bdd1e95e6e0324"
PINS = {
    "freeze.json": "a71cb754010a7428d43c4aeef88ba36aa68faa222f086b7917bdd57984df0806",
    "commitment.json": "68f8866535b04d8b7a2d5ba22ee6f249752b6e0d31728e06a8a78543196e5262",
    "input.json": "b36492a3c048216d1666b146e0217b3e451ee893fd9ac120241d95031de9eeb2",
    "prediction.json": "a4e2b47eef0bff887bb79a0332d39e513987777f2b6f22ac985f97d5f9f39466",
    "reveal.json": "410cf3f53835fe9788a71ec9460f0f247294cf14b8bb012338ad2be156070dee",
}
SHAPE = "484ad6ff88acc871efcb9f6781d9006fe8bbe64dda2d2924d3a38e48130e33f9"
CUT = 1.e-8
GROUPS = 64
FAMILIES = ("smooth", "crater", "rim", "rough")
REGIMES = ("nominal", "middle", "stress")
METHODS = ("raw", "plane", "global", "gs_fine", "gs_coarse", "wiener", "reuse", "untaxed",
           "single", "paired", "guard", "tent", "calibrated", "control")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(b):
    return sha256(b).hexdigest()


def stage_files():
    files = {}
    for name, pin in PINS.items():
        raw = (PUBLIC/name).read_bytes()
        require(sha(raw) == pin, "public stage differs: "+name)
        files[name] = json.loads(raw)
    for relative, pin in files["freeze.json"]["source"].items():
        path = ROOT/relative
        require(path.resolve().is_relative_to(ROOT) and sha(path.read_bytes()) == pin, "frozen source")
    require(sha((HERE/"shape.py").read_bytes()) == SHAPE, "shape source")
    require(files["commitment.json"]["freeze"] == PINS["freeze.json"] and
            files["input.json"]["commitment"] == PINS["commitment.json"] and
            files["prediction.json"]["input"] == PINS["input.json"] and
            files["reveal.json"]["prediction"] == PINS["prediction.json"], "seal chain")
    return files


def fresh():
    parent = ROOT/"local"
    parent.mkdir(exist_ok=True)
    require(parent.resolve() == parent and not parent.is_junction() and not parent.is_symlink(),
            "unexpected scratch root")
    return Path(tempfile.mkdtemp(prefix="r105-post-", dir=parent))


def direct(z, np):
    """Global LS and sliding local means independent of the score25 implementation."""
    axis = np.arange(-32., 33.)
    row, col = np.meshgrid(axis, axis, indexing="ij")
    design = np.stack([np.ones_like(row), row, col], axis=-1).reshape(-1, 3)
    flat = z.reshape(len(METHODS), -1).T
    p = (flat - design @ np.linalg.lstsq(design, flat, rcond=None)[0]).T.reshape(z.shape)
    c = np.lib.stride_tricks.sliding_window_view(p, (3, 3), axis=(1, 2)).mean(axis=(3, 4))
    h = np.mean(p*p, axis=(1, 2))
    d = ((c[:, 4:, :]-c[:, :-4, :])**2).sum(axis=(1, 2))
    d += ((c[:, :, 4:]-c[:, :, :-4])**2).sum(axis=(1, 2))
    return np.stack([h, d/7434.], axis=1)


def run():
    """No command dispatch, alternative seed, retry, directory argument or result reuse."""
    require(sys.flags.isolated and sys.dont_write_bytecode, "run python -I -B")
    data = stage_files()
    sys.path[:0] = [str(PUBLIC), str(HERE)]
    import custody25
    import predict25
    import numpy as np
    import shape
    require(Path(custody25.__file__).resolve() == PUBLIC/"custody25.py" and
            Path(predict25.__file__).resolve() == PUBLIC/"predict25.py" and
            Path(shape.__file__).resolve() == HERE/"shape.py" and
            predict25.METHODS == METHODS, "source or method list")
    folder = fresh()
    print("new ignored replay", folder.name, flush=True)
    results = custody25.replay(folder, False)
    for stage in PINS:
        if stage != "freeze.json":
            require((folder/stage).read_bytes() == (PUBLIC/stage).read_bytes(), "stage mismatch")
    source = data["input.json"]["files"]
    forecast = data["prediction.json"]["files"]
    seed = bytes.fromhex(data["reveal.json"]["master"])
    batch = custody25.inputs(seed, False)
    ids = {f"{k:04d}" for k in range(768)}
    require(set(batch) == set(source) == set(forecast) == ids, "scene inventory")
    fees = list(csv.DictReader(StringIO(results["scenes.csv"].decode())))
    log = {(f["case"], f["method"]): f for f in fees}
    require(len(fees) == len(log) == 10752, "fee inventory")
    original = {k:sha(b) for k, b in results.items()}
    receipt = json.loads((folder/"scores"/"receipt.json").read_bytes())
    require(receipt == dict(id="E025", files=original, prediction=PINS["prediction.json"]), "receipt")
    require(all((folder/"scores"/name).read_bytes() == v for name,v in results.items()), "score files")
    rows, truths = {}, {}
    err = dict(identity=0., excess=0., original=0.)
    digest = sha256()
    print("replay matched; scoring fixed predictions", flush=True)
    for index, key in enumerate(sorted(batch), 1):
        ihash, group, s, raw = batch[key]
        f, r = s["family"], s["regime"]
        truth = s["x"]
        thash = sha(truth.tobytes(order="C"))
        require(thash == truths.setdefault((group, f), thash), "paired truth changed")
        require(sha(raw) == ihash == source[key] and raw == (folder/"work/in"/(key+".bin")).read_bytes(),
                "input signature")
        payload = (folder/"work/out"/(key+".bin")).read_bytes()
        require(sha(payload) == forecast[key], "prediction signature")
        out, _ = predict25.unpack(payload)
        require(tuple(out) == METHODS and np.array_equal(out["raw"], s["y"]), "prediction")
        losses = direct(np.stack(list(out.values()))-truth, np)
        amp = None
        for method, independent in zip(METHODS, losses, strict=True):
            ref = log[key, method]
            require((int(ref["group"]), ref["family"], ref["regime"]) == (group, f, r), "case join")
            h, d = float(ref["h"]), float(ref["d"])
            err["original"] = max(err["original"], float(np.max(abs(independent-(h,d)))))
            score = shape.summarise(truth, out[method])
            a, b, c, y = (score[n] for n in ("truth_detail_rms_m", "aligned_detail_m",
                                            "unmatched_rms_m", "detail_rmse_m"))
            require(all(type(x) is float and isfinite(x) for x in (a,b,c,y,h,d))
                    and min(a,c,y,h,d) >= 0 and (amp is None or amp == a), "metric domain")
            amp = a
            p, u, ell = (b-a)**2, c*c, y*y
            err["identity"] = max(err["identity"], abs(ell-p-u))
            err["excess"] = max(err["excess"], ell-h)
            rowkey = (group, f, r, method)
            require(rowkey not in rows, "duplicate")
            rows[rowkey] = dict(case=key, h=h, d=d, useful=int(ref["useful"]),
                                a=a, b=b, p=p, u=u, ell=ell)
            digest.update(predict25.encode([key, group, f, r, method, a, b, c, y]))
        if index % 192 == 0:
            print("shape", index*len(METHODS), flush=True)
    expected = {(g,f,r,m) for g in range(GROUPS) for f in FAMILIES for r in REGIMES for m in METHODS}
    require(set(rows) == expected and len(truths) == 256, "factorial support")
    require(max(err.values()) < 1e-12, "loss or shape cross-check")
    require(stage_files() == data, "drift")
    return rows, dict(source=SOURCE, stages=PINS, shape=SHAPE, scenes=len(ids), methods=list(METHODS),
                      groups=GROUPS, paired_shapes=len(truths), scored=len(rows),
                      shape_rows_sha256=digest.hexdigest(), replay_sha256=original, max_error_m2=err)
