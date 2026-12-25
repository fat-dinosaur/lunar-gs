"""Locked synthetic protocol. No reads beyond own code and recorded manifests."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from synthetic import Scene, GRID, CROP, N, G, SEEDS, CASES, ANGLES, DEV
from oblique_control.project import operator, METHODS
from oblique_control import refine
from relief_update import refine as original
from relief_inverse import relief_inverse as inv

FILES = ("plan.md", "derivation.md", "__init__.py", "project.py", "fit.py", "synthetic.py",
         "test_physics.py", "study.py", "summary.py", "../relief_update/relief_update.py",
         "../relief_update/__init__.py", "../relief_inverse/relief_inverse.py",
         "../relief_inverse/__init__.py", "../anisotropic_control/scanline.py",
         "../anisotropic_control/__init__.py")
INNER = np.s_[:, 9:-9, 9:-9]


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sources():
    return {f: sha256((HERE/f).read_bytes()).hexdigest() for f in FILES}


def save(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as out:
        print(json.dumps(obj, indent=2, allow_nan=False), file=out)


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a)**2)))


def diagnostics(method, slopes, h, c, v, ref):
    # These truth fields are used here only to interrogate the image operators.
    frames, df, diff, dd, multi = ref
    z, color, direction, im = [torch.tensor(a, dtype=torch.float64) for a in (h, c, v, frames)]
    start = time.perf_counter()
    if method == "inverse":
        p = torch.tensor(GRID[None]+(N-1)/2.)
        s = torch.tensor(slopes[:, None, None])
        def image(height):
            query = p+s*height[None, :, :, None]/G
            both = inv._pull(im, query.view(2, -1, 2), "sinc").view(2, N, N)
            return (both[0]-both[1])[CROP]
        ideal = diff[CROP]
        jac = dd[CROP] if dd is not None else None
        subset = multi[INNER].any(0)
        def cost(a):
            return inv._rho(a*.5).mean()
        gap = None
    else:
        model = operator(method, slopes, N, G, torch.float64)
        def image(height):
            return model(height, color)[0][INNER]
        ideal = frames[INNER]
        jac = df[INNER] if df is not None else None
        subset = multi[INNER]
        def cost(a):
            return inv._rho(a-im[INNER]).mean()
        gap = float(model(z, color)[1][INNER].double().mean())
    if method == "inverse":
        # Each ground pixel's pull uses only its own height. This Jacobian
        # is diagonal. A first-order VJP of the sum gives the diagonal and
        # avoids the second backward of torch.sinc at integer knots.
        z.requires_grad_()
        pred = image(z)
        diagonal = torch.autograd.grad(pred.sum(), z)[0]
        value = pred.detach()
        response = (diagonal*direction)[CROP]
        z = z.detach()
    else:
        value, response = torch.autograd.functional.jvp(image, z, direction)
    check(torch.isfinite(response).all(), "nonfinite response")
    start_cost = float(cost(value))
    minus, plus = (float(cost(image(z+t*direction))) for t in (-.5, .5))
    jac_raw = response.numpy()
    error = value.numpy()-ideal
    costs = (minus, start_cost, plus)
    return dict(image_rmse=rms(error), ref_rms=rms(jac) if jac is not None else "",
                model_rms=rms(jac_raw), deriv_rmse=rms(jac_raw-jac) if jac is not None else "",
                multi_fraction=float(multi[INNER].any(0).mean()),
                multi_rmse=rms(error[subset]) if subset.any() else "",
                gap=gap if gap is not None else "", center=start_cost, minus=minus, plus=plus,
                span=max(costs)-min(costs), diagnostic_s=time.perf_counter()-start)

def one(seed, angle, case, repeat):
    scene = Scene(seed, angle, case)
    ref = scene.reference()
    images = ref[0]
    z0 = scene.initial()
    truth, c, v = scene.fields()
    pitch = G
    s = scene.s
    init_mae = np.abs(z0-truth)[CROP].mean()
    scale_gap = rms((scene.fold(12)[0]-images)[INNER]) if case == "fold" else ""
    for arr in (images, z0, s):
        arr.setflags(write=False)
    before = [digest(a) for a in (images, z0, s)]
    args = (images, z0, s, pitch)
    fixed = original(*args, steps=20, max_abs_m=14.)
    rows = []
    for method in METHODS:
        physics = diagnostics(method, s, truth, c, v, ref)
        t0 = time.perf_counter()
        result = refine(*args, method=method)
        seconds = time.perf_counter()-t0
        z = result["residual_m"]
        for k in ("valid", "gain", "bias", "init_m"):
            np.testing.assert_array_equal(result[k], fixed[k])
        if method == "legacy":
            np.testing.assert_array_equal(z, fixed["residual_m"])
        if repeat:
            alt = refine(*args, method=method)
            for k in result:
                np.testing.assert_array_equal(alt[k], result[k])
        np.testing.assert_array_equal(z[~result["valid"]], z0[~result["valid"]])
        check(np.max(np.abs(z-z0)) <= 2.50001 and np.abs(z).max() <= 14., "bounds")
        err = (z-truth)[CROP]
        row = dict(seed=seed, angle=angle, case=case, method=method,
                   **physics, reference_gap=scale_gap, init_mae_m=init_mae,
                   mae_m=np.abs(err).mean(), bias_m=err.mean(), update_m=rms((z-z0)[CROP]),
                   valid=result["valid"][CROP].mean(), support=result["supported"][CROP].mean(),
                   start_cost=result["cost_start"], end_cost=result["cost_end"], seconds=seconds,
                   images_sha=before[0], init_sha=before[1], slopes_sha=before[2],
                   valid_sha=digest(result["valid"]), prediction_sha=digest(z))
        rows.append(row)
    check(before == [digest(a) for a in (images, z0, s)], "input mutation")
    return rows


def verify():
    lock = HERE/"lock.json"
    check(sources() == json.loads(lock.read_text(encoding="utf8")), "locked source changed")
    root = HERE.parents[1]
    top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=root)
    check(Path(top.decode().strip()).resolve() == root, "worktree")
    data = subprocess.check_output(["git", "show", "HEAD:"+lock.relative_to(root).as_posix()],
                                   cwd=root)
    check(data == lock.read_bytes(), "freeze commit required")


def run(split, replay):
    torch.set_num_threads(1)
    if split == "holdout":
        verify()
    start = time.perf_counter()
    rows = []
    locked = sources()
    for seed in SEEDS[split]:
        for angle in (DEV if split == "dev" else ANGLES):
            for case in CASES:
                rows.extend(one(seed, angle, case, angle == "33.37" and case == "rich"))
            print(seed, angle, len(rows), round(time.perf_counter()-start, 2), flush=True)
    path = HERE/(split+".csv")
    record = HERE/(split+"_run.json")
    check(sources() == locked, "source mutation")
    if replay:
        with path.open(encoding="utf8") as src:
            old = list(csv.DictReader(src))
        check(len(rows) == len(old), "count")
        for saved, row in zip(old, rows):
            check(row.keys() == saved.keys(), "keys")
            for k, v in row.items():
                if k not in ("seconds", "diagnostic_s"):
                    check(str(v) == saved[k], f"replay {k} {saved['seed']} {saved['case']}")
        print("verified all non-timing fields", split, len(rows))
    else:
        with path.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        save(record, dict(sources=locked, sha256=sha256(path.read_bytes()).hexdigest(),
                          rows=len(rows), seconds=time.perf_counter()-start, device="cpu",
                          threads=torch.get_num_threads(), steps=20, seeds=SEEDS[split],
                          python=platform.python_version(), torch=str(torch.__version__),
                          numpy=np.__version__, scipy=scipy.__version__))


if __name__ == "__main__":
    if sys.argv[1:] == ["seal"]:
        meta = json.loads((HERE/"dev_run.json").read_text(encoding="utf8"))
        check(meta["sources"] == sources() and not (HERE/"holdout.csv").exists(), "seal order")
        save(HERE/"lock.json", sources())
    elif sys.argv[1:] == ["replay"]:
        for name in SEEDS:
            run(name, True)
    elif len(sys.argv) == 2 and sys.argv[1] in SEEDS:
        run(sys.argv[1], False)
    else:
        raise SystemExit("choose dev | seal | holdout | replay")
