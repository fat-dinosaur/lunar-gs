"""Registered single-thread comparison. Only our generated images and prior solver."""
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

from probes import probes
from surface import SEEDS, CASES, X, Y, SLOPES, Surface, PITCH
from anisotropic_control.scanline import VARIANTS, render, refine, _penalty
from relief_update import refine as old

HERE = Path(__file__).resolve().parent
FILES = ("plan.md", "__init__.py", "scanline.py", "probes.py", "surface.py",
         "test_scanline.py", "study.py", "../relief_update/__init__.py",
         "../relief_update/relief_update.py")
CROP = np.s_[6:-6, 6:-6]
INNER = np.s_[:, 6:-6, 6:-6]


def check(t, msg):
    if not t:
        raise RuntimeError(msg)


def source_hashes():
    return {k: sha256((HERE/k).read_bytes()).hexdigest() for k in FILES}


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(value, indent=2, allow_nan=False), file=f)


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a)**2)))


def physical(surface):
    start, multi, label = surface.reference()
    def derivative(step):
        return (surface.reference(step)[0]-surface.reference(-step)[0])/(2*step)
    d = derivative(.02)
    return start, d, rms((d-derivative(.01))[INNER]), multi, label


def forward_entry(method, scene, reference, d, drift, multi, label, images, truth, gray, direction):
    h, c, v = [torch.tensor(a, dtype=torch.float64) for a in (truth, gray, direction)]
    keep = np.isfinite(images)[INNER]
    target = torch.tensor(images[INNER][keep])
    def project(z):
        return render(z, c, SLOPES, PITCH, method=method)[0]
    def cost(frame):
        return _penalty(frame[INNER][keep]-target).mean()
    value, tangent = torch.autograd.functional.jvp(project, h, v)
    minus = float(cost(project(h-.5*v)))
    middle = float(cost(value))
    plus = float(cost(project(h+.5*v)))
    grad_h = h.requires_grad_()
    slope = torch.autograd.grad(cost(project(grad_h)), grad_h)[0]
    pred, jac = value.numpy(), tangent.numpy()
    error = (pred-reference)[INNER]
    gap = (jac-d)[INNER]
    fold = label[INNER]
    raw = render(h.detach(), c, SLOPES, PITCH, method=method)[1].numpy()
    return dict(seed=scene.seed, case=scene.case, method=method,
                multi0=multi[0], multi1=multi[1], folded=int(fold.sum()),
                photo_rmse=rms(error), d_ref=rms(d[INNER]), d_step_gap=drift,
                d_model=rms(jac[INNER]), d_rmse=rms(gap), d_max=np.max(np.abs(jac[INNER])),
                folded_rmse=rms(error[fold]) if fold.any() else "",
                folded_d_rmse=rms(gap[fold]) if fold.any() else "",
                unfolded_rmse=rms(error[~fold]), unsupported=float((raw[INNER] < 1.e-7).mean()),
                cost_minus=minus, cost_center=middle, cost_plus=plus,
                cost_span=max(minus, middle, plus)-min(minus, middle, plus),
                cost_dir=float((slope*v).sum()), cost_grad_norm=float(torch.linalg.vector_norm(slope)))


def fit_entry(scene, method, result, truth, seconds, valid, image_sha):
    z, init = result["residual_m"], result["init_m"]
    check(np.array_equal(z[~valid], init[~valid]), "inactive changed")
    check(np.isfinite(z).all() and np.max(abs(z-init)) <= 2.50001, "range")
    delta = (z-init)[CROP]
    err = (z-truth)[CROP]
    pit = scene.case not in ("plane", "fold")
    r = scene.radial(X, Y)[CROP]
    def depth(a):
        if not pit:
            return ""
        y = a[CROP]
        return float(y[(r >= .90) & (r <= 1.10)].mean()-y[r <= .35].mean())
    real = depth(truth)
    pred = depth(z)
    shared = dict(seed=scene.seed, case=scene.case, method=method, seconds=seconds,
                  valid=valid[CROP].mean(), update_rms_m=rms(delta),
                  update_max_m=np.abs(delta).max(), mae_m=np.abs(err).mean(),
                  bias_m=err.mean(), depth_true_m=real, depth_est_m=pred,
                  depth_ae_m=abs(pred-real) if pit else "",
                  image_sha=image_sha, init_sha=digest(init), valid_sha=digest(valid), dem_sha=digest(z))
    if method in VARIANTS:
        g0, g1 = result["initial_gray"], result["gray"]
        start, end = result["photo_start"], result["photo_end"]
        def row_rms(g):
            return rms(g[CROP]-g[CROP].mean(1, keepdims=True))
        return dict(**shared, photo_start=start, photo_end=end,
                    ac_start=row_rms(g0), ac_end=row_rms(g1),
                    empty=(result["opacity_native"][INNER] < 1.e-7).mean())
    return dict(**shared, photo_start="", photo_end="", ac_start="", ac_end="", empty="")

def run_one(seed, case, repeat):
    scene = Surface(seed, case)
    truth, gray, direction, init = scene.sample()
    ref = physical(scene)
    images = scene.observe(ref[0])
    before = digest(images), digest(init)
    images.setflags(write=False)
    init.setflags(write=False)
    fwd, fits = [], []
    tic = time.perf_counter()
    prior = old(images, init, SLOPES, photo=False)
    seconds = time.perf_counter()-tic
    valid = prior["valid"]
    fits.append(fit_entry(scene, "initial", dict(residual_m=init, init_m=prior["init_m"]),
                          truth, 0., valid, before[0]))
    fits.append(fit_entry(scene, "prior", prior, truth, seconds, valid, before[0]))
    common = None
    for m in VARIANTS:
        fwd.append(forward_entry(m, scene, *ref, images, truth, gray, direction))
        tic = time.perf_counter()
        fitted = refine(images, init, SLOPES, method=m)
        seconds = time.perf_counter()-tic
        if m == "legacy":
            common = fitted
            original = old(images, init, SLOPES)
            np.testing.assert_array_equal(original["residual_m"], fitted["residual_m"])
        for key in ("valid", "init_m", "gain", "bias"):
            np.testing.assert_array_equal(prior[key], fitted[key])
        for key in ("ray_weight", "initial_gray"):
            np.testing.assert_array_equal(common[key], fitted[key])
        fits.append(fit_entry(scene, m, fitted, truth, seconds, valid, before[0]))
        if repeat:
            again = refine(images, init, SLOPES, method=m)
            for k in fitted:
                np.testing.assert_array_equal(again[k], fitted[k])
    check(before == (digest(images), digest(init)), "modified input")
    return fwd, fits


def verify(split):
    if split == "holdout":
        path = HERE/"lock.json"
        check(source_hashes() == json.loads(path.read_text(encoding="utf8")), "lock")
        root = HERE.parents[1]
        top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=root)
        check(Path(top.decode().strip()).resolve() == root, "worktree")
        recorded = subprocess.check_output(["git", "show", "HEAD:"+path.relative_to(root).as_posix()],
                                           cwd=root)
        check(recorded == path.read_bytes(), "freeze commit required")


def run(split, replay=False):
    verify(split)
    torch.set_num_threads(1)
    t = time.perf_counter()
    forward, fits = [], []
    sealed = source_hashes()
    for seed in SEEDS[split]:
        for case in CASES:
            f, s = run_one(seed, case, case == "null")
            forward.extend(f)
            fits.extend(s)
            print(split, seed, case, round(time.perf_counter()-t, 2), flush=True)
    files = {}
    for label, rows in (("probes", probes()), ("forward", forward), ("fits", fits)):
        path = HERE/(split+"_"+label+".csv")
        if replay:
            with path.open(encoding="utf8") as source:
                saved = list(csv.DictReader(source))
            check(len(saved) == len(rows), "row count")
            for expected, item in zip(saved, rows):
                check(expected.keys() == item.keys(), "columns")
                for key, value in item.items():
                    if key != "seconds":
                        check(str(value) == expected[key], f"mismatch {path.name} {key}")
        else:
            with path.open("x", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        files[path.name] = sha256(path.read_bytes()).hexdigest()
    record = HERE/(split+"_run.json")
    check(source_hashes() == sealed, "source changed")
    if replay:
        prev = json.loads(record.read_text(encoding="utf8"))
        check(prev["files"] == files and prev["sources"] == sealed, "replay digests")
        print("Verified all fields except timing:", split)
    else:
        write_json(record, dict(split=split, seeds=SEEDS[split], cases=CASES,
                                sources=sealed, files=files, seconds=time.perf_counter()-t,
                                threads=torch.get_num_threads(), device="cpu",
                                python=platform.python_version(), torch=str(torch.__version__),
                                numpy=np.__version__, scipy=scipy.__version__))


if __name__ == "__main__":
    if sys.argv[1:] == ["seal"]:
        check(not (HERE/"holdout_run.json").exists(), "no re-seal")
        check(source_hashes() == json.loads((HERE/"dev_run.json").read_text(
              encoding="utf8"))["sources"], "repeat development before sealing")
        write_json(HERE/"lock.json", source_hashes())
    elif len(sys.argv) == 2 and sys.argv[1] in SEEDS:
        run(sys.argv[1])
    elif sys.argv[1:] == ["replay"]:
        for phase in SEEDS:
            run(phase, replay=True)
    else:
        raise SystemExit("choose dev | seal | holdout | replay")
