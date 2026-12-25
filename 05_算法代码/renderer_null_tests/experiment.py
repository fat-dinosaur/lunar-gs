"""Predeclared synthetic inputs; no reference surfaces or scores passed to either optimizer."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # this standalone process only

import argparse
import base64
import csv
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import zlib

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
HERE = Path(__file__).resolve().parent
REV = "3af72a89980529a5624d38d516d17c945f597bcf"
N, G = 48, 2.
Y, X = np.indices((N, N), dtype=float)
V = (-1.)**Y
CORE = np.s_[:, 12:36, 12:36]
SLOPES = np.array([[-.4, 0.], [.4, 0.]])
PUBLIC = ("relief_update", "relief_inverse")
METHODS = ("forward", "regularizer", "inverse_pair", "inverse_joint", "first_step")
PINS = {}


def digest(data):
    return sha256(data).hexdigest()


def frozen():
    """Load only four immutable tracked blobs, not a working directory or its Python cache."""
    if PINS:
        return sys.modules[PUBLIC[0]], sys.modules[PUBLIC[1]]
    for name in PUBLIC:
        if name in sys.modules or name+"."+name in sys.modules:
            raise RuntimeError("module already loaded")
        pkg = ModuleType(name)
        pkg.__path__ = []
        pkg.__package__ = name
        sys.modules[name] = pkg
        mod = ModuleType(name+"."+name)
        mod.__package__ = name
        sys.modules[mod.__name__] = mod
        setattr(pkg, name, mod)
        for fn, obj in ((name+".py", mod), ("__init__.py", pkg)):
            path = f"05_算法代码/{name}/{fn}"
            data = subprocess.check_output(["git", "show", REV+":"+path], cwd=HERE)
            PINS[path] = digest(data)
            exec(compile(data, path, "exec"), obj.__dict__)
    return sys.modules[PUBLIC[0]], sys.modules[PUBLIC[1]]


def blur(x, enabled):
    if not enabled:
        return x
    w = np.exp(-.5*(np.arange(-4, 5)/.8)**2)
    w /= w.sum()
    for axis in (-2, -1):
        x = sum(t*np.roll(x, i-4, axis=axis) for i, t in enumerate(w))
    return x


def texture(name):
    a = .5+.15*np.cos(np.pi*Y/2)
    return {"A": a, "B": .5+.14*np.cos(np.pi*Y/6)+.07*np.cos(np.pi*Y/2+.55),
            "negative": 1-a, "shift": np.roll(a, 1, 0), "constant": np.full_like(Y, .5)}[name]


def conditions():
    choices = itertools.product(("A", "B"), (0, 1), ("none", "both"), (0, 1))
    cases = [dict(texture=t, psf=b, mask=m, init=i, swap=0, sigma=.6, primary=True)
             for t, b, m, i in choices]
    base = cases[0]
    for mod in (dict(texture="negative"), dict(texture="shift"), dict(swap=1), dict(mask="top"),
                dict(mask="bottom"), dict(sigma=.35), dict(sigma=.85), dict(texture="constant"),
                dict(texture="horizontal")):
        cases.append(base | mod | dict(primary=False))
    order = np.random.default_rng(917).permutation(len(cases))
    return {f"C{j:02d}": cases[i] for j, i in enumerate(order)}


def inputs(c):
    slopes = SLOPES[::-1].copy() if c["swap"] else SLOPES.copy()
    if c["texture"] == "horizontal":
        # Non-null sign check. Positive height displaces the material to x+s*h/g.
        images = np.stack([.5+.14*np.cos(2*np.pi*(X-s*.5/G+.1)/8) for s in slopes[:, 0]])
    else:
        material = blur(texture(c["texture"]), c["psf"])
        images = np.stack([material, material])
    if c["mask"] in ("top", "both"):
        images[:, :5] = np.nan
    if c["mask"] in ("bottom", "both"):
        images[:, -5:] = np.nan
    initial = c["init"]*.25*np.sin(2*np.pi*(Y+.5)/8)
    return images, initial, slopes, c["sigma"]


def blind_fit(forward, inverse, images, initial, slopes, kernel_width):
    # No label, case identifier, phase, truth, success selection, or scoring callback.
    for method in METHODS:
        solver = inverse if method.startswith("inverse") else forward
        kw = dict(method=method.split("_")[1]) if solver is inverse else {}
        result = solver.refine(images.copy(), initial.copy(), slopes.copy(), G,
                               steps=1 if method == "first_step" else 40,
                               device="cpu", photo=method != "regularizer",
                               sigma_px=kernel_width, **kw)
        delta = result["delta_m"]
        if not np.isfinite(delta).all() or not np.array_equal(result["init_m"], initial):
            raise ValueError("unexpected result")
        yield method, {k: result[k] for k in ("delta_m", "valid", "usable", "matched") if k in result}


def pack(array):
    b = (np.packbits(array) if array.dtype == bool else array.astype("<f8")).tobytes()
    return base64.b64encode(zlib.compress(b, 9)).decode("ascii")


def predictions(forward, inverse):
    fields = {}
    for cid, cfg in conditions().items():
        fields[cid] = {}
        for method, data in blind_fit(forward, inverse, *inputs(cfg)):
            fields[cid][method] = {k: pack(v) for k, v in data.items()}
    return fields


class Probe:
    def __init__(self, forward, name, material):
        self.kind = name
        self.color = torch.tensor(material, dtype=torch.float64)
        slopes = np.zeros_like(SLOPES) if name == "depth_only" else SLOPES
        self.model = forward.relief_update._Splat(torch.tensor(slopes, dtype=torch.float64),
                                                  torch.ones((N, N), dtype=torch.bool), .6)

    def __call__(self, height):
        # Independent horizontal-ray intersection in a horizontally extended row field.
        # Keep this exact only for the declared row-only probes.
        if np.any(height != height[:, :1]):
            raise ValueError("not a row translation")
        if self.kind == "point":
            return np.stack([self.color.numpy()]*2)
        z = torch.tensor(height/G, dtype=torch.float64)
        if self.kind == "mass":
            ij, k = self.model.footprint(z)
            def deposit(f):
                dest = torch.zeros((2, N*N), dtype=torch.float64)
                return dest.scatter_add_(1, ij.flatten(1), f.flatten(1)).reshape(2, N, N)
            return (deposit(k*self.color.reshape(1, -1, 1))/deposit(k)).numpy()
        return self.model.render(z, self.color)[0].numpy()


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def probes(forward):
    fd, sweep = [], []
    for tex, kind in itertools.product(("A", "B"), ("point", "forward", "mass", "depth_only")):
        material = texture(tex)
        render = Probe(forward, kind, material)
        cache = {}
        def image(a, direction, b):
            # Cache the unblurred response, never a ground truth estimated from a fit.
            key = (a, direction)
            if key not in cache:
                cache[key] = render(a*(V if direction == "V" else np.ones_like(Y)))
            return blur(cache[key], b)[CORE]
        for psf in (0, 1):
            zero = image(0., "V", psf)
            physical = blur(np.stack([material]*2), psf)[CORE]
            def loss(x):
                return float(.5*np.mean((x-physical)**2))
            for mode, sign in (("V", 1), ("V", -1), ("DC", 1)):
                for eps in (1.e-2, 1.e-3, 1.e-4):
                    plus, minus = (image(s*sign*eps, mode, psf) for s in (1, -1))
                    deriv = (plus-minus)/(2*eps)
                    fd.append(dict(texture=tex, renderer=kind, psf=psf, mode=mode, sign=sign,
                                   eps_m=eps, rms_dI_per_m=rms(deriv), loss0=loss(zero),
                                   loss_plus=loss(plus), loss_minus=loss(minus),
                                   d_loss_per_m=(loss(plus)-loss(minus))/(2*eps),
                                   d_self_loss_per_m=float(np.mean((plus-zero)**2-(minus-zero)**2)/(4*eps))))
            for j in range(-15, 16):
                a = j/10
                pred = image(a, "V", psf)
                sweep.append(dict(texture=tex, renderer=kind, psf=psf, amplitude_m=a, loss=loss(pred),
                                  self_loss=float(.5*np.mean((pred-zero)**2))))
    return fd, sweep


def csv_bytes(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("ascii")


def as_json(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, indent=2)+"\n").encode()


def artifacts():
    fwd, inv = frozen()
    with torch.no_grad():
        fd, grid = probes(fwd)
    values = predictions(fwd, inv)
    outputs = {"conditions.json": as_json(conditions()), "fields.json": as_json(values),
               "differences.csv": csv_bytes(fd), "scan.csv": csv_bytes(grid)}
    manifest = dict(revision=REV, sources=PINS, python=sys.version.split()[0], numpy=np.__version__,
                    torch=torch.__version__, cpu_threads=[torch.get_num_threads(), torch.get_num_interop_threads()],
                    records=[len(fd), len(grid), sum(len(s) for s in values.values())],
                    files={p: digest(data) for p, data in outputs.items()},
                    experiment_sha256=digest((HERE/"experiment.py").read_bytes()),
                    plan_sha256=digest((HERE/"PLAN.md").read_bytes()))
    return outputs | {"seal.json": as_json(manifest)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seal", action="store_true", help="create new outputs only in an empty run directory")
    args = p.parse_args()
    for name, blob in artifacts().items():
        if args.seal:
            with (HERE/name).open("xb") as stream:
                stream.write(blob)
        elif (HERE/name).read_bytes() != blob:
            raise ValueError("replay mismatch: "+name)
    print("Synthetic arrays and finite differences "+("sealed" if args.seal else "verified"))
