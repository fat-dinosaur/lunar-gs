"""Run from the repository root. By default recompute and check the retained records."""
import os
from pathlib import Path
import sys
import json
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np

from surface_transport import push, ray
from surface_transport.checks import check, maxabs, split_stencil
from surface_transport.envelope import envelope
from surface_transport.fixtures import Analytic, build, perturb, views


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def normals(jet):
    v = np.column_stack((-jet[:, 1:3, 0], np.ones(len(jet))))
    return v/np.linalg.norm(v, axis=1, keepdims=True)


def ground(name, field):
    p = np.stack(np.meshgrid(np.linspace(-2., 2., 65), np.linspace(-1.5, 1.5, 49)), axis=-1)
    p = p.reshape(-1, 2)
    ref = Analytic(name).jets(p)[0]
    a = field.jets(p)[0]
    angle = np.degrees(2*np.arcsin(np.linalg.norm(normals(a) - normals(ref), axis=1)/2))
    return dict(height_rms_m=rms(a[:, 0, 0] - ref[:, 0, 0]), normal_rms_deg=rms(angle),
                albedo_rms=rms(a[:, 0, 1] - ref[:, 0, 1]), max_jet=maxabs(a - ref))


def both(method, field, n, **kw):
    t = perf_counter()
    a = [method(field, camera, n, **kw) for camera in views]
    elapsed = perf_counter() - t
    out = {k: np.stack([v[k] for v in a]) for k in ("image", "jvp") if k in a[0]}
    return out, elapsed


def representation():
    table, times, refgap = {}, {}, {}
    for name in ("saddle", "smooth", "short"):
        ref = Analytic(name)
        target = both(ray, ref, 24)[0]["image"]
        refgap[name] = maxabs(target - both(ray, ref, 12)[0]["image"])
        for kernel in ("gaussian", "cubic"):
            for order in (1, 2):
                key = f"{name}/{kernel}{order}"
                t = perf_counter()
                f = build(name, kernel, order)
                setup = perf_counter() - t
                g = ground(name, f)
                guard = envelope(f)
                if min(guard[k] for k in ("J_min", "sun_numerator_min", "edge_margin_m", "rho_min")) <= 0:
                    raise ArithmeticError((key, guard))
                if name == "saddle" and order == 2 and g["max_jet"] > 1e-10:
                    raise ArithmeticError((key, g))
                a, ta = both(push, f, 8)
                low, tl = both(ray, f, 12)
                b, tb = both(ray, f, 24)
                p, r = a["image"], b["image"]
                table[key] = dict(**g, bounds=guard, ray_truth_rmse=rms(r - target),
                                  ray_truth_absmax=maxabs(r - target),
                                  ray_truth_by_view=[rms(v) for v in r - target],
                                  push_truth_rmse=rms(p - target), push_ray_rmse=rms(p - r),
                                  ray12_24_rmse=rms(low["image"] - r),
                                  ray12_24_absmax=maxabs(low["image"] - r))
                times[key] = dict(setup_s=setup, push8_s=ta, ray12_s=tl, ray24_s=tb)
                print(key, "ok", flush=True)
    return dict(cases=table, analytic_12_24_absmax=refgap), times


def convergence():
    field, d = build("smooth", "gaussian", 2), perturb()
    times = {}
    reference, times["ray24"] = both(ray, field, 24, direction=d)
    data = {}
    for method, n, ny in [(ray, 12, None), (ray, 4, None), (ray, 8, None),
                          *((push, n, None) for n in (2, 4, 8, 16, 32)),
                          (push, 8, 32), (push, 32, 8)]:
        key = method.__name__ + str(n) + ("" if ny is None else f"y{ny}")
        kw = {} if ny is None else {"ny": ny}
        out, times[key] = both(method, field, n, direction=d, **kw)
        data[key] = {k: {"rmse": rms(v - reference[k]), "absmax": maxabs(v - reference[k])}
                     for k, v in out.items()}
    return data, times


def compare(x, y):
    if type(x) is not type(y):
        raise TypeError((type(x), type(y)))
    if isinstance(x, dict):
        if x.keys() != y.keys():
            raise KeyError(x.keys() ^ y.keys())
        return max((compare(x[k], y[k]) for k in x), default=0.)
    if isinstance(x, list):
        return max((compare(a, b) for a, b in zip(x, y, strict=True)), default=0.)
    if isinstance(x, float):
        if not np.isfinite([x, y]).all():
            raise ArithmeticError("nonfinite replay")
        return abs(x - y)
    if x != y:
        raise ValueError((x, y))
    return 0.


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--record"], ["--unit"]):
        raise SystemExit("run.py [--record | --unit]")
    t0 = perf_counter()
    units = check()
    print("split-stencil regression max", split_stencil())
    if "--unit" in sys.argv:
        print(json.dumps(units, indent=2, allow_nan=False))
        raise SystemExit
    rep, t1 = representation()
    conv, t2 = convergence()
    result = dict(units=units, representation=rep, convergence=conv)
    times = dict(numpy=np.__version__, representation_pair_s=t1, convergence_pair_s=t2,
                 full_run_s=perf_counter() - t0)
    if "--record" in sys.argv:
        for filename, doc in (("results.json", result), ("cost.json", times)):
            with (HERE/filename).open("x", encoding="utf-8", newline="\n") as dst:
                dst.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    else:
        gap = compare(result, json.loads((HERE/"results.json").read_text(encoding="utf-8")))
        if not np.isfinite(gap) or gap > 1e-10:
            raise ArithmeticError(gap)
        print("maximum absolute replay difference", gap)
    print("seconds", times["full_run_s"])
