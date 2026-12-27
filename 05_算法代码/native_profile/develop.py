"""One observation at a time. Generate only public E029 A groups and declared variants."""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from hashlib import sha256
import json
from itertools import product
from pathlib import Path
import sys
from time import perf_counter
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码")]
import numpy as np
import pit_forward as pf
from pit_forward import geometry as fg, model as fm
from native_profile import predict, make_geometry
from native_profile.projection import Problem
from native_profile.search import search
from native_profile.geometry import require

PRED = HERE/"development.csv"
CLOCK = HERE/"cost.json"
EXP = np.array([1.7, .61])[:, None, None]
KEYS = ("group", "law", "rotate", "noise", "world")
KS = (.0, .37, 1.)
LAWS = {0.: "lambert", 1.: "ls"}


def archive():
    with (ROOT/"06_实验与结果/records/E029/A.csv").open(encoding="utf-8-sig", newline="") as f:
        refs = {tuple(row[k] for k in KEYS): row["image_sha"] for row in csv.DictReader(f)
                if row["variant"] == "base" and row["method"] == "zero"}
    require(len(refs) == 192, "A archive")
    return refs


def response(p, q, sun, view):
    # Continuous reflectance control assembled directly at independent forward hits.
    n = np.sqrt(1.+p*p+q*q)
    a = (sun[2]-p*sun[0]-q*sun[1])/n
    b = (view[2]-p*view[0]-q*view[1])/n
    require(np.min(a) > 0. and np.min(b) > 0., "light")
    return a/(a+b)**.37


def variant(group, rotate, noise, world):
    """Same native quadrature, texture and underlying innovations as the endpoints."""
    a1, a2 = fg._frames("A")
    pit = fm.truth(group, "P")
    target = dict(P=pit.depth, M=0., F=0., shallow=.1)[world]
    ground = fm.Truth(target, pit.shape)
    images, suns, eyes = [], [], []
    for j, frame in enumerate((a1, a2)):
        sun = fg._rotation(85.)@frame.sun if j == 1 and rotate else frame.sun
        hit = fg._hit(fg._beam("A", j, 2), 0., ground)
        albedo = .4*fm.texture(group, hit.x, hit.y)
        if world == "M":
            _, p, q = fm.profile(hit.x, hit.y, pit.depth, pit.shape)
            albedo *= response(p, q, a1.sun, a1.view)/response(0., 0., a1.sun, a1.view)
        require((albedo > 0.).all() and (albedo < 1.).all(), "albedo")
        image = (albedo*response(hit.zx, hit.zy, sun, frame.view)).mean(axis=(-2, -1))
        images.append(image+noise*fm._noise(group, "A", j, 96))
        suns.append(sun)
        eyes.append(frame.view)
    return np.stack(images), np.stack(suns), np.stack(eyes), pit.shape, target


def case(group, k, rot, noise, world, refs):
    if k == .37:
        return variant(group, rot, noise, world)
    pair = pf.simulate_a(group, world, law=LAWS[k], rotate=rot, noise=noise, sub=2)
    images = pair.images
    code = sha256(np.ascontiguousarray(images, dtype="<f8").tobytes()).hexdigest()
    require(refs[str(group), LAWS[k], str(int(rot)), str(noise), world] == code, "A image")
    return (images, np.stack([v.sun for v in pair.views]), np.stack([v.view for v in pair.views]),
            pair.shape, pf.truth(group, world).depth)


def fixed(inp, k):
    return search(Problem(*inp), fixed=k)


def extract(result):
    return dict(depth=result["depth_m"], score=result["score"], status=result["status"],
                winner=int(result["winner_converged"]), all_ok=int(result["converged"]),
                branches=",".join(result["branches"]), flat=result["flat_status"],
                initial_flat=result["initial_flat_status"], gain=result["log_gain"],
                k_hat=result["exponent"], loss=result["loss"], flat_loss=result["flat_loss"],
                sse=result["sse"], flat_sse=result["flat_sse"], evals=result["evals"],
                normal=result["max_normal"], negative=result["negative_fraction"],
                edge=int(result["at_depth_bound"]), gain_edge=int(result["at_gain_bound"]),
                null_min=result["flat_eigen"][0], null_max=result["flat_eigen"][1])


def peak():
    if sys.platform != "win32":
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)/1024.
    import ctypes as ct
    from ctypes.wintypes import DWORD, HANDLE
    class Info(ct.Structure):
        _fields_ = [("cb", DWORD), ("faults", DWORD), ("peak", ct.c_size_t),
                    ("rest", ct.c_size_t*7)]
    p = Info()
    p.cb = ct.sizeof(p)
    get = ct.windll.kernel32.GetCurrentProcess
    get.restype = HANDLE
    require(ct.windll.psapi.GetProcessMemoryInfo(HANDLE(get()), ct.byref(p), p.cb), "memory")
    return p.peak/2**20


def generate():
    t0 = perf_counter()
    geometry = make_geometry()
    clock = dict(geometry_s=perf_counter()-t0, input_s=0., methods_s=[], controls_s=0.)
    refs = archive()
    rows = []
    for g in range(8):
        for k, r, n, w in product(KS, (False, True), (0., .002), ("P", "M", "F", "shallow")):
            if k != .37 and w == "shallow":
                continue
            t = perf_counter()
            images, sun, view, shape, target = case(g, k, r, n, w, refs)
            inp = (images*EXP, sun, view, shape.w, (shape.cx, shape.cy), geometry)
            require(inp[0].min() > 0., "nonpositive input")
            clock["input_s"] += perf_counter()-t
            t = perf_counter()
            result = predict(*inp)
            clock["methods_s"].append(perf_counter()-t)
            t = perf_counter()
            endpoints = [fixed(inp, exponent) for exponent in (0., 1.)]
            j = int(endpoints[1]["loss"] < endpoints[0]["loss"])
            endpoint = endpoints[j]
            known = fixed(inp, k) if k == .37 else endpoints[int(k)]
            clock["controls_s"] += perf_counter()-t
            row = dict(group=g, law=k, rotate=int(r), noise=n, world=w, truth=target,
                       **extract(result), endpoint_k=j, endpoint_m=endpoint["depth_m"],
                       endpoint_loss=endpoint["loss"], endpoint_ok=int(endpoint["converged"]),
                       known_m=known["depth_m"], known_loss=known["loss"],
                       known_ok=int(known["converged"]), lambert_ok=int(endpoints[0]["converged"]),
                       ls_ok=int(endpoints[1]["converged"]))
            rows.append(row)
        print(g, len(rows), "elapsed", round(perf_counter()-t0, 2),
              "peak MiB", round(peak(), 1), flush=True)
    clock.update(total_s=perf_counter()-t0, peak_MiB=peak())
    require(len(rows) == 320 and len({tuple(r[k] for k in KEYS) for r in rows}) == 320, "roster")
    return rows, clock


def persist(objects, record):
    rows, clock = objects
    if record:
        with PRED.open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        with CLOCK.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(clock, f, indent=2, allow_nan=False)
            f.write("\n")
    with PRED.open(encoding="utf-8", newline="") as f:
        for x, old in zip(rows, csv.DictReader(f), strict=True):
            require(list(x) == list(old), "columns")
            for k, a in x.items():
                if type(a) is float:
                    require(abs(a-float(old[k])) <= 1.e-8, "numeric "+k)
                else:
                    require(("" if a is None else str(a)) == old[k], "field "+k)
    print("verified", len(rows), "single inputs", "wall s", clock["total_s"])


if __name__ == "__main__":
    require(sys.argv[1:] in (["--check"], ["--record"]), "mode")
    record = sys.argv[1] == "--record"
    require(not record or not (PRED.exists() or CLOCK.exists()), "existing records")
    persist(generate(), record)
