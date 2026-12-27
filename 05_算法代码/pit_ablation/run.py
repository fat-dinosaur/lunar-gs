"""E029 A-only additive ablation. No invocation of the multiprocess experiment."""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码")]
import numpy as np
from scipy.sparse import vstack
from pit_forward import simulate_a, truth
from pit_inverse import fit
from pit_inverse.optics import Frame, check
from pit_ablation import tangent, lean, diagnostics as diag
from pit_ablation.report import summarize

SCAN = list(product(("lambert", "ls"), (False, True), (0., .002), "PMF"))
MAIN = lean.METHODS[:4]
FIELDS = ("loss", "sse", "normal", "out")
FILE = ROOT/"06_实验与结果/records/E029/A.csv"


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def reference():
    tab = {}
    with FILE.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["variant"] != "base":
                continue
            k = (int(r["group"]), r["law"], int(r["rotate"]), float(r["noise"]), r["world"], r["method"])
            check(k not in tab and r["law"] == r["assumed"] and r["sub"] == "2"
                  and float(r["reg"]) == .001, "external key or setting")
            tab[k] = r
    check(set(tab) == {(g, *s, m) for g in range(8) for s in SCAN for m in fit.ALL},
          "A base roster")
    return tab


def inputs(g, tab):
    batch = []
    for s in SCAN:
        law, rot, noise, w = s
        p = simulate_a(g, w, law=law, rotate=rot, noise=noise, sub=2)
        code = digest(p.images)
        check(all(code == tab[g, *s, m]["image_sha"] for m in fit.ALL), "A input changed")
        batch.append(p)
    return batch


def matrix(ops, pair, d, method):
    if method != "tangent":
        return fit.maps(ops, pair, method, pair.law)
    return vstack([tangent(o, v, d, pair.shape, pair.law)
                   for o, v in zip(ops, pair.views, strict=True)]).tocsr()


def equal(a, b, stats):
    check(a.shape == b.shape, "matrix shape")
    err = diag.maxabs((a-b).data)
    check(err < 2.e-13, "matrix replication")
    stats["max_matrix_delta"] = max(stats["max_matrix_delta"], err)


def fit_group(batch, audit, *, detailed, width):
    """No group/label access. detailed only adds diagnostics and the height comparator."""
    cells = lean.batch_inputs(batch)
    pair = batch[0]
    fr = tuple(Frame(v) for v in pair.views)
    y = np.column_stack([fit.pixels(fr, p) for p in batch])
    methods = lean.METHODS if detailed else MAIN
    curves = {m: {key: np.empty((len(fit.DEPTH), len(batch))) for key in FIELDS} for m in methods}
    positions = []
    padded = {m: np.empty_like(curves[m]["loss"]) for m in MAIN if width and m != "tangent"}
    minimal = {m: lean.frames(pair, m) for m in methods} if detailed else {}
    for k, d in enumerate(fit.DEPTH):
        ops = fit.design(fr, pair, d)
        inspect = detailed and d in (-1., 0., 3.)
        if detailed:
            const = vstack([o.gauss.base*.5 for o in ops]).tocsr()
            control = fit.solve(const, np.full((const.shape[0], 1), .2))
            check(control["loss"][0] < 1.e-18, "constant profile")
            audit["flat_loss_max"] = max(audit["flat_loss_max"], float(control["loss"][0]))
        for j, op in enumerate(ops):
            rec, brute = diag.sample(op, pair.shape, d, exhaustive=inspect)
            positions.append(dict(index=k, view=j+1, **rec))
            if brute:
                audit["brute"].append(dict(index=k, view=j+1, **brute))
        for m in methods:
            if detailed:
                parts = [lean.prepare(f, d, pair.shape, m) for f in minimal[m]]
            for cell, ids in enumerate(cells):
                obs = batch[ids[0]]
                a = matrix(ops, obs, d, m)
                if detailed:
                    equal(a, lean.matrix(parts, obs), audit)
                if d == 0. and m != "height":
                    equal(a, fit.maps(ops, obs, "splat_geom", obs.law), audit)
                if m in MAIN:
                    bound, empty = diag.normal_bound(a)
                    audit["normal_bound_max"][m] = max(audit["normal_bound_max"][m], bound)
                    audit["empty_range"][0] = min(audit["empty_range"][0], empty)
                    audit["empty_range"][1] = max(audit["empty_range"][1], empty)
                    if inspect and cell == 0:
                        audit["spectra"].append(dict(index=k, method=m, **diag.spectrum(a)))
                sol = fit.solve(a, y[:, ids])
                for key in FIELDS:
                    curves[m][key][k, ids] = sol[key]
                if m in padded:
                    # No extra observations. Fill only the registered six positions.
                    rhs = np.zeros((len(y), width), order="F")
                    slots = np.arange(6)*(width//12)+(width//2)*int(obs.law == "ls")
                    rhs[:, slots] = y[:, ids]
                    padded[m][k, ids] = fit.solve(a, rhs)["loss"][slots]
    return curves, positions, padded


def check_width(g, width, padded, curves, tab):
    same = {m: sum(digest(loss[:, j]) == tab[g, *s, m]["curve_sha"]
                   for j, s in enumerate(SCAN)) for m, loss in padded.items()}
    delta = max(diag.maxabs(curves[m]["loss"]-p) for m, p in padded.items())
    return dict(group=g, width=width, per_method=len(SCAN), matched=same, max_delta=delta)


def finish(g, curves, tab, audit):
    picks = {}
    for m, val in curves.items():
        grid = val["loss"]
        pred, k, edge = fit.minimize(fit.DEPTH, grid)
        gap = np.partition(grid, 1, axis=0)[1]-grid.min(axis=0)
        for j, s in enumerate(SCAN):
            h = int(k[j])
            stats = {key: float(val[key][h, j]) for key in FIELDS}
            if m != "tangent":
                old = tab[g, *s, m]
                check(int(old["index"]) == h and int(old["edge"]) == int(edge[j]), "winner")
                for key, v in dict(depth=float(pred[j]), **stats).items():
                    delta = abs(v-float(old[key]))
                    check(delta <= 1.e-9, "winner field "+key)
                    audit["max_archive_delta"][key] = max(audit["max_archive_delta"][key], delta)
                audit["curve_total"][m] += 1
                audit["curve_same"][m] += int(old["curve_sha"] == digest(grid[:, j]))
            picks[j, m] = dict(depth=float(pred[j]), index=h, edge=int(edge[j]), gap=float(gap[j]),
                               curvature=float(grid[h-1,j]+grid[h+1,j]-2*grid[h,j])
                               if 0 < h < len(grid)-1 else "", **stats)
    rows = []
    for j, s in enumerate(SCAN):
        law, r, n, world = s
        target = truth(g, world).depth
        row = dict(group=g, law=law, rotate=int(r), noise=n, world=world, truth_m=target)
        for m in MAIN:
            a = picks[j, m]
            for key, val in a.items():
                row[m+"_"+key] = val
        for m in fit.ALL:
            if m not in MAIN:
                row[m+"_depth"] = float(tab[g, *s, m]["depth"])
        rows.append(row)
    return rows


def benchmark(batch, curves):
    """Warm start once per path, then three interleaved runs. No sharing between methods."""
    times = {m: [] for m in lean.METHODS}
    for rep in (-1, 0, 1, 2):
        order = list(lean.METHODS)
        if rep >= 0:
            shift = 2*rep
            order = order[shift:]+order[:shift]
        for m in order:
            depth, h, loss, buckets = lean.standalone(batch, m)
            ref = curves[m]["loss"]
            v, idx, _ = fit.minimize(fit.DEPTH, ref)
            check(np.array_equal(idx, h) and diag.maxabs(depth-v) < 1.e-9 and
                  diag.maxabs(loss-ref) < 1.e-10, "standalone replication")
            if rep >= 0:
                times[m].append(buckets)
        print("standalone pass", rep, flush=True)
    return times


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
    check(ct.windll.psapi.GetProcessMemoryInfo(HANDLE(get()), ct.byref(p), p.cb), "memory")
    return p.peak/2**20


def run(trial):
    t0 = perf_counter()
    tab = reference()
    audit = dict(archive_sha_lf=sha256(FILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                 max_archive_delta=dict.fromkeys(("depth", *FIELDS), 0.), max_matrix_delta=0.,
                 fixture=diag.fixture(), flat_loss_max=0., spectra=[], brute=[], width_checks=[],
                 empty_range=[1681, 0],
                 normal_bound_max=dict.fromkeys(MAIN, 0.),
                 curve_total=dict.fromkeys(lean.METHODS, 0), curve_same=dict.fromkeys(lean.METHODS, 0))
    clock = dict(input_and_hash_s=[], fit_with_checks_s=[],
                 order=["total_s", "pack_s", "geometry_s", "photometry_s", "solve_s", "frames_s"])
    rows, geometry = [], []
    for g in range(1 if trial else 8):
        t = perf_counter()
        batch = inputs(g, tab)
        clock["input_and_hash_s"].append(perf_counter()-t)
        t = perf_counter()
        width = {0: 24, 4: 12}.get(g, 0)
        curves, positions, padded = fit_group(batch, audit, detailed=g == 0, width=width)
        if width:
            audit["width_checks"].append(check_width(g, width, padded, curves, tab))
            print("padding check", audit["width_checks"][-1], flush=True)
        rows.extend(finish(g, curves, tab, audit))
        geometry.extend(dict(group=g, **rec) for rec in positions)
        clock["fit_with_checks_s"].append(perf_counter()-t)
        check(peak() < 950., "memory guard")
        print("group", g, "s", round(perf_counter()-t, 2), "peak MiB", round(peak(), 1),
              "matching curves", audit["curve_same"], flush=True)
        if not g and not trial:
            t = perf_counter()
            clock["runs"] = benchmark(batch, curves)
            clock["benchmark_s"] = perf_counter()-t
    clock.update(total_s=perf_counter()-t0, peak_MiB=peak())
    check(clock["peak_MiB"] < 950., "memory")
    if trial:
        print(audit["max_archive_delta"], audit["max_matrix_delta"], audit["fixture"])
        return {}
    check({(r["group"], r["law"], r["rotate"], r["noise"], r["world"]) for r in rows} ==
          {(g, *s) for g in range(8) for s in SCAN}, "input keys")
    check({(r["group"], r["view"], r["index"]) for r in geometry} ==
          set(product(range(8), (1, 2), range(33))), "geometry keys")
    check(all(np.isfinite(v) for r in rows+geometry for v in r.values() if not isinstance(v, str)),
          "nonfinite audit values")
    agg = summarize(rows, geometry)
    print("worlds", agg["worlds"], flush=True)
    return {"predictions.csv": rows, "locations.csv": geometry, "checks.json": audit,
            "summary.json": agg, "timing.json": clock}


def compare(x, y):
    if isinstance(x, dict):
        check(x.keys() == y.keys(), "field mismatch")
        for key in x:
            compare(x[key], y[key])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            compare(a, b)
    elif isinstance(x, (float, np.floating)):
        check(np.isclose(x, float(y), rtol=1.e-8, atol=1.e-10), "value mismatch")
    else:
        check(str(x) == str(y), "categorical mismatch")


def save(objects, record):
    if record:
        for key, obj in objects.items():
            check(not (HERE/key).exists(), "record exists")
            json.dumps(obj, allow_nan=False)
    for name, obj in objects.items():
        path = HERE/name
        if record:
            with path.open("x", encoding="utf-8", newline="") as f:
                if name.endswith(".csv"):
                    w = csv.DictWriter(f, fieldnames=list(obj[0]), lineterminator="\n")
                    w.writeheader()
                    w.writerows(obj)
                else:
                    json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
                    f.write("\n")
        if name != "timing.json" or record:
            with path.open(encoding="utf-8", newline="") as f:
                old = list(csv.DictReader(f)) if name.endswith(".csv") else json.load(f)
                compare(obj, old)
            print("verified", name)


if __name__ == "__main__":
    check(sys.argv[1:] in (["--trial"], ["--record"], ["--check"]), "mode")
    result = run(sys.argv[1] == "--trial")
    save(result, sys.argv[1] == "--record")
