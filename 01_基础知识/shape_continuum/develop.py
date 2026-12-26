"""E019 fixed development replay. CPU single thread, no inputs for seeds, groups or paths."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import csv
from fractions import Fraction as F
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/n) for n in ("01_基础知识", "04_月球数据", "05_算法代码")]
import numpy as np
from shape_evidence import estimate as baseline
from shape_evidence.outer import outer
from shape_evidence.support import T, CENTERS, INNER, RING

from shape_continuum import estimate, FAMILIES, SUPPLEMENT
from guarded_relief import verify_optimum
from paired_relief import generate
from changes import extra
from audit import require, check, replay, warm, CHOICES

METHODS = ("box", "annulus", *FAMILIES)


# Same current-process measurement as shape_evidence/develop.py.
def peak_bytes():
    if sys.platform == "win32":
        import ctypes as c
        from ctypes.wintypes import DWORD, HANDLE
        class ProcessMemory(c.Structure):
            _fields_ = [("cb", DWORD), ("faults", DWORD)] + [(k, c.c_size_t) for k in
                        ("peak", "working", "a", "b", "c", "d", "page", "peak_page")]
        mem = ProcessMemory()
        mem.cb = c.sizeof(mem)
        current = c.windll.kernel32.GetCurrentProcess
        current.restype = HANDLE
        get = c.windll.psapi.GetProcessMemoryInfo
        get.argtypes = [HANDLE, c.POINTER(ProcessMemory), DWORD]
        require(get(current(), c.byref(mem), mem.cb), "memory measurement")
        return mem.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == "darwin" else 1024)


def predict_pair(codes, initial, methods=METHODS):
    start = perf_counter()
    lo, hi = outer(codes).envelope_m()
    time = {"outer": perf_counter()-start}
    answers = {}
    for family in methods:
        start = perf_counter()
        fn = baseline if family in ("box", "annulus") else estimate
        try:
            answers[family] = fn(initial, lo, hi, family=family)
        except ValueError as exc:
            if str(exc) != "no compatible continuous shape":
                raise
            answers[family] = None
        time[family] = perf_counter()-start
    return lo, hi, answers, time


def delta(grid):
    return grid[:, [12, 20, 8, 24, 4, 28]]-grid[:, 16:17]


def read(grid, i):
    return int(grid[INNER[i]].sum())*216-int(grid[RING[i]].sum())*13


def grade(group, scene, lo, hi, answers):
    z = np.int64(scene["initial_m"]*T)
    actual = np.int64(scene["truth_m"]*T)
    require((lo*T <= actual) & (actual <= hi*T), "outside box")
    i = CENTERS.index(tuple(scene["metadata"]["center_xy"]))
    true = actual-z
    t = read(true, i)
    require(t != 0, "zero denominator")
    sign = 1 if t > 0 else -1
    layer = scene["level"].split("_")[0]
    old = delta(true)
    old99 = old[:, ::2]+old[:, 1::2]
    memberships = {}
    rows = []
    for family, result in answers.items():
        out = dict(group=group, level=scene["level"], family=family)
        if family in CHOICES:
            for kind in CHOICES[family]:
                if kind not in memberships:
                    memberships[kind] = i in replay(z, actual, actual, kind, sign)
            if not any(memberships[k] for k in CHOICES[family]):
                require((group == "new2" and family in ("core", "bands")) or
                        (group.startswith("new") and family in SUPPLEMENT), "uncovered registered case")
                out.update(status="outside" if result else "outside_empty")
                rows.append(out)
                continue
        require(result is not None, "empty admissible set")
        if family == "box":
            verify_optimum(result.height_m, z/T, lo, hi, name="direct1")
        else:
            require((sign, i) in result.support.branches, "lost center/sign")
        v = np.int64(result.height_m*T)-z
        dv = delta(v)
        m = read(v, i)
        ratio = F(m, t)
        require((v >= np.minimum(0, true)) & (v <= np.maximum(0, true)), "point")
        require((dv >= np.minimum(0, old)) & (dv <= np.maximum(0, old)), "contrast")
        if family != "box":
            require(result.guaranteed_fraction is not None and
                    result.guaranteed_fraction <= ratio <= 1, "true center")
        moved = int(np.count_nonzero(v))
        if layer in ("null", "flat") or ((lo*T <= z) & (z <= hi*T)).all():
            require(not moved, "plane admitted but moved")
        gain = int(abs(v).sum())
        edge = int(abs(dv).sum())
        gain99 = abs(old99)-abs(old99-dv[:, ::2]-dv[:, 1::2])
        ok = (gain*50 >= 1089*T and moved*20 >= 1089 and edge*100 >= 198*T and 4*ratio >= 1)
        out.update(status="valid", sign=result.signs[0] if len(result.signs) == 1 else 0,
                   centers=len(result.centers_xy or ()) or "", halves=" ".join(result.halves),
                   ratio_bound="" if result.guaranteed_fraction is None else str(result.guaranteed_fraction),
                   true_ratio=str(ratio), moved=moved, height_m=str(F(gain, 1089*T)),
                   edge_m=str(F(edge, 198*T)), center_m=str(F(abs(t)-abs(t-m), 2808*T)),
                   symmetric_m=str(F(int(gain99.sum()), 198*T)), worse99=int((gain99 < 0).sum()),
                   joint=int(ok), sha256=sha256(result.height_m.astype("<f8").tobytes()).hexdigest())
        rows.append(out)
    return rows


def cases():
    for group in range(4):
        for scene in generate(bytes(range(32)), group):
            yield str(group), scene
    yield from extra()


def run(methods=METHODS):
    warm()
    times, rows = [], []
    for group, scene in cases():
        initial = scene["initial_m"]
        lo, hi, answers, ms = predict_pair(scene["codes"], initial, methods)
        start = perf_counter()
        check(np.int64(initial*T), np.int64(lo*T), np.int64(hi*T),
              {k: v for k, v in answers.items() if v is not None})
        ms["audit"] = perf_counter()-start
        times.append(ms)
        rows.extend(grade(group, scene, lo, hi, answers))
        require(peak_bytes() <= 800_000_000, "memory")
        if len(times) % 8 == 0 or len(times) == 44:
            print(len(times), "scenes", flush=True)
    require(len(rows) == 44*len(methods) and "torch" not in sys.modules, "scope")
    for label, batch in (("development", times[:32]), ("extra", times[32:])):
        for k in times[0]:
            ms = [t[k]*1000 for t in batch]
            print(label, k, "median/max/sum ms", *(round(v, 2) for v in (median(ms), max(ms), sum(ms))))
    print("peak bytes", peak_bytes())
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--record"], ["--extra"], ["--extra", "--record"]),
            "usage: develop.py [--extra] [--record]")
    extra_run = "--extra" in sys.argv
    content = run(SUPPLEMENT if extra_run else METHODS)
    path = HERE/("additional.csv" if extra_run else "development.csv")
    if "--record" in sys.argv:
        with path.open("xb") as file:
            file.write(content)
    else:
        require(content == path.read_bytes(), "different record")
    print("OK", sha256(content).hexdigest())
