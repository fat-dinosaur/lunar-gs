"""Fixed public development replay. No input arguments for seed, groups, scene or paths."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
from time import perf_counter
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/n) for n in ("01_基础知识", "04_月球数据", "05_算法代码")]

import numpy as np
from paired_relief import generate
from guarded_relief import verify_optimum
from shape_evidence import estimate, CENTERS, PARAMS, SIGNS
from shape_evidence.outer import outer, from_outer
from shape_evidence.support import T, U, INNER, RING
from audit import require, audit_shapes, audit_action

METHODS = ("box", "signed", "annulus", "registered", "marginal", "intervals")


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


def probes(initial, lo, hi):
    a, b = ((h[16, [7, 25]]-initial[16, [7, 25]])*T for h in (lo, hi))
    size = int((b-a).sum())
    sign = 1 if a.sum() > 0 else -1 if b.sum() < 0 else 0
    if sign < 0:
        a, b = -b, -a
    half = 0
    if sign:
        half = -1 if a[0]-b[1] > -20*U else 1 if b[0]-a[1] < 20*U else 0
    require(size >= 40*U or (sign and half), "narrow probes did not determine branch")
    return size, sign, half


def predict_all(codes, initial):
    # Scene boundary. Only the two public arrays, one pair per call.
    start = perf_counter()
    link = outer(codes)
    a, b = link.envelope_m()
    probe = probes(initial, a, b)
    timing = {"scan": perf_counter()-start}
    outputs = {}
    for family in METHODS:
        start = perf_counter()
        if family == "intervals":
            outputs[family] = from_outer(initial, link, family=family)
        else:
            outputs[family] = estimate(initial, a, b, family=family)
        timing[family] = perf_counter()-start
    return link, probe, outputs, timing


def delta(h):
    return h[:, [12, 20, 8, 24, 4, 28]] - h[:, [16]]


def read(h, center):
    return int(h[INNER[center]].sum())*216 - int(h[RING[center]].sum())*13


def digest(data):
    return sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def grade(group, scene, link, probe, results):
    # Only called once all methods have returned and their supports were replayed.
    initial, truth = scene["initial_m"], scene["truth_m"]
    a, b = link.envelope_m()
    require((a <= truth) & (truth <= b), "box coverage")
    meta = scene["metadata"]
    x, y = meta["center_xy"]
    i = CENTERS.index((x, y))
    u, w = meta["satellite_xy"]
    key = (int(meta["shape"] == "square"), meta["radius_m"], meta["cap_radius_m"],
           meta["main_weight_64"], u-x, w-y, meta["satellite_radius_m"])
    j = PARAMS.index(key)
    h = ((truth-initial)*T).astype(np.int64)
    t = read(h, i)
    sign = 1 if t > 0 else -1
    size, pol, half = probe
    require(pol in (0, sign) and half*(x-16) >= 0, "false probe certificate")
    old = delta(h)
    base_average = old[:, ::2]+old[:, 1::2]
    report = []
    for family, rec in results.items():
        if family == "box":
            require(verify_optimum(rec.height_m, initial, a, b, name="direct1"), "original q=1")
        if rec.signs:
            require(sign in rec.signs, "missing polarity")
        if rec.centers_xy:
            require((sign, i) in rec.support.branches, "missing true center")
        if rec.candidates is not None:
            require(rec.support.mask[SIGNS.index(sign), i, j], "missing actual parameter tuple")
        v = ((rec.height_m-initial)*T).astype(np.int64)
        require((v >= np.minimum(0, h)) & (v <= np.maximum(0, h)), "point error")
        dv = delta(v)
        require((dv >= np.minimum(0, old)) & (dv <= np.maximum(0, old)), "edge error")
        avg = dv[:, ::2]+dv[:, 1::2]
        g99 = abs(base_average)-abs(base_average-avg)
        moved = int(np.count_nonzero(v))
        if scene["level"].startswith("null"):
            require(moved == 0, "null movement")
        m = read(v, i)
        ratio = Fraction(m, t)
        if rec.guaranteed_fraction is not None:
            require(rec.guaranteed_fraction <= ratio <= 1, "uncertified true contrast")
        if family in ("registered", "intervals") and len(rec.signs) == 1:
            bound = Fraction(99, 460)
            if any(axis.startswith("x") for axis in rec.halves):
                bound = Fraction(157, 460)
            elif rec.halves:
                bound = Fraction(279, 920)
            require(rec.guaranteed_fraction >= bound, "prior lower bound")
        gain = int(abs(v).sum())
        pair = int(abs(dv).sum())
        ok = gain*50 >= T*1089 and moved*20 >= 1089 and pair*100 >= T*198 and 4*ratio >= 1
        mask = rec.support.mask
        report.append(dict(
            group=group, level=scene["level"], family=family,
            sign=rec.signs[0] if len(rec.signs) == 1 else 0,
            centers=len(rec.centers_xy) if rec.centers_xy else "",
            xy=" ".join(f"{cx}.{cy}" for cx, cy in rec.centers_xy or ()),
            halves=" ".join(rec.halves), keys=rec.candidates,
            keys_sha256=digest(mask) if mask is not None else "",
            ratio_bound=str(rec.guaranteed_fraction) if rec.guaranteed_fraction is not None else "",
            probe_width_256=size//(T//256), probe_sign=pol, probe_half=half,
            multi_cells=sum(len(point)>1 for row in link.rows for point in row),
            moved=moved, gain_m=str(Fraction(gain, T*1089)), pair_gain_m=str(Fraction(pair, T*198)),
            symmetric_gain_m=str(Fraction(int(g99.sum()), T*198)), worse99=int((g99 < 0).sum()),
            true_ratio=str(ratio), center_gain_m=str(Fraction(abs(t)-abs(t-m), T*2808)),
            meets=int(ok), height_sha256=digest(rec.height_m.astype("<f8"))))
    return report


def run():
    times, rows = [], []
    for group in range(4):
        for scene in generate(bytes(range(32)), group):
            pair = scene["codes"], scene["initial_m"]
            link, probe, results, timing = predict_all(*pair)
            start = perf_counter()
            audit_shapes(pair[1], link, results["registered"], results["intervals"])
            for rec in results.values():
                audit_action(pair[1], rec)
            timing["audit"] = perf_counter()-start
            times.append(timing)
            rows.extend(grade(group, scene, link, probe, results))
            require(peak_bytes() < 600_000_000, "peak memory")
        print("audited group", group, flush=True)
    require(len(rows) == 32*len(METHODS) and "torch" not in sys.modules, "scope")
    for k in times[0]:
        sec = [d[k] for d in times]
        print(k, "median/max/total ms", *(round(s*1000, 2) for s in (median(sec), max(sec), sum(sec))))
    print("peak working set bytes", peak_bytes())
    data = StringIO()
    writer = csv.DictWriter(data, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return data.getvalue().encode()


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--record"]), "usage: develop.py [--record]")
    table = run()
    path = HERE/"development.csv"
    if sys.argv[1:]:
        with path.open("xb") as file:
            file.write(table)
    else:
        require(path.read_bytes() == table, "record changed")
    print("OK", sha256(table).hexdigest())
