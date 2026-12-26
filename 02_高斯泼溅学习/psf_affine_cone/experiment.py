"""E021 A development only. Fixed in-memory inputs. No folder or seed arguments."""
import os
import sys
from pathlib import Path
from time import perf_counter_ns
import json
import platform

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]/"04_月球数据")]
import numpy as np
from psf_pairs import generate
from psf_affine_cone import interval, comparisons, limit_step, FULL

STRONG = ("step", "mixed", "segments", "crater")
CAL = ((1., 0.), (.75, -.125), (.75, .125), (1.25, -.125), (1.25, .125))
METHODS = ("inflation", "difference", "shared")


def development():
    for group in range(4):
        for r in generate(bytes(range(32)), group):
            z0 = r["ideal_z"]
            noise = r["z"] - z0
            for k, (g, b) in enumerate(CAL):
                z = g*z0+b+noise
                for m in (4, 8):
                    index = slice(8-m, 9+m)
                    yield r["level"], k, r["d"], r["eps"], r["y"][index].copy(), z[index].copy()


def blind(y, z):
    grad = (y[2:] - y[:-2])/2
    err = (z-y)[1:-1]
    denom = grad @ grad
    return float(grad @ (err-err.mean()) / denom) if denom else 0.


def peak_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes as w

        class Counter(ctypes.Structure):
            _fields_ = [("size", w.DWORD), ("faults", w.DWORD), ("peak", ctypes.c_size_t),
                        ("other", ctypes.c_size_t*7)]

        mem = Counter()
        mem.size = ctypes.sizeof(mem)
        read = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        read.argtypes = (w.HANDLE, ctypes.POINTER(Counter), w.DWORD)
        proc = ctypes.WinDLL("kernel32").GetCurrentProcess
        proc.restype = w.HANDLE
        if not read(proc(), ctypes.byref(mem), mem.size):
            raise OSError("cannot measure process memory")
        return mem.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def predicted():
    times, warm = [], {}
    for n in (9, 17):
        const = np.ones(n)/2
        t = perf_counter_ns()
        assert interval(const, const, 2**-28) == FULL
        warm[str(n)] = round((perf_counter_ns()-t)/1e6, 3)
    rows = []
    for level, k, d, e, y, z in development():
        t = perf_counter_ns()
        answer = interval(y, z, e)
        times.append((perf_counter_ns()-t)/1e6)
        trio = comparisons(y, z, e)
        assert answer == trio[-1]
        proposal = blind(y, z)
        details = []
        for lo, hi in trio:
            step = limit_step(proposal, (lo, hi))
            details.append((hi-lo, (lo > 0 or hi < 0), lo > d or hi < d,
                            lo*d < 0 and hi*d < 0, step != 0, step*d < 0 or abs(step) > abs(d)))
        rows.append((level, len(y)//2, e, k, abs(d), details, answer[0] < trio[0][0] or answer[1] > trio[0][1],
                     min(z) < 0 or max(z) > 1, proposal*d < 0, abs(proposal) > abs(d), proposal != 0))
    timing = dict(warmup_ms=warm, mean_ms=round(float(np.mean(times)), 4),
                  p95_ms=round(float(np.quantile(times, .95)), 4), max_ms=round(max(times), 4))
    return rows, timing


def summary(rows):
    def cell(values):
        width, direction, miss, wrong, moved, unsafe = np.array(values).T
        return dict(width=round(float(width.mean()), 8), directions=int(direction.sum()),
                    misses=int(miss.sum()), wrong=int(wrong.sum()), moved=int(moved.sum()), unsafe=int(unsafe.sum()))

    return dict(n=len(rows), **{name: cell([r[5][i] for r in rows]) for i, name in enumerate(METHODS)},
                wider=int(sum(r[6] for r in rows)), outside=int(sum(r[7] for r in rows)),
                blind_wrong=int(sum(r[8] for r in rows)), blind_long=int(sum(r[9] for r in rows)),
                blind_moved=int(sum(r[10] for r in rows)))


def study():
    rows, timing = predicted()
    strong = [r for r in rows if r[0] in STRONG]
    assert len(rows) == 2880 and len(strong) == 1920
    total, focus = summary(rows), summary(strong)
    metrics = dict(all=total, strong=focus,
                   levels={key: summary([r for r in rows if r[0] == key]) for key in STRONG+("weak", "flat")},
                   strong_by_gain={str(pair): summary([r for r in strong if r[3] == i])
                                   for i, pair in enumerate(CAL)},
                   strong_by_window={f"m={m},eps=2^-{bits}":
                                     summary([r for r in strong if r[1] == m and r[2] == 2**-bits])
                                     for m in (4, 8) for bits in (10, 28)},
                   strong_by_shift={str(d): summary([r for r in strong if r[4] == d]) for d in (1/64, 1/8, 3/8)})
    passes = dict(safe=not total["wider"] and all(not total[m][k] for m in METHODS
                                                  for k in ("misses", "wrong", "unsafe")),
                  sign=focus["shared"]["directions"] >= .60*len(strong), width=focus["shared"]["width"] <= .30,
                  closure=focus["shared"]["width"] <= .90*focus["difference"]["width"],
                  speed=timing["mean_ms"] <= 25)
    timing["peak_bytes"] = peak_bytes()
    passes["memory"] = timing["peak_bytes"] <= 800_000_000
    return dict(scope="E021 A development only", python=platform.python_version(), numpy=np.__version__,
                timing=timing, targets=passes, metrics=metrics)


if __name__ == "__main__":
    if sys.flags.optimize:
        raise RuntimeError("keep assertions enabled")
    result = study()
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    if not all(result["targets"].values()):
        raise SystemExit(1)
