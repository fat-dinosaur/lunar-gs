"""Only the four public E025 development groups. No flexible key or seed."""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from collections import Counter
import csv
from pathlib import Path
import sys
from time import perf_counter
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / f) for f in ("04_月球数据", "05_算法代码", "06_实验与结果/reviews/R105")]
import numpy as np
import relief_fission as rf
from guarded_detail.operators import metrics, need
from morph_linear.local_metric import gram, inner
from midpoint_innovation import METHODS, _evaluate, predict
from shape import summarise

TABLE = HERE / "development.csv"
TOL = 1.e-10


def score(g, case, name, maps, info):
    x, b, z = case["x"], maps["plane"], maps["update"]
    wx = gram(x)
    losses = metrics(np.stack([b-x, z-x]))
    gain = losses[0]-losses[1]
    a0 = summarise(x, b)
    a, v = a0["truth_detail_rms_m"], a0["aligned_detail_m"]
    u = summarise(x, z)["aligned_detail_m"]
    j, gap = inner(wx, z-b), inner(wx, x-(b+z)/2)
    np.testing.assert_allclose([a*a, a*(u-v), a*(a-(v+u)/2)],
                               [inner(wx,x), j, gap], atol=1.e-12, rtol=TOL)
    observed = [*gain, u-v, abs(a-v)-abs(a-u)]
    lower = [*info["lb"], info["B_gain_lb_m"], info["amp_gain_lb_m"]]
    moved = int(info["moved"])
    if not moved:
        need(np.array_equal(b, z) and lower == [0.]*4, "stop")
    margin = np.array(observed)-lower
    over = bool(np.min(margin) < -TOL or a > info["A_upper_m"]+TOL or
                j < info["alignment_lb"]-TOL or (moved and gap < info["gap_lb"]-TOL))
    eff = bool((gain > 1.e-8).all() and (gain >= .01*losses[0]).all())
    query = [inner(wx, x-q) for q in maps.get("queries", [])]
    bound = info.get("query_bounds", [])
    miss = any(val < lb-TOL for val, lb in zip(query, bound, strict=True))
    q0, q1 = (query+[None, None])[:2]
    l0, l1 = (bound+[None, None])[:2]
    n0, n1 = (info.get("active", [])+[None, None])[:2]
    return dict(group=g, regime=case["regime"], family=case["family"], method=name,
                moved=moved, why=info["why"], effective=int(eff),
                mm=int(eff and lower[3] >= .001), over=int(over), query_miss=int(miss),
                degraded=int(min(observed) < -TOL), loss0=losses[0, 0], loss1=losses[0, 1],
                gain0=gain[0], gain1=gain[1], lb0=lower[0], lb1=lower[1],
                A=a, A_upper=info["A_upper_m"], B0=v, B_gain=observed[2], B_lb=lower[2],
                amp_gain=observed[3], amp_lb=lower[3], J=j, J_lb=info["alignment_lb"],
                G=gap, G_lb=info["gap_lb"], best_risk=info["max_risk"],
                best_G=info["max_gap"], active0=n0, active1=n1, signed=info.get("signed_count"),
                K_lb=info.get("K_lower"), G0=q0, lower0=l0, G1=q1, lower1=l1,
                lo=info["interval"][0], hi=info["interval"][1])


def peak():
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.
    import ctypes as ct
    from ctypes.wintypes import DWORD, HANDLE
    class Info(ct.Structure):
        _fields_ = [("cb", DWORD), ("faults", DWORD), ("peak", ct.c_size_t),
                    ("rest", ct.c_size_t*7)]
    p = Info()
    p.cb = ct.sizeof(p)
    get = ct.windll.kernel32.GetCurrentProcess
    get.restype = HANDLE
    need(ct.windll.psapi.GetProcessMemoryInfo(HANDLE(get()), ct.byref(p), p.cb), "memory")
    return p.peak/2**20


def run():
    rows, elapsed = [], []
    times = {m: [] for m in METHODS}
    for g in range(4):
        cases = rf.generate(bytes(range(32)), g)
        need(len(cases) == 8, "group")
        for case in cases:
            y = case["y"]
            start = perf_counter()
            out = _evaluate(y, METHODS)
            elapsed.append(perf_counter()-start)
            # Separate warm API invocations, only the eight scenes of group zero.
            if g == 0:
                for m in METHODS:
                    start = perf_counter()
                    maps, _ = predict(y, method=m)
                    times[m].append(perf_counter()-start)
                    need(np.array_equal(out[m][0]["update"], maps["update"]), "single API")
            for prefix in ("", "soft_"):
                p, q = [out[prefix+k] for k in ("origin", "moving")]
                need(np.array_equal(p[0]["queries"], q[0]["queries"]), "unpaired query")
            rows.extend(score(g, case, m, *out[m]) for m in METHODS)
    keys = {(r["group"], r["family"], r["regime"], r["method"]) for r in rows}
    need(len(keys) == len(rows) == 160, "row coverage")
    print("peak working set MiB", round(peak(), 1))
    print("shared cold s, warm mean s", elapsed[0], np.mean(elapsed[1:]))
    print("warm per API s", {m: round(float(np.mean(ts)), 5) for m, ts in times.items()})
    return rows


def show(rows):
    for m in METHODS:
        sub = [r for r in rows if r["method"] == m]
        stats = [sum(r[k] for r in sub) for k in
                 ("moved", "effective", "mm", "over", "query_miss", "degraded")]
        bad = {(r["group"], r["regime"]) for r in sub if r["over"] or r["query_miss"]}
        print(m, dict(Counter(r["why"] for r in sub)), stats, "bad group-regime", len(bad))
        print("  unconditional means", [float(np.mean([r[k] for r in sub])) for k in
                                         ("gain0", "gain1", "B_gain", "amp_gain", "amp_lb")])
        for r in sub:
            if r["moved"]:
                print(" ", r["group"], r["regime"], r["family"], r["amp_gain"], r["amp_lb"])
    for prefix in ("", "soft_"):
        left, right = [[r for r in rows if r["method"] == prefix+k] for k in ("origin", "moving")]
        for k in ("lower0", "lower1", "best_G"):
            pairs = [(u[k], v[k]) for u, v in zip(left, right, strict=True) if u[k] is not None]
            if pairs:
                x, y = np.array(pairs).T
                print(prefix, k, len(pairs), "wins losses positives", (y>x+TOL).sum(),
                      (y<x-TOL).sum(), (x>TOL).sum(), (y>TOL).sum(),
                      "means, min max diff", x.mean(), y.mean(), (y-x).min(), (y-x).max())


def check(rows):
    with TABLE.open(encoding="utf-8", newline="") as f:
        for r, old in zip(rows, csv.DictReader(f), strict=True):
            need(list(old) == list(r), "columns")
            for k, val in r.items():
                if val is None or isinstance(val, (str, int)):
                    need(old[k] == ("" if val is None else str(val)), k)
                else:
                    need(abs(float(old[k])-val) <= TOL, k)


if __name__ == "__main__":
    need(sys.argv[1:] in (["--record"], ["--check"]), "use --record or --check")
    rows = run()
    show(rows)
    if sys.argv[1] == "--record":
        with TABLE.open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    check(rows)
    print("verified", len(rows), "rows")
