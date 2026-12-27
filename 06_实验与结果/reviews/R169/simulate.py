"""R169 only. Draw independent native integer pixels; never synthesize the Pearson scores."""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import itertools
import math
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from theory import CASES, METRICS, reference

HERE = Path(__file__).resolve().parent
N, BATCH = 524288, 4096
PTS = ((0, 0), (10, 0), (0, 10))
FIELDS = ("T1", "T2", "V1", "V2", "F1", "F2")  # fresh validation F
SIGNAL = {"0": np.zeros(3), "e": np.array([1., -1., 0.])/np.sqrt(2.),
          "f": np.array([1., 1., -2.])/np.sqrt(6.)}
SIGNAL["-e"] = -SIGNAL["e"]


def support(rail, field, point, shift):
    """Key=(replicate, image, row, column). Four half-pixel bilinear weights all 1/4."""
    x, y = PTS[point]
    if field[1] == "2":
        x += 3 if rail == "A" else shift
    if field[0] != "T":
        x += 3
    return tuple((int(field[0] == "F"), rail, y+j, x+i) for j in range(2) for i in range(2))


def layout(case):
    _, shift, a, b, c = case
    keys = [[[[*support(rail, field, point, shift)] for point in range(3)]
             for field in FIELDS] for rail in "AB"]
    unique = sorted({p for im in keys for field in im for cell in field for p in cell})
    address = {p: i for i, p in enumerate(unique)}
    indices = np.array([[[[address[p] for p in cell] for cell in field]
                         for field in im] for im in keys])
    # A shared pixel has a single deterministic signal in one underlying native image.
    means = {}
    for rail, field, name in (("A", "T2", a), ("B", "T2", b), ("B", "V1", c)):
        if name == "0":
            continue  # no signal assignment on the possibly overlapping pure-noise blocks
        for point in range(3):
            for _, track, row, col in support(rail, field, point, shift):
                key = (track, row, col)
                assert key not in means
                means[key] = .5*SIGNAL[name][point]
    # Fresh probes duplicate signals at identical coordinates but no noise realizations.
    mu = np.array([means.get(p[1:], 0.) for p in unique])
    assert indices.shape == (2, 6, 3, 4)
    assert np.array_equal(mu[indices[:, 2:4]], mu[indices[:, 4:6]])
    return indices, mu


def audit_support():
    for shift in (-7, 4, 5):
        for rail in "AB":
            cells = {f: [set(support(rail, f, j, shift)) for j in range(3)] for f in FIELDS}
            for block in cells.values():
                assert len(set.union(*block)) == 12
            for src, dst in itertools.combinations(FIELDS, 2):
                seen = np.array([[len(u & v) for v in cells[dst]] for u in cells[src]])
                expected = np.zeros((3, 3), dtype=int)
                if (src, dst) == ("T2", "V1"):
                    if rail == "A":
                        expected = 4*np.eye(3, dtype=int)
                    elif shift == -7:
                        expected[1, 0] = 4
                    elif shift == 4:
                        expected = 2*np.eye(3, dtype=int)
                assert np.array_equal(seen, expected), (shift, rail, src, dst, seen)
                if src[0] != "F" and dst[0] != "F":
                    yield dict(B_shift=shift, rail=rail, rows=src, columns=dst,
                               shared=int(seen.sum()), centered_trace=float(
                                   (np.trace(seen)-seen.sum()/3)/4),
                               **{f"n{i+1}{j+1}": int(seen[i, j]) for i, j in np.ndindex(3, 3)})


def batch_scores(raw, indices):
    # raw has one independent column per physical pixel or fresh copy.
    values = raw[:, indices].mean(axis=-1)
    values -= values.mean(axis=-1, keepdims=True)
    sizes = np.sqrt(np.sum(values*values, axis=-1, keepdims=True))
    if not (np.isfinite(sizes).all() and np.min(sizes) > 0.):
        raise ArithmeticError("undefined Pearson, no rows dropped")
    values /= sizes
    t1, t2, v1, v2, f1, f2 = np.sum(values[:, 0]*values[:, 1], axis=-1).T
    win = t1 >= t2
    selected, fresh = np.where(win, v1, v2), np.where(win, f1, f2)
    return np.column_stack((win, v1, v2, selected, fresh, selected-fresh)), int(np.sum(t1 == t2))


def simulate(i):
    case = CASES[i]
    idx, mu = layout(case)
    rng = np.random.Generator(np.random.PCG64([169, i]))
    first, second = np.zeros(6), np.zeros(6)
    ties = 0
    assert N % BATCH == 0
    for _ in range(N//BATCH):
        raw = rng.standard_normal((BATCH, len(mu)))+mu
        vec, eq = batch_scores(raw, idx)
        first += vec.sum(axis=0)
        second += np.sum(vec**2, axis=0)
        ties += eq
    avg = first/N
    se = np.sqrt((second/N-avg**2)/(N-1))
    predicted = reference(case)
    rows = []
    for k, metric in enumerate(METRICS):
        expectation = predicted[metric]
        width = {"choose1": 1., "difference": 4.}.get(metric, 2.)
        limit = width*math.sqrt(math.log(120000.)/(2*N))
        err = avg[k]-expectation
        ok = abs(err) <= limit
        if metric == "difference" and expectation != 0.:
            ok = ok and expectation*avg[k] > 0.
        rows.append(dict(stream=i, case=case[0], B_shift=case[1], A_T2=case[2], B_T2=case[3],
                         B_V1=case[4], n=N, native_with_copies=len(mu), choose1_count=int(first[0]),
                         ties=ties, metric=metric, exact=expectation, empirical=avg[k], mcse=se[k],
                         error=err, tolerance=limit, passed=int(ok)))
    return rows


def table(stem, rows, write):
    path = HERE/(stem+".csv")
    if write:
        with path.open("x", encoding="ascii", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    else:
        with path.open(encoding="ascii", newline="") as f:
            for num, (a, b) in enumerate(zip(csv.DictReader(f), rows, strict=True)):
                assert list(a) == list(b)
                for k, v in b.items():
                    if isinstance(v, float):
                        assert math.isclose(float(a[k]), v, rel_tol=1.e-12, abs_tol=1.e-13), (stem, num, k)
                    else:
                        assert a[k] == str(v), (stem, num, k)
    print(stem, len(rows), "recorded" if write else "verified")


def main(write):
    start = perf_counter()
    print("Python", sys.version.split()[0], "numpy", np.__version__)
    overlaps = list(audit_support())
    rows = []
    for i, case in enumerate(CASES):
        results = simulate(i)
        rows.extend(results)
        print(case[0], "estimates", " ".join("%.7f"%r["empirical"] for r in results),
              "target", "%.7f"%results[-1]["exact"], "paired SE", "%.7f"%results[-1]["mcse"], flush=True)
    table("support", overlaps, write)
    table("means", rows, write)
    failed = [r for r in rows if not r["passed"]]
    print("out of tolerance or sign failures", len(failed), "elapsed", round(perf_counter()-start, 3))
    if sys.platform == "win32":
        import ctypes as ct
        class Memory(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                        ("peak", ct.c_size_t), ("more", ct.c_size_t*7)]
        mem = Memory()
        mem.size = ct.sizeof(mem)
        assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(mem), mem.size)
        print("peak working set MiB", mem.peak/2**20)
    if failed:
        raise ArithmeticError([(r["case"], r["metric"]) for r in failed])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("require assertions")
    parser = argparse.ArgumentParser()
    m = parser.add_mutually_exclusive_group(required=True)
    m.add_argument("--record", action="store_true")
    m.add_argument("--check", action="store_true")
    main(parser.parse_args().record)
