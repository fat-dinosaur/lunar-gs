"""CPU wall time of public functions. Run in a fresh process. No data IO."""
from fractions import Fraction as F
import json
from math import comb
from statistics import median
from time import perf_counter_ns

from audit import load, peak


def cost(fn, n):
    samples = []
    for _ in range(n):
        start = perf_counter_ns()
        fn()
        samples.append((perf_counter_ns()-start)*1.e-6)
    return round(median(samples), 6)


def main():
    pm = load()
    record = {}
    pm._prepared.cache_clear()
    pm._kernel._fit.cache_clear()
    for n in (1, 2, 9, 17):
        y = [F(1, 2)+F(i-n//2, 32) for i in range(n)]
        z = [v+F(1, 128) for v in y]
        eps = F(1, 100000000)
        b = [F(comb(n-1, j), 2**(n-1)) for j in range(n)]
        first = cost(lambda: pm.interval(y, z, eps), 1)
        record[n] = dict(first_ms=first, interval_ms=cost(lambda: pm.interval(y, z, eps), 80),
                         uncertain_ms=cost(lambda: pm.interval([.5]*n, [.5]*n, eps), 80),
                         slope_ms=cost(lambda: pm.slope(y, eps, b), 25),
                         project_ms=cost(lambda: pm.project(y, z, eps, b), 25),
                         integrated_ms=cost(lambda: pm.integrated(y, z, eps, b), 25),
                         peak_bytes=peak())
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
