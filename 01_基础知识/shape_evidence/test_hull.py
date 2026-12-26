"""Post-development analytic hypothesis. All five-element rows, no scene calls."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from itertools import product
import numpy as np


def verify(values, a, b):
    lo, hi = values.min(0), values.max(0)
    d = values[:, :, None]-values[:, None, :]
    for e, f in ((np.maximum(0, a), np.maximum(0, lo)),
                 (np.minimum(0, b), np.minimum(0, hi)),
                 (np.maximum(0, a[:, None]-b[None, :]), np.maximum(0, d.min(0))),
                 (np.minimum(0, b[:, None]-a[None, :]), np.minimum(0, d.max(0)))):
        if not np.array_equal(e, f):
            raise AssertionError((values, a, b, e, f))


def run():
    profiles = np.asarray(list(product((-1, 0, 1), repeat=5)))
    feasible = profiles[(abs(np.diff(profiles, axis=1)) <= 1).all(1)]
    bounds = [(a, b) for a in feasible for b in feasible if (a <= b).all()]
    z = np.array([0, 1, 0, -1, 0])
    signed = pinned = 0
    for initial in (0*z, z, -z):
        for sign in (-1, 1):
            pool = feasible[((feasible-initial)*sign >= 0).all(1)]
            for a, b in bounds:
                row = pool[((pool >= a) & (pool <= b)).all(1)]-initial
                if not len(row):
                    continue
                verify(row, a-initial, b-initial)
                signed += 1
                pin = row[(row[:, 0] == 0) | (row[:, 4] == 0)
                          | ((row[:, 1] == 0) & (row[:, 3] == 0))]
                if len(pin):
                    verify(pin, pin.min(0), pin.max(0))
                    pinned += 1
    print("slope rows", len(feasible), "supported boxes", len(bounds),
          "signed tests", signed, "union tests", pinned)
    # No hull theorem for nonpropagated endpoints.
    try:
        verify(np.array([[1, 2], [2, 2]]), np.array([0, 2]), np.array([2, 2]))
    except AssertionError:
        print("counterexample retained")
    else:
        raise AssertionError("unsupported endpoints wrongly accepted")


if __name__ == "__main__":
    run()
