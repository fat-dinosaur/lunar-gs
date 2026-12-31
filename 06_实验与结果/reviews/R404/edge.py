"""A targeted analytic refutation, excluded from the six blinded worlds."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial as t


def example():
    h, w = 24, 128
    st = np.random.Generator(np.random.PCG64(404)).uniform(.05, .95, (h, 131))
    left = st[:, :w]
    near_a = np.arange(w)+18 >= 128
    near_b = np.arange(w)+9 < 119
    a, b = np.empty_like(left), np.empty_like(left)
    for r in range(w):
        a[:, r] = st[:, (r+18)-15 if near_a[r] else r+9]
        b[:, r] = st[:, r+9 if near_b[r] else r+3]
    assert np.array_equal(a, b)
    i = (12, 121)
    assert near_a[121-9] and not near_b[121-3]
    old = np.full_like(left, np.nan)
    old[i] = 9.
    decisions = []
    for right in (a, b):
        pair = t.gs.Pair(left, right, old, 128., .08, 63.5, 11.5)
        tests, _ = t.ak.decide(pair, t.estimate)
        rival, evidence = t.rival.arc(pair, probes=True, evidence_at=i)
        tests.update(rival)
        decisions.append({key: float(choice.proposal[i]) if choice.take[i] else float(old[i])
                          for key, choice in tests.items()})
    assert decisions[0] == decisions[1]
    print("Same at both worlds", decisions[0])
    print("Correlation and visibility", {k: v.item() for k, v in evidence.items()})


if __name__ == "__main__":
    example()
