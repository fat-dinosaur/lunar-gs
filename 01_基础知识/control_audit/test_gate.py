"""Failure cases for access guards and plane search. No reference or CDR pixels opened."""
from pathlib import Path
import sys

import numpy as np

import guard as g
import predict as p


def run(root):
    inp = g.Inputs(root)
    blocked = [k for k, role in inp.roles.items() if role != ("fit", "RR")]
    blocked += [(10942, 93385, 1), (7293, 1, 1), (4512, 0, 0)]
    for k in blocked + inp.fit:
        try:
            inp.reference(k, None)
        except ValueError as exc:
            g.need(str(exc) in ("not fit RR", "unsealed or buffer"), str(exc))
        else:
            raise RuntimeError("unexpected access")
    g.need(not inp.opened, "opened a reference")
    print("Denied non-RR/nonfit/unknown and unsealed:", len(blocked), len(inp.fit))

    a = np.full((101, 101), 2., dtype=float)
    one = np.array([[[50, 50], [1., 0], [0, 1.]]]*17)
    two = one.copy()
    two[:, 0, 0] += .08*(p.LEVEL+1900)
    geo = [(m, (0, 0, 100, 100), 0., "ok") for m in (one, two)]
    g.need(np.all(p.correlate(geo, [a, a]) == p.NODATA), "flat texture accepted")
    # Same deterministic pattern, unique true layer at -1900 m. Small shifts are ambiguous.
    y, x = np.indices(a.shape)
    pattern = ((x*x*37+y*y*71+x*y*23) % 97).astype(float)
    two[:, 0, 0] = 50+.125*(p.LEVEL+1900)
    g.need(np.all(p.correlate(geo, [pattern, pattern]) == -3800), "synthetic layer")
    g.need(np.all(p.correlate([geo[0], geo[0]], [pattern, pattern]) == p.NODATA), "ambiguous peak")
    print("PASS: flat, unique synthetic layer and height-independent views")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
