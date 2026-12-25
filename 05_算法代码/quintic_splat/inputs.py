"""Deterministic utilities for the E015 artificial development grid."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import quintic as qs

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"positive_splat"
sys.path.insert(0, str(BASE))
try:
    import moment
    import camera as cam
finally:
    sys.path.pop(0)
for mod in (moment, cam):
    if Path(mod.__file__).resolve().parent != BASE:
        raise ImportError("unexpected E015 helper")

METHODS = ("entropy5", "positive3", "short5", "blend5")
ERRORS = (qs.Rejected, moment.Rejected, np.linalg.LinAlgError, FloatingPointError)


def kernel(m, P, dP, q, h):
    if m == "positive3":
        return moment.Stencil(P, dP, q, h).fit("positive")
    return qs.fit(P, dP, q, h, method=m)


def diagnostics(m, k, h, P, dP, q):
    if m != "positive3":
        return k.diagnostics
    s = moment.Stencil(P, dP, q, h)
    i = s.index
    margin = min(min(t.min(), n-1-t.max()) for t, n in zip(i, P.shape))-1
    cols = set(zip(*i))
    positions = {(y+v, x+u) for y, x in cols for v, u in ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1))}
    return dict(active=len(k.w), projected=len(positions), min_weight=float(k.w.min()),
                residual=float(max(k.residual, abs(k.w.sum()-1))),
                tangent=float(h*max(abs(k.dw.sum()), max(abs(k.dw@s.F+k.w@s.dF)))),
                condition=float(k.condition), sensitivity=float(h*np.linalg.norm(k.dw, 1)),
                steps=k.steps, margin=int(margin))
