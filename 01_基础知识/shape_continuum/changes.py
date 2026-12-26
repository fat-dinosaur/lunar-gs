"""Deterministic variants defined in PLAN.md. Scoring/custodian module only."""
import numpy as np
from paired_relief.sensor import X, N, PIECES, observe


def extra():
    xx, yy = np.meshgrid(X, np.arange(N, dtype=np.int64))
    z = xx-2*yy+16
    n = np.arange(PIECES)[None, :]
    bands = np.where(((n+7*yy[:, :1])//37)%2, 4032, 64).astype(np.int64)
    flat = np.full_like(bands, 2048)
    noise = np.zeros((2, N, N), dtype=np.int64)
    for i, (x, y) in enumerate(((15, 17), (17, 15), (16, 16))):
        dx, dy = xx-x, yy-y
        d = np.maximum(abs(dx), abs(dy))
        e2 = dx**2+dy**2
        e = np.sqrt(e2).astype(np.int64)
        if not ((e*e <= e2) & ((e+1)**2 > e2)).all():
            raise ArithmeticError("distance")
        k = np.minimum(13, (d, e, (d+e+(e**2 < e2)+1)//2)[i])
        g = np.array([sum(3+(5*j+i)%4 for j in range(r, 13)) for r in range(14)], dtype=np.int64)
        f = g[k]+np.maximum(0, 7-abs(dx)-abs(dy)+(dx+2*dy)%3)
        if f.max() >= 80:
            raise ArithmeticError("not below declared amplitude")
        for sign, name in ((-1, "pit"), (1, "hill")):
            t = z+sign*f
            for layer, mat in (("stripe", bands), ("flat", flat)):
                codes, _ = observe(t, mat, (-5, 3), noise)
                yield "new"+str(i), dict(codes=codes, initial_m=z[:, 8:41]/64,
                                         truth_m=t[:, 8:41]/64, level=layer+"_"+name,
                                         metadata={"center_xy": (x, y)})
