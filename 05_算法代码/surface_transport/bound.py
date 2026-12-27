"""Post-run real-arithmetic upper bounds for push (registered Gaussian fields only)."""
import json
from math import comb, sqrt
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from surface_transport.envelope import _axis_bounds
from surface_transport.fixtures import grid, build


def derivatives(f):
    if (f.kernel != "gaussian" or not np.array_equal(f.centers, grid)
            or not np.all(f.mass == 1) or f.scale != 1/np.sqrt(3)):
        raise ValueError("only registered Gaussian layout")
    d = 1/32
    x, y = np.meshgrid(np.arange(-3 + d, 3, 2*d), np.arange(-1.5 + d, 1.5, 2*d))
    mid = np.column_stack((x.ravel(), y.ravel()))
    coeff = np.zeros((len(grid), 2, 6))
    coeff[..., :f.c.shape[-1]] = f.c
    v, gx, gy, xx, xy, yy = coeff.transpose(2, 0, 1)
    maximum = np.zeros((4, 2))
    for start in range(0, len(mid), 128):
        p = mid[start:start + 128]
        t = f.jets(p, second=True)[0]
        ax = _axis_bounds(p[:, 0], d, "gaussian")[0]
        ay = _axis_bounds(p[:, 1], d, "gaussian")[0]
        w = (ay[:, :, None]*ax[:, None, :]).reshape(len(p), -1, 1)
        a, b = p[:, None, 0:1] - grid[:, 0:1], p[:, None, 1:2] - grid[:, 1:2]
        lam = 3*np.maximum(abs(a), abs(b))
        # Subtract the same quadratic T for every primitive in this tile.
        q2 = np.maximum.reduce((abs(xx - t[:, 3:4]), abs(xy - t[:, 4:5]), abs(yy - t[:, 5:6])))
        q1 = np.maximum(abs(gx + xx*a + xy*b - t[:, 1:2]), abs(gy + xy*a + yy*b - t[:, 2:3]))
        q0 = abs(v + gx*a + gy*b + xx*a*a/2 + xy*a*b + yy*b*b/2 - t[:, :1])
        r = (q0 + 2*d*q1 + 2*d*d*q2, q1 + 2*d*q2, q2, np.zeros_like(q2))
        t2 = abs(t[:, 3:]).max(axis=1)
        t1 = abs(t[:, 1:3]).max(axis=1)
        poly = (abs(t[:, 0]) + 2*d*t1 + 2*d*d*t2, t1 + 2*d*t2, t2, 0.)
        m = []
        for k in range(4):
            val = (w*r[k]).sum(axis=1)
            for j in range(1, k + 1):
                val += comb(k, j)*(w*lam**j*(r[k-j] + m[k-j][:, None])).sum(axis=1)
            m.append(val)
            maximum[k] = np.maximum(maximum[k], (poly[k] + val).max(axis=0))
    return maximum.T


def bound(field):
    h, r = derivatives(field)
    s = .45
    j = 1 - s*h[1]
    if j <= 0:
        raise ArithmeticError("projection bound")
    c1 = r[1] + sqrt(2)*r[0]*h[2]
    c2 = r[2] + 2*sqrt(2)*r[1]*h[2] + r[0]*(6*h[2]**2 + sqrt(2)*h[3])
    b = (c2 + c1*s*h[2]/j)/j**2
    return {"height_0_3": h.tolist(), "albedo_0_3": r.tolist(), "j": j,
            "Fuu_Fvv": b, "abs_error_times_n2": b*((1 + s*h[1])**2/8 + 1/24)}


if __name__ == "__main__":
    data = {f"{name}/gaussian{order}": bound(build(name, "gaussian", order))
            for name in ("saddle", "smooth", "short") for order in (1, 2)}
    print(json.dumps(data, allow_nan=False, indent=2))
