"""Recompute scalar enclosures, integer material grid and a separate floating check."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
from io import StringIO
from hashlib import sha256
import numpy as np
from scalar import D, HERE, AX, AY, OLD, A, V, number
from material import grid, R, N, HALF
from lower import lower
from positive import results
from offset import trial


def floating_check(H):
    """Diagnostic only. Use direct world-space LS response, no band formulas."""
    def val(t):
        return (t.lo+t.hi)/(2*D)

    def row(x):
        return np.array([val(v) for v in x])

    def field(u, w):
        i, j = [np.clip(x*N+HALF, 0, 2*HALF) for x in (u, w)]
        a, b = [np.minimum(np.floor(x).astype(int), 2*HALF-1) for x in (i, j)]
        di, dj = i-a, j-b
        return ((H[b, a]*(1-di)+H[b, a+1]*di)*(1-dj)
                +(H[b+1, a]*(1-di)+H[b+1, a+1]*di)*dj)/(2*R*N)-2

    u, w = np.meshgrid(np.linspace(-2.8, 2.8, 257), np.linspace(-2.8, 2.8, 259))
    east, north = np.array([row(AX), row(AY)]).T@np.array([u.ravel(), w.ravel()])
    v = row(V)
    worst = 0
    for sign in (1, -1):
        h = 2*sign*np.exp(-(east**2+north**2)/2)
        p, q = h*east/32, h*north/32
        e = v[2]+v[0]*p+v[1]*q
        for sun in OLD:
            s = row(sun)
            i = s[2]+s[0]*p+s[1]*q
            ell = np.log((i/(i+e))/(s[2]/(s[2]+v[2])))
            for dx, dy in ((0, 0), (.0009, -.0003), (-.0009, .0003)):
                delta = field(u+dx, w+dy)-field(u+dx-val(A)*h.reshape(u.shape)/32, w+dy)
                worst = max(worst, abs(delta.ravel()+ell).max())
    assert worst < .01999
    return worst


def check_positive(rows):
    for law in ("LS", "Lambert"):
        for setting in ("mirror", "design"):
            head = setting+"_"+law+"_"
            pts = rows[head+"points"]
            pts["D_flat"].bound("-.00000001", ".00000001")
            for label in (".34", "4"):
                floor = rows[head+label]["gap"]
                assert pts["D_plus"].lo > floor.hi and (-pts["D_minus"]).lo > floor.hi
            test = rows[head+"4"]
            if setting == "design":
                test["gap"].bound(".1148", ".21")
                test["east_above"].bound(".0556", ".12")
                test["east_below"].bound(".0556", ".12")
            else:
                test["gap"].bound(".0542" if law == "LS" else ".0864", ".13")
    rows["mirror_LS_points"]["D_plus"].bound(".07422", ".07423")
    rows["design_LS_points"]["D_plus"].bound(".13806", ".13807")


def main():
    if not __debug__:
        raise RuntimeError("Use assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    H, material = grid()
    print("H little-endian int64 SHA256", sha256(H.astype("<i8").tobytes()).hexdigest())
    print("Sampled diagnostic only, max absolute log difference", floating_check(H))
    light = results()
    check_positive(light)
    rows = {"material": material, "necessary": lower(), **light, **trial()}
    buf = StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(["case", "quantity", "lower_x1e10", "upper_x1e10"])
    for case, data in rows.items():
        for key, value in data.items():
            out.writerow([case, key, *number(value).endpoints(10)])
    path = HERE/"bounds.csv"
    if args.write:
        path.write_text(buf.getvalue(), encoding="utf-8", newline="")
    assert buf.getvalue() == path.read_text(encoding="utf-8")
    print("checked", len(rows), "cases,", len(buf.getvalue().splitlines())-1, "enclosures")


if __name__ == "__main__":
    main()
