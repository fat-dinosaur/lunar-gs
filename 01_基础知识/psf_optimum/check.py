"""Read-only replay, direct real-space diagnostic, and negative controls."""
import json
from math import ceil, erf, fsum, isfinite, sqrt
from pathlib import Path

from optimum import S, WINDOWS, certify, need, verify

FOLDER = Path(__file__).parent

# Positive nodes and weights of the symmetric eight-point Gauss-Legendre rule.
RULE = ((.18343464249564980, .36268378337836198),
        (.52553240991632899, .31370664587788729),
        (.79666647741362674, .22238103445337447),
        (.96028985649753623, .10122853629037626))


def integrate(left, right, x):
    def k(t):
        return 0.5*(erf((x-t+.5)/(.75*sqrt(2)))-erf((x-t-.5)/(.75*sqrt(2))))

    count = ceil(2*(right-left))
    radius = (right-left)/(2*count)
    centers = [left+(2*i+1)*radius for i in range(count)]
    return radius*fsum(w*(k(c+r*radius)+k(c-r*radius)) for c in centers for r, w in RULE)


def forward(knots, sign, x):
    # Only for this numerical check: integrate K in bright intervals up to ±13 cells.
    bounds = [x-13]+[v for v in knots if x-13 < v < x+13]+[x+13]
    sign *= (-1)**sum(v <= x-13 for v in knots)
    return fsum(integrate(a, b, x) for i, (a, b) in enumerate(zip(bounds, bounds[1:]))
                if (-1)**i*sign > 0)


def real_check(m, row, same, shift, ref):
    n = 2*m+1+int(same)
    knots = [x/S for x in row[:n]]
    left = (-1)**(m+int(same))
    imgs = []
    for d in (shift, -shift):
        # f_-(x)=f_+(x+a) if aligned, otherwise 1-f_+(x+a).
        other = d < 0
        t = [x-shift for x in knots] if other else knots
        s = -left if other and not same else left
        imgs.append([[forward(t, s, j+w) for j in range(-m, m+1)] for w in (0., d)])
    (y, z), (yy, zz) = imgs
    errors = [abs(a-b) for u, v in ((y, yy), (z, zz)) for a, b in zip(u, v, strict=True)]
    edges = [abs(a-b) for u in (y, z) for a, b in zip(u, u[1:])]
    if shift == .5:
        key = "M_aligned" if same else "M"
        errors.append(abs(min(edges)-float(ref[key][0])))
    if not same:
        key = "M_frame" if shift == .5 else "M_frame_1_%d" % round(1/shift)
        errors.append(abs(min(edges+[abs(a-b) for a, b in zip(y, z, strict=True)])
                          -float(ref[key][0])))
    need(all(isfinite(v) for v in errors) and max(errors) < 1e-12)
    return max(errors)


def rejection(m, row, same):
    changed = row[:]
    changed[m] += S//10**8
    try:
        certify(m, same, changed)
    except ArithmeticError:
        return 1
    raise AssertionError("tampered knot accepted")


def main():
    roots = json.loads((FOLDER/"roots.json").read_text(encoding="utf-8"))
    expected = json.loads((FOLDER/"verification.json").read_text(encoding="utf-8"))
    need(verify(roots) == expected)
    errors, rejected = [], 0
    for m in WINDOWS:
        for key, row in roots[str(m)].items():
            same = key == "aligned"
            shift = 1/int(key[-1]) if "_1_" in key else .5
            errors.append(real_check(m, row, same, shift, expected[str(m)]))
            if shift == .5:
                rejected += rejection(m, row, same)
    print(f"exact replay OK, quadrature checks {len(errors)}, "
          f"maximum absolute deviation {max(errors):.3g}, rejected {rejected} altered knots")


if __name__ == "__main__":
    main()
