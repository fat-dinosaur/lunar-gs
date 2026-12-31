"""Check every distinct opacity endpoint against independent rational bounds."""
from fractions import Fraction as F
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'05_算法代码'/'ellipsoid_gs'))
from floor89 import opacity


def gaussian(q):
    # Positive Taylor series with a geometric tail bound, followed by reciprocal.
    t = q/2
    assert 0 <= t <= F(9, 2)
    series = term = F(1)
    for j in range(1, 44):
        term = term*t/j
        series += term
    omitted = term*t/44/(1-t/45)
    return F(24, 25)/(series+omitted), F(24, 25)/series


def check():
    d = F(1, 10**7)
    s = F(3, 10)
    b = F(64, 9)
    pairs = 0
    for model, radius in (("global", 1), ("unit", 3), ("registered", 8)):
        for i in range(radius+1):
            for j in range(i+1):
                lo, hi = map(F, opacity(i, j, model))
                qhi = ((i+d)**2+(j+d)**2)/s
                if qhi <= 9:
                    assert lo <= gaussian(qhi)[0] and lo > 0
                else:
                    assert not lo
                x, y = max(F(0), i-d), max(F(0), j-d)
                if model == "unit":
                    qlo = (x*x+y*y)/(s+1)
                elif model == "registered":
                    # Maximize (x+t*y)^2 / (b+2*(b-s)*t+b*t^2) over t>=0.
                    xy = b*y-(b-s)*x
                    t = xy/(b*x-(b-s)*y) if xy > 0 else F(0)
                    qlo = (x+t*y)**2/(b+2*(b-s)*t+b*t*t)
                else:
                    qlo = F(0)
                if qlo <= 9:
                    assert hi >= gaussian(qlo)[1]
                else:
                    assert hi == 0
                assert hi <= 1
                pairs += 1
    print("distinct folded stencil pairs", pairs, "verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check()
