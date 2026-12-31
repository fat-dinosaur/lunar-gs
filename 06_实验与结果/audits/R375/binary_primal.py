"""Read the actual returned primal variables, checking the binary LP exactly."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys

import scipy
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from two import check


def probe(k):
    eps = F(1, 2**k)
    v = 1-eps
    t = F(float(1/(1-eps/2)))
    x2 = v*(t-1)/eps
    x1 = 1-x2
    assert 0 <= x1 <= t and 0 <= x2 == v*(t-x1)
    # x1+x2=1 and x2=v*(t-x1) uniquely determine both x's.
    columns = [[-1., 0., 0.], [1., 0., -1.],
               [-float(v), -1., float(v)], [float(v), 1., -float(v)]]
    cases = []
    baseline = check(k)
    for sign, expected in zip([1, -1], baseline["highs"], strict=True):
        res = linprog([sign, 2*sign, 0], A_ub=columns, b_ub=[0.]*4,
                      A_eq=[[1., 1., 0.]], b_eq=[1.],
                      bounds=[(0., 1.), (0., 1.), (float(t), float(t))],
                      method="highs")
        assert res.success and res.fun*sign == expected
        a,b,d = map(lambda val: F(float(val)), res.x)
        worst = max(abs(a+b-1), abs(d-t), -a, a-1, -b, b-1, a-d, abs(b-v*(d-a)))
        cases.append(dict(depth_m=float(a+2*b), max_row_residual=float(worst),
                          x1=str(a), x2=str(b), t=str(d)))
    return dict(k=k, binary_optimum=str(1+x2), nominal_m=float(1+x2),
                binary_change_m=float(1+x2-F(baseline["exact_m"])), returned=cases)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    print(json.dumps(dict(scipy=scipy.__version__,
                          examples=[probe(k) for k in (10,20,24,28,32,40,50)]),
                     indent=1, allow_nan=False))
