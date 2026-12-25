"""Deterministic post-study counterexample. No fitting, no synthetic seed."""
from fractions import Fraction as F
import numpy as np
if __package__:
    from .scan import Q, T, scan
else:
    from scan import Q, T, scan


def primitive(x):
    periods, t = divmod(x, 8)
    return 4*periods+(31*min(t, 4)+max(t-4, 0))/32


def box(x):
    return primitive(x+F(1, 2))-primitive(x-F(1, 2))


def verify():
    codes = [[], []]
    for i in range(17):
        for view, s in enumerate((F(-1, 2), F(1, 2))):
            center = i-s*(-1)
            actual = box(center) if view == 0 else (box(center-4)+box(center+4))/2
            alternate = box(i-s*3-2)
            assert actual == alternate and (Q*actual).denominator == 1
            codes[view].append(int(Q*actual))
    z = np.array(codes)[:, None, :]
    assert (z[0, 0, 9:13] == Q*31//32).all()
    assert (z[1, 0, 8:12] == Q//32).all()
    raw = scan(z-1, z+1, linked=False)
    point = raw.rows[0][8]
    assert all(any(l <= 3*T <= r for l, r in p) for p in raw.rows[0])
    assert point and all(l > 2*T for l, r in point)
    # Unit total variation for separated detector support. View B uninformative.
    low, high = z-1, z+1
    low[1], high[1] = 0, Q
    safe = scan(low, high)
    assert safe.rows[0][8] == ((-4*T, 4*T),)
    print("x=8, ticks/m", T, "incorrect box model", point, "safe", safe.rows[0][8])


if __name__ == "__main__":
    verify()
