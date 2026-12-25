"""Arithmetic-only audit of the declared gain. Does not import the reviewed verifier."""
from fixed import F, record
import warnings
import numpy as np
import sys


def probe():
    a = F(0)
    # Same rational value as the integer-string path. Parameter selected after
    # looking for small in-prior candidates with a wrapped, strictly positive gain.
    p, q = 5621900002, 3307000001
    nested = F(np.int64(p), np.int64(q))
    b = F(nested)
    clean = F(int(b.numerator), int(b.denominator))
    assert type(b) is F and clean == F(p, q) and F(17,10) < clean < 2
    xs = [F(5,16), F(25,16), F(79,100), F(4,5), F(81,100)]
    # The exact parenthesization matters when a fixed-width integer is present.
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        out = [2*(b-a)*z+a*a-b*b for z in xs]
        positive = all(y > 0 for y in out)
    correct = [(z-a)**2-(z-clean)**2 for z in xs]
    assert all(y < 0 for y in correct[2:]) and correct[0] < 0 < correct[1]
    assert type(b.numerator) is np.int64 and positive and messages
    assert all(F(str(y)) > 0 for y in out)
    return dict(python=sys.version.split()[0], numpy=np.__version__, candidate=str(clean),
                payload=str(type(b.numerator)), warnings=sorted(set(str(w.message) for w in messages)),
                heights=xs, wrapped=out, correct=correct,
                normalized_signs=[int(y>0)-int(y<0) for y in correct])


if __name__ == "__main__":
    record("scalar", probe())
