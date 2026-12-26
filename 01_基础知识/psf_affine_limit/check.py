"""Independent floating rendering of the four full-rank linear-flow witnesses."""
import json
import numpy as np
from scipy.special import ndtr


def cumulative(t):
    def primitive(x):
        z = x/.75
        return x*ndtr(z)+.75*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    return primitive(t+.5)-primitive(t-.5)


def check(m, gain):
    h, ext, amp, root = (.07, 1.25, .007, 1.067) if m == 4 else (.04, 1., .004, 1.036)
    n = 4*m+3
    x = np.arange(-m-.5, m+1, .5)
    centers = np.linspace(-m-.5-ext, m+.5+ext, n)
    t = (centers[1:]+centers[:-1])/2

    def matrix(coords):
        vals = cumulative(t[None, :]-coords[:, None])
        return np.diff(np.pad(vals, ((0, 0), (1, 1)), constant_values=(0., 1.)), axis=1)

    E = 1+(root**2-root**-2)/4
    source = .45*root**(2*x) if gain else .5+h*x
    source[1::2] += amp*(2-np.sqrt(5))**np.arange(2*m, -1, -1)
    f = np.linalg.solve(matrix(x), source)
    if not 0 < f.min() < f.max() < 1:
        raise ArithmeticError("outside radiance range")
    integer = np.arange(-m, m+1)
    y = matrix(integer)@f
    plus = matrix(integer+.5)@f
    minus = matrix(integer-.5)@f
    z1 = E/root*plus if gain else plus
    z2 = E*root*minus if gain else minus+h
    D = (y[2:]-y[:-2])/2
    design = np.column_stack([y[1:-1], D, np.ones(len(D))])
    coef, _, rank, s = np.linalg.lstsq(design, z1[1:-1], rcond=None)
    err = np.max(abs(z1-z2))
    if rank != 3 or max(err, np.max(abs(coef-[1., .5, 0.]))) > 1e-10:
        raise ArithmeticError("common observations or least-squares fit failed")
    return {"m": m, "kind": "gain" if gain else "offset", "match": float(err),
            "gain_shift_bias": coef.tolist(), "smallest_singular_value": float(s[-1])}


if __name__ == "__main__":
    print(json.dumps([check(m, k) for m in (4, 8) for k in (False, True)], indent=2))
