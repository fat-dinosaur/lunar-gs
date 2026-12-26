"""Analytical manufactured signals, used only in tests and reports."""
import math
import numpy as np
from scipy.special import ndtr


def example(name, m):
    d = {"sine": .275, "mix": -.3125, "step": .203125, "binary": .21875,
         "flat": 0.}[name]

    def T(w):
        return math.exp(-.5*(.75*w)**2)*math.sin(w/2)/(w/2)

    def H(t):
        return t*ndtr(t/.75)+.75*np.exp(-8*t*t/9)/math.sqrt(2*math.pi)

    def signal(x):
        if name == "flat":
            return np.full_like(x, .375, dtype=float)
        if name == "sine":
            return .5+.36*T(1.42)*np.cos(1.42*x+.31)
        if name == "mix":
            return .46+.22*T(1.04)*np.cos(1.04*x-.37)+.16*T(2.28)*np.sin(2.28*x+.42)
        lo, delta, edge = (.34, .32, .17) if name == "step" else (0., 1., -.11)
        t = x-edge
        a = -abs(t)
        v = H(a+.5)-H(a-.5)
        return lo+delta*np.where(t < 0, v, 1.-v)

    i = np.arange(-m, m+1, dtype=float)
    return signal(i).tolist(), signal(i+d).tolist(), d
