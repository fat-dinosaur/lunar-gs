"""Infinite-domain synthetic observations. This file is never imported by predict."""
import math
import numpy as np

FUNCTIONS = ("flat", "slow", "mixed", "fast", "edge", "stripe",
             "nyquist", "alias_low", "alias_high")
SHIFTS = (0., .08, -.08, .27, -.27, .5, -.5)
BOUNDS = (0., 1/4096, .005)


def H(nu):
    u = math.pi*nu
    return math.exp(-2*(.75*u)**2)*math.sin(u)/u


def ramp(x):
    """Convolution of the positive part with a Gaussian of standard deviation .75."""
    s = .75
    def one(t):
        v = t/s
        return .5*t*math.erfc(-v/math.sqrt(2))+s*math.exp(-.5*v*v)/math.sqrt(2*math.pi)
    return np.array([one(float(z)) for z in x])


def edge(x):
    return ramp(x+.5)-ramp(x-.5)


def signal(name, x):
    def angle(nu):
        return 2*math.pi*nu*x
    if name == "flat":
        return np.full_like(x, .39)
    if name == "slow":
        return .50+.35*H(.12)*np.sin(angle(.12)+.41)
    if name == "mixed":
        return (.51+.21*H(.095)*np.sin(angle(.095)+.31)
                +.13*H(.26)*np.cos(angle(.26)-.5)+.09*H(.37)*np.sin(angle(.37)+1.2))
    if name == "fast":
        return .47+.42*H(.43)*np.sin(angle(.43)+.34)
    if name == "edge":
        return .14+.72*edge(x-.23)
    if name == "stripe":
        return .21+.71*(edge(x+1.13)-edge(x-.64))
    if name == "nyquist":
        return .50+.40*H(.5)*np.cos(math.pi*x)
    if name == "alias_low":
        return .50+.36*H(.6)*np.cos(angle(.4)+.27)
    if name == "alias_high":
        return .50+.36*H(.6)*np.cos(angle(.6)-.27)
    raise KeyError(name)


def pair(name, m, shift, eps):
    i = np.arange(-m, m+1, dtype=float)
    return (signal(name, i)+eps*np.sin(math.sqrt(2.)*(i+.31)),
            signal(name, i+shift)+eps*np.cos(math.sqrt(3.)*(i-.43)))
