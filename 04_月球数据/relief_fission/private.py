"""E025 custody. One fixed group per call, no entropy draw, files or process-wide RNG."""
import hmac
from math import sqrt

import numpy as np

from .public import _axis, factor

__all__ = ["generate"]
_FAMILIES = ("smooth", "crater", "rim", "rough")
_DOMAIN = b"E025/relief_fission/v1/"
_COORD = 1.5*(np.arange(65, dtype=np.float64)-32)
_COORD.setflags(write=False)
_E, _S = _COORD[None, :], _COORD[:, None]
_TURN = 2*np.pi


def _stream(master, group, family, role):
    message = _DOMAIN + group.to_bytes(8, "big") + f"/{family}/{role}".encode("ascii")
    number = int.from_bytes(hmac.digest(master, message, "sha256"), "big")
    return np.random.Generator(np.random.PCG64(number))


def _rotate(east, south, angle):
    c, s = np.cos(angle), np.sin(angle)
    return c*east+s*south, -s*east+c*south


def _bump(t):
    return np.maximum(1-t*t, 0.)**2


def _waves(rng, u, v, wavelengths, amplitudes):
    field = np.zeros_like(u)
    for length, height in zip(wavelengths, amplitudes, strict=True):
        angle, phase = rng.uniform(0., _TURN, 2)
        along = np.cos(angle)*u+np.sin(angle)*v
        field += height*np.cos((_TURN/length)*along+phase)
    return field


def _background(rng, u, v, smooth=False):
    n, lo, hi, a, b = (2,120.,240.,.02,.08) if smooth else (3,35.,90.,.12,.40)
    lengths = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    return _waves(rng, u, v, lengths, [rng.uniform(a,b)/n]*n)


def _terrain(rng, family):
    e0, s0 = rng.uniform(-12., 12., 2)
    u,v = _rotate(_E-e0, _S-s0, rng.uniform(0., _TURN))
    if family == "smooth":
        return _background(rng, u, v, smooth=True)
    if family == "crater":
        radius, q = rng.uniform(10.,22.), rng.uniform(.65,1.)
        depth = radius*rng.uniform(.16,.35)
        phase = rng.uniform(0.,_TURN)
        crest, width = rng.uniform(.16,.30), rng.uniform(.14,.28)
        phi = np.arctan2(v/q,u)
        r = np.hypot(u,v/q)/(radius*(1+.055*np.cos(3*phi+phase)))
        bowl = -depth*_bump(r/1.05)+crest*depth*_bump((r-1)/width)
        return bowl+_background(rng,u,v)
    if family == "rim":
        radius, extent = rng.uniform(22.,39.), rng.uniform(18.,33.)
        width, height = rng.uniform(2.,6.), rng.uniform(1.5,4.5)
        t = u+v*v/(2*radius)
        scarp = height*_bump(v/extent)*np.clip(t/width+.5,0.,1.)*_bump(np.maximum(t,0.)/30)
        for _ in range(5):
            v0 = rng.uniform(-.8,.8)*extent
            u0 = -v0*v0/(2*radius)+rng.uniform(-3.,3.)
            a, q = rng.uniform(1.8,4.2), rng.uniform(.6,1.)
            peak = rng.uniform(.35,1.2)
            du,dv = _rotate(u-u0,v-v0,rng.uniform(0.,_TURN))
            scarp += peak*np.maximum(1-np.hypot(du,dv/q)/a,0.)
        return scarp+_background(rng,u,v)
    if family == "rough":
        lengths = np.exp2(np.repeat(np.arange(4),6)+rng.random(24))*4.5
        weights = lengths**.55
        rms = rng.uniform(.45,1.30)
        amps = weights*(rms*sqrt(2/np.sum(weights**2)))
        return _waves(rng,u,v,lengths,amps)
    raise ValueError("unknown terrain")


def _stress(xi):
    # Same white field. Across columns h*h has squared norm 201670.
    return _axis(_axis(_axis(xi,-2),-1),-1)*(.975/sqrt(330*201670))


def _copy(field):
    return np.array(field,dtype="<f8",order="C",copy=True)


def generate(master: bytes, group: int) -> list[dict]:
    """Return four paired families. Only the current y and raw zeta may reach a solver."""
    if type(master) is not bytes or len(master)!=32:
        raise ValueError("expected a 32-byte master")
    limit = 4 if master==bytes(range(32)) else 64
    if type(group) is not int or not 0<=group<limit:
        raise ValueError("group outside registered range")
    records = []
    for family in _FAMILIES:
        x = _terrain(_stream(master,group,family,"terrain"),family)
        rng = _stream(master,group,family,"plane")
        intercept = rng.uniform(-5.,5.)
        east, south = rng.uniform(-.10,.10,2)
        plane = intercept+east*_E+south*_S
        xi = _stream(master,group,family,"xi").standard_normal((65,65))
        zeta = _stream(master,group,family,"zeta").standard_normal((65,65))
        for regime, error in (("nominal",factor(xi)), ("stress",_stress(xi))):
            records.append(dict(family=family, regime=regime, x=_copy(x),
                                y=_copy(x+plane+error), zeta=_copy(zeta)))
    return records
