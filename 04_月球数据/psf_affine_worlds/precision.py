"""Development-only audit using continuous interval masses, complex harmonics and quadrature."""
from collections import Counter
from functools import lru_cache
from itertools import product
import json

from mpmath import mp
import numpy as np

from psf_pairs import generate
from .custody import _affine, _group, _prequantized
from .public import require

DEV = bytes(range(32))


def _independent():
    sigma = mp.mpf(3)/4

    @lru_cache(maxsize=4096)
    def step(x64):
        x = mp.mpf(x64)/64
        lo, hi = x-mp.mpf(".5"), x+mp.mpf(".5")
        # Integrate a Gaussian over the entire pixel; no finite spatial sampling of f.
        def primitive(u):
            return u*mp.ncdf(u/sigma)+sigma*mp.npdf(u/sigma)
        return primitive(hi)-primitive(lo), mp.ncdf(hi/sigma)-mp.ncdf(lo/sigma)

    def field(scene, x64):
        limits = [(mp.one,mp.zero), *(step(x64-a) for a in scene["edges64"]), (mp.zero,mp.zero)]
        value, grad = mp.zero, mp.zero
        for h, (a,b), (c,d) in zip(scene["values262144"],limits[:-1],limits[1:],strict=True):
            value += h*(a-c)
            grad += h*(b-d)
        for amp, freq, phase in scene["modes"]:
            w = mp.mpf(freq)/128
            transfer = mp.sinc(w/2)*mp.exp(-(sigma*w)**2/2)
            v = amp*transfer*mp.exp(mp.j*(w*x64/64+mp.mpf(phase)/128))
            value += v.real
            grad += (mp.j*w*v).real
        return value/(1 << 18), grad/(1 << 18)

    return field


def _manual(field):
    """Direct real-line integration. The step and harmonic are both nontrivial."""
    profile = dict(edges64=[13], values262144=[32768, 196608], modes=[[16384,576,48]])
    sigma, x, edge = mp.mpf(3)/4, -mp.mpf(3)/8, mp.mpf(13)/64

    def integrand(u):
        value = (mp.mpf(1)/8 if u<edge else mp.mpf(3)/4) + mp.cos(mp.mpf(9)/2*u+mp.mpf(3)/8)/16
        lo,hi = (x-u-mp.mpf(".5"))/sigma,(x-u+mp.mpf(".5"))/sigma
        return value*((mp.ncdf(hi)-mp.ncdf(lo))+mp.j*(mp.npdf(hi)-mp.npdf(lo))/sigma)

    with mp.workdps(90):
        v = mp.quad(integrand,[-mp.inf,-8,edge,8,mp.inf])
    value, grad = field(profile,-24)
    diff = abs(v-mp.mpc(value,grad))
    require(diff<mp.mpf("1e-40"), "quadrature mismatch")
    for gain, offset in ((768,-128),(1280,128),(1007,117)):
        z,dz = _affine(_prequantized(profile,-24),gain,offset)
        require(abs(mp.mpf(float(z[8]))-(v.real*gain+offset)/1024)<2**-48 and
                abs(mp.mpf(float(dz[8]))-v.imag*gain/1024)<2**-48, "manual affine mismatch")
    return mp.nstr(diff,8)


def check():
    field = _independent()
    max_value = max_grad = max_ratio = mp.zero
    counts = Counter()
    for group in range(4):
        upstream = generate(DEV,group)
        levels = ("step","mixed","segments","crater","weak","flat")
        shifts = (-1/64,1/64,-1/8,1/8,-3/8,3/8)
        expected = list(product(levels,shifts,(2**-28,2**-10),range(3)))
        lookup = {}
        for key,r in zip(expected,_group(DEV,group),strict=True):
            require(key==(r["level"],r["d"],r["eps"],r["arm"]), "case order")
            u = upstream[r["base_case"]]
            require(u["metadata"]==r["metadata"] and np.array_equal(u["y"],r["y"])
                    and np.array_equal(r["base_ideal_z"],u["ideal_z"])
                    and np.array_equal(r["base_dz"],u["dz"]), "changed common input")
            if not r["arm"]:
                for k in ("y","z","ideal_y","ideal_z","dy","dz"):
                    require(r[k].tobytes()==u[k].tobytes(),"control bit mismatch "+k)
            if r["arm"]:
                counts["different_from_scaling_noisy_z"] += int(np.count_nonzero(
                    r["z"]!=r["g"]*u["z"]+r["b"]))
            scene = r["metadata"]["scene"]
            extent = sum(abs(a) for a,_,_ in scene["modes"])
            require(extent<=min(scene["values262144"])<=max(scene["values262144"])<=2**18-extent,
                    "material bound")
            for stream,k in enumerate(("y","z")):
                gain, bias, shift = (1,0,0) if not stream else (r["g"],r["b"],int(64*r["d"]))
                noise = r["metadata"]["noise4096"][stream]
                for j,t in enumerate(range(-8,9)):
                    coord = 64*t+shift
                    identity = (r["level"],coord)
                    if identity not in lookup:
                        lookup[identity] = field(scene,coord)
                    val,grad = lookup[identity]
                    ideal = gain*val+bias
                    delta = mp.mpf(float(r["ideal_"+k][j]))-ideal
                    error = mp.mpf(float(r[k][j]))-ideal
                    grad_error = mp.mpf(float(r["d"+k][j]))-gain*grad
                    require(r[k][j]-r["ideal_"+k][j]==r["eps"]*noise[j]/4096,
                            "noise not added after transfer")
                    max_value = max(max_value,abs(delta))
                    max_grad = max(max_grad,abs(grad_error))
                    max_ratio = max(max_ratio,abs(error)/r["eps"])
                    counts["long_readings"] += 1
                    if k=="z" and not 0<=r[k][j]<=1:
                        counts["above_1" if r[k][j]>1 else "below_0"] += 1
    require(max(max_value,max_grad)<mp.mpf(2)**-48 and max_ratio<1, "precision failure")
    require(counts["long_readings"]==4*216*34 and counts["different_from_scaling_noisy_z"]>0,
            "missing checks")
    return dict(dps=mp.dps, counts=dict(counts), value=mp.nstr(max_value,16),
                derivative=mp.nstr(max_grad,16), error_over_eps=mp.nstr(max_ratio,16),
                manual_quadrature=_manual(field))


if __name__=="__main__":
    with mp.workdps(75):
        print(json.dumps(check(), sort_keys=True, indent=2))
