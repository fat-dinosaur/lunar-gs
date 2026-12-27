"""Post-hoc physical feasibility and alias check. No real inputs. See CHECK_PLAN.md."""
import os
from pathlib import Path
import sys
for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from time import perf_counter
import numpy as np
from scipy.optimize import root
from spectra import S, T, C, SUN, VIEW, LAWS, LEVEL, PI, WAVE, PITCH, need, response
from run import verify

FREQ = np.arange(1, 3) * 2*PI/WAVE
PHI = np.arccos(.25)
REFERENCE = .4
X = np.full(2, LEVEL)
Y = LEVEL*np.array([1, -1])*np.exp(1j*PHI*np.arange(1, 3))
TARGET = np.array([X, Y])


def lower_bound(ls):
    # Nonlinear total RMS from two modes. No restriction on the albedo-height correlation.
    slope_cap = .1
    t = np.linalg.norm(T, axis=1)
    r = (np.linalg.norm(S-C, axis=1)/(1-slope_cap*np.linalg.norm(C, axis=1)) if ls
         else np.linalg.norm(S, axis=1) + slope_cap/2)
    b = t + (1+slope_cap*t)*r
    factors = (b.sum() + (1+slope_cap*b[1])*FREQ*abs(T[0, 0]-T[1, 0])*128/(2*PI))/REFERENCE
    min_gap = LEVEL*(np.sqrt(7/4) - .1*np.sqrt(2))
    return dict(bound_factors=factors.tolist(), total_slope_rms_lower=min_gap/np.linalg.norm(factors))


def pack(c):
    return np.r_[c.real.ravel(), c.imag.ravel()]


def unpack(params):
    return (params[:4] + 1j*params[4:]).reshape(2, 2)


def fields(matrix, pair):
    a, z = pair
    return tuple(2*(matrix @ vec).real for vec in (a, z, 1j*FREQ*z))


def forward(coef, x, basis, ls):
    # Change of variables from terrain to detector.
    a, z, g = fields(basis, coef)
    out = []
    for v in range(2):
        t = T[v, 0]
        r = (1-S[v, 0]*g)/((1-C[v, 0]*g) if ls else np.hypot(1., g))
        mass = (1+a)*r*(1-t*g)
        out.append(mass @ np.exp(-1j*np.outer(x-t*z, FREQ))/len(x))
    return np.array(out)


def ray_check(params, ls):
    # Independent direct signal on a detector period, no Jacobian in these coordinates.
    a, z = unpack(params)
    q = WAVE*(np.arange(8192)+.5)/8192
    y = []
    for j in range(2):
        t = VIEW[j, 0]/VIEW[j, 2]
        x = q.copy()
        def synth(coef):
            return sum(2*(u.real*np.cos(f*x) - u.imag*np.sin(f*x)) for f, u in zip(FREQ, coef))
        for _ in range(14):
            x = q+t*synth(z)
        need(abs(x-t*synth(z)-q) < 1e-12, "periodic ray")
        albedo, grad = synth(a), synth(1j*FREQ*z)
        def value(g):
            incident = (SUN[j, 2]-SUN[j, 0]*g)/np.hypot(1., g)
            emitted = (VIEW[j, 2]-VIEW[j, 0]*g)/np.hypot(1., g)
            return 2*incident/(incident+emitted) if ls else incident
        image = (1+albedo)*value(grad)/value(0.)
        y.append(image @ np.exp(-1j*np.outer(q, FREQ))/len(q))
    return np.array(y)


def proposal(ls):
    x = WAVE*np.arange(512)/512
    basis = np.exp(1j*np.outer(x, FREQ))
    w1, w2 = response(ls)[:, 0, None]*FREQ
    z = 1j*(X-Y)/(w1-w2)
    initial = pack(np.array([X + 1j*w1*z, z]))
    def f(vec):
        return pack(forward(unpack(vec), x, basis, ls)-TARGET)
    sol = root(f, initial, method="hybr", options=dict(maxfev=120, xtol=1e-11))
    # Freeze decimal candidates. Convergence flags are diagnostic only.
    fixed = [format(z, ".12f") for z in sol.x]
    params = np.array(fixed, dtype=float)
    out = dict(coefficients=fixed, solver_success=bool(sol.success), calls=int(sol.nfev),
               numeric_fit_max=np.max(abs(unpack(f(params)))), **lower_bound(ls))
    a, z = unpack(params)
    out.update(albedo_rel_cap=2*sum(abs(a)), gradient_cap=2*sum(abs(FREQ*z)),
               slope_rms=np.sqrt(2*sum(abs(FREQ*z)**2)))
    if out["gradient_cap"] < .1 and out["albedo_rel_cap"] < .5:
        out["ray_fit_max"] = np.max(abs(ray_check(params, ls)-TARGET))
    return out


def flat_alias():
    # h>0 shifts the second view west in its material argument relative to view one.
    step, shift = .5, .25
    height = shift/(T[0, 0]-T[1, 0])
    offset = height*T[0, 0]
    f = FREQ
    hi = f + 2*PI/step
    h = np.sinc(f*PITCH/(2*PI))
    hh = np.sinc(hi*PITCH/(2*PI))
    second = np.array([1, -1])*LEVEL
    low = .5*(X + second*np.exp(1j*shift*f))
    high = .5*(X - second*np.exp(1j*shift*f))*h/hh
    coeff, freq = np.r_[low, high], np.r_[f, hi]
    bound = 2*sum(abs(coeff))
    need(bound < .5, "alias positivity")
    q = np.arange(256)*step
    nodes, w = np.polynomial.legendre.leggauss(20)
    out = []
    for j, target in enumerate((X, second)):
        x = q[:, None] + PITCH*nodes/2 + height*T[j, 0] - offset
        pix = (1+2*(np.exp(1j*x[..., None]*freq) @ coeff).real) @ (w/2)
        expect = 1+2*(np.exp(1j*np.outer(q, f)) @ (target*h)).real
        delta = max(abs(pix-expect))
        fourier = (pix-1) @ np.exp(-1j*np.outer(q, f))/len(q) / h
        gap = max(abs(fourier-target))
        need(max(delta, gap) <= 1.e-10, "alias")
        out.append(dict(view=j+1, pixel_max=delta, coefficient_max=gap))
    return dict(height_m=height, alias_wavelengths_m=(2*PI/hi).tolist(), alias_transfer=hh.tolist(),
                albedo_rel_cap=bound, albedo_range=[REFERENCE*(1-bound), REFERENCE*(1+bound)],
                coefficients_real_imag=pack(coeff).tolist(), checks=out)


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--record"]), "periodic.py [--record]")
    start = perf_counter()
    res = dict(laws={name: proposal(ls) for ls, name in enumerate(LAWS)}, flat_alias=flat_alias())
    print(res)
    verify(res, "periodic.json", bool(sys.argv[1:]))
    print("elapsed s", perf_counter()-start)
