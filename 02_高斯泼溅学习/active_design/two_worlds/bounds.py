"""Closed bounds, a disclosed-summary scale check, and finite geometry diagnostics."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri, log_ndtr, ndtri_exp
from scipy.optimize import brentq

from geometry import N, ROOT, spectrum, rms, rough_limit, tone, distance, plane, inner, gram

HERE = Path(__file__).resolve().parent
TABLE = "d2a98da05d70bf9dd99f89c16b02b7ee2f3e0fef67fd566daf5d5448c03bce15"
ALPHAS = (.05, .0125)


def power(d, alpha):
    return ndtr(ndtri(alpha)+d)


def conditional_log10(d, eta):
    # Invert (1-eta)*p <= Phi(Phi^{-1}(eta*p)+d). Keep small p in log scale.
    if d <= 0 or not 0 < eta < .5:
        raise ValueError("assumes d>0, 0<eta<1/2")
    if ndtr(-d/2) <= eta:
        return 0.
    def f(x):
        return log_ndtr(ndtri_exp(np.log(eta)+x)+d)-x-np.log1p(-eta)
    left = -1.
    while f(left) < 0:
        left *= 2.
    return brentq(f, left, 0.)/np.log(10.)


def modes():
    keep, drop = [], []
    for ky in range(-21, 22):
        for kx in range(22):
            if kx == 0 and ky <= 0:
                continue
            length = (N*1.5)/np.hypot(ky, kx)
            if not 4.5 <= length < 72:
                continue
            for sine in (False, True):
                g = rms(tone(ky, kx, sine))
                q = .001*N/(g*np.sqrt(2.)*spectrum(ky, kx))
                if 2*q <= .10:
                    keep.append((ky, kx, sine, q, length, g*rough_limit(length)))
                else:
                    drop.append(q)
    return keep, min(drop)


def clipped(q, t):
    # Under the null Z~N(0,1), moments of min(exp(-q²/2) cosh(qZ), cap).
    if t == np.inf:
        return 1., 2*np.sinh(q*q/2)**2
    def mass(a):
        return ndtr(t-a) - ndtr(-t-a)
    tail = 2*ndtr(-t)
    cap = np.exp(-.5*q*q)*np.cosh(q*t)
    m = mass(q)+tail*cap
    m2 = .5*(np.exp(q*q)*mass(2*q) + np.exp(-q*q)*mass(0.))+tail*cap**2
    return m, np.maximum(m2-m*m, 0.)


def mix_bound(q, alpha):
    def cap(t):
        m, v = clipped(q, t)
        return 1-(1-alpha)*np.mean(m) + np.sqrt(alpha*(1-alpha)*np.sum(v))/len(q)
    full = cap(np.inf)
    val, t = min((cap(t), t) for t in [*np.arange(.25, 9.01, .25), np.inf])
    return dict(uncut=full, bound=min(1., val), z=None if t == np.inf else float(t))


def disclosure():
    # No old sample, surface, seed or re-estimation. Only columns of released aggregate rows.
    data = (ROOT/"06_实验与结果/replication/E027/tables/scenes_01.csv").read_bytes()
    if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != TABLE:
        raise ValueError("unexpected disclosure")
    cells = {}
    for r in csv.DictReader(data.decode("utf-8-sig").splitlines()):
        if r["method"] != "plane":
            continue
        key = r["family"]+"/"+r["regime"]
        cells.setdefault(key, []).append([float(r[k]) for k in ("a", "b", "h", "d")])
    if len(cells) != 12 or set(map(len, cells.values())) != {64}:
        raise ValueError("wrong group counts")
    out = {}
    for key, values in cells.items():
        a, b, h, d = np.array(values).T
        gap = a-b
        eligible = (gap >= .001-1e-10) & (h > 1e-8) & (d > 1e-8)
        t = {"nominal": 0., "middle": .5, "stress": 1.}[key.split("/")[1]]
        # Lower bound on q even after an arbitrary affine change. Thus a LOWER
        # bound on the numerical NP ceiling, never a power lower bound.
        qmin = N*a/spectrum(0, 0, t)
        out[key] = dict(n=64, median_A_mm=np.median(a)*1000, median_gap_mm=np.median(gap)*1000,
                        possible=int(eligible.sum()), median_floor_on_sign_cap=np.median(power(2*qmin, .05)),
                        median_floor_on_zero_cap=np.median(power(qmin, .05)),
                        sign_cap_above_99_at_least=int((power(2*qmin, .05) > .99).sum()))
    return out


def local_checks():
    # No terrain-family assertion for isolated pulses.
    report = []
    for name, i, j in (("center", 32, 32), ("edge", 0, 32), ("corner", 0, 0)):
        impulse = np.zeros((N, N))
        impulse[i, j] = 1.
        x = impulse*(.001/rms(impulse))
        p = plane(x)
        d = 2*distance(x)
        report.append(dict(location=name, peak_mm=1000*x.max(), A_mm=1000*rms(x),
                           noise_free_plane_B_mm=1000*inner(p, gram(x))/rms(x),
                           sign_distance=d, cap=power(d, .05)))
    return report


def run():
    keep, outside = modes()
    q = np.array([e[3] for e in keep])
    meta = dict(n=len(keep), q_range=[min(q), max(q)], first_excluded_q=outside,
                length_range_m=[min(k[4] for k in keep), max(k[4] for k in keep)],
                min_attainable_ceiling_mm=1000*min(k[5] for k in keep))
    if meta["min_attainable_ceiling_mm"] < 100:
        raise ValueError("cannot manufacture all target strengths")
    g = rms(tone())
    unit = distance(.001*tone()/g)
    rows = []
    for mm in (1, 10, 20, 30, 40, 50, 100):
        u = unit*mm
        budgets = {}
        for alpha in ALPHAS:
            z = ndtri(1-alpha/2)
            budgets[str(alpha)] = dict(sign_honest=power(2*u, alpha),
                sign_unconditional=min(1., power(2*u, alpha)+alpha),
                log10_conditional_report_cap=conditional_log10(2*u, alpha),
                zero=power(u, alpha), zero_two_sided=ndtr(u-z)+ndtr(-u-z),
                mix_zero=mix_bound(q*mm, alpha), mix_limit=mix_bound(q*mm, 2*alpha))
        rows.append(dict(A_mm=mm, budgets=budgets))
    result = dict(g=g, single_q_1mm=unit, single_ceiling_mm=g*rough_limit(7.5)*1000,
                  modes=meta, curves=rows, local=local_checks(), disclosure=disclosure())
    return json.dumps(result, allow_nan=False, sort_keys=True, indent=2)+"\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    data = run()
    dst = HERE/"bounds.json"
    if args.write:
        with dst.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(data)
    elif json.loads(data) != json.loads(dst.read_text(encoding="utf8")):
        raise RuntimeError("differs from archived numerical output")
    print("verified", dst.name)
