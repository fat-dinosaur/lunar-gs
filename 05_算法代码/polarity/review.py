"""Post-record audits of the fixed R200 batch, no new empirical examples."""
import os
import sys
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import csv
import json
import warnings
from time import perf_counter
import numpy as np
import psutil
from mpmath import mp
from scipy.optimize import linprog, OptimizeWarning
from forward import SUN, VIEW, cases
from study import need, csv_text


def linear_programs(observations, records):
    # Original three-parameter feasibility constraints, no projected triple differences.
    worst = count = empty = 0
    q = np.linspace(-8., 8., 33)
    for obs, rec in zip(observations, records, strict=True):
        need(obs["key"] == rec["key"], "case mismatch")
        left, right = [np.rint(obs[k]*1.e10)/1.e10 for k in ("a", "b")]
        y = (left-right)[1:-1]
        for wide in (False, True):
            r = np.full(33, .0073750004)
            if wide:
                r += .032+.0064*abs(q)
            options = {"threads": 1, "primal_feasibility_tolerance": 1e-10,
                       "dual_feasibility_tolerance": 1e-10}
            parts = []
            for sign in (-1, 1):
                slope = (left[1:-1] - left[:-2] if sign == 1 else left[2:]-left[1:-1])/.5
                design = np.column_stack((slope, np.ones_like(q), q))
                results = []
                for obj in (1., -1.):
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="Unrecognized options.*threads", category=OptimizeWarning)
                        ans = linprog([obj, 0., 0.], A_ub=np.vstack((design, -design)),
                                      b_ub=np.r_[y+r, r-y], method="highs-ds", options=options,
                                      bounds=[(min(0., sign*.25), max(0., sign*.25)),
                                              (None, None), (None, None)])
                    need(ans.status in (0, 2), (rec["key"], ans.message))
                    count += 1
                    empty += int(ans.status == 2)
                    if ans.status == 0:
                        results.append(ans.x[0])
                if results:
                    need(len(results) == 2, "endpoint mismatch")
                    parts.append(results)
            for drift, column in ((0., "V" if wide else "C"), (.15, "VP" if wide else "CP")):
                comp = []
                for lo, hi in parts:
                    if comp and lo-drift <= comp[-1][1]+1.e-12:
                        comp[-1][1] = max(comp[-1][1], hi+drift)
                    else:
                        comp.append([lo-drift, hi+drift])
                original = json.loads(rec[column+"_union"])
                need(len(comp)==len(original), (rec["key"], comp, original))
                if comp:
                    worst = max(worst, float(np.max(abs(np.asarray(comp)-original))))
    need(worst < 1e-8, "primal discrepancy")
    return dict(problems=count, infeasible=empty, max_m=worst)


def gaussian():
    """Closed-form integrals, high-precision projection on asymmetric and symmetric data."""
    mp.dps = 70
    nv = [mp.mpf(str(r[0]))/mp.mpf(str(r[2])) for r in VIEW]
    def component(v, idx):
        return mp.mpf(str(v[idx]))
    def log_light(q, j, is_plane, ls):
        p = mp.mpf(".02") if is_plane else mp.mpf(0)
        a = 1-nv[j]*p
        s = mp.sqrt(200)*a
        u = q-(mp.mpf(".15") if not is_plane and j==1 else 0)
        half = mp.mpf(".3125")
        integral = (mp.erf((u+half)/s)-mp.erf((u-half)/s))*s*mp.sqrt(mp.pi)/(4*half)
        sun, view = SUN[j], VIEW[j]
        r = 1-component(sun,0)/component(sun,2)*p
        if ls:
            r /= 1-(component(sun,0)+component(view,0))/(component(sun,2)+component(view,2))*p
        else:
            r /= mp.sqrt(1+p*p)
        return mp.log(mp.mpf(".4")*integral*r)
    result = []
    for is_plane, ls in ((False, False), (True, False), (True, True)):
        q = [mp.mpf(j)/2 for j in range(-17,18)]
        a = [log_light(x,0,is_plane,ls) for x in q]
        b = [log_light(x,1,is_plane,ls) for x in q]
        g = [a[j+1]-a[j-1] for j in range(1,34)]
        ix = [j for j in range(33) if abs(g[j]) >= max(mp.mpf(".002"), max(map(abs,g))/4)]
        y = mp.matrix([a[j+1]-b[j+1] for j in ix])
        slopes = mp.matrix([g[j] for j in ix])
        basis = mp.matrix([[1,q[j+1]] for j in ix])
        residual = slopes-basis*mp.lu_solve(basis.T*basis, basis.T*slopes)
        w = residual/mp.fdot(residual,residual)
        result.append(dict(profile="slope" if is_plane else "level", law="LS" if ls else "Lambert",
                           count=len(ix), affine_m=float(mp.fdot(w,y)),
                           sensitivity=float(mp.fsum(abs(a) for a in w)),
                           relative_norm=float(mp.norm(residual)/mp.norm(slopes))))
    return result


def substitute():
    # Use a second inversion, at detector coordinates over the complete support.
    # Supremum bound in REVIEW.md. The 1e-9 allowance is a floating diagnostic.
    q = np.arange(-9024, 9025)/1024  # +/-8.8125
    def geometry(v, wavelength, angle, j):
        slope = VIEW[j,0]/VIEW[j,2]
        k = 2*np.pi/wavelength
        a = .0075*wavelength
        x = v.copy()
        for _ in range(5):
            g = -a*k*np.sin(k*x+angle)
            x -= (x-slope*a*np.cos(k*x+angle)-v)/(1-slope*g)
        p = -a*k*np.sin(k*x+angle)
        need(max(abs(x-slope*a*np.cos(k*x+angle)-v)) < 1.e-12, "second root")
        s = SUN[j,0]/SUN[j,2]
        c = (SUN[j,0]+VIEW[j,0])/(SUN[j,2]+VIEW[j,2])
        return x, [np.log1p(-s*p)-.5*np.log1p(p*p), np.log1p(-s*p)-np.log1p(-c*p)]
    def albedo(x, theta):
        if theta is None:
            return np.zeros_like(x)
        return (.10*np.sin(2*np.pi*x/8 + np.radians(theta))
                + .035*np.sin(2*np.pi*x/4 + 2*np.radians(theta)-.6))
    rows = []
    for wave in (16,32):
        for phi in (0,45,90,180,225,270):
            p, r = geometry(q, wave, np.radians(phi), 0)
            u, s = geometry(q, wave, np.radians(phi), 1)
            for law, name in enumerate(("Lambert", "LS")):
                for theta in (None, 0, 90, 180, 270):
                    group = "uniform" if theta is None else "texture"
                    first = albedo(p, theta)+r[law]
                    second = albedo(u, theta)+s[law]
                    contrast = abs(first-second)
                    index = int(np.argmax(contrast))
                    mx = float(contrast[index])
                    bound = mx+.32/2048+1.e-9
                    rows.append(dict(key=f"{group}_{wave}_{phi}_{name}_{theta}", maximum=mx,
                                     where_m=q[index], upper=bound, within=bound<=.03, exceeds=mx-1e-9>.03))
    return rows


def tie_order():
    def pick(order):
        rec = next(r for r in cases(order) if r["key"]=="post_line_0_either")
        g = rec["a"][2:]-rec["a"][:-2]
        result = []
        for sign in (1, -1):
            eligible = np.flatnonzero(sign*g>=max(abs(g))/4)
            ids = eligible[np.argsort(-abs(g[eligible]), kind="stable")]
            result.append([[(int(i)-16)/2, float(abs(g[i]))] for i in ids])
        return result
    return {"five": pick(5), "nine": pick(9)}


def summary(rows, evidence):
    labels = {r["key"]:r for r in evidence}
    group_data = {}
    for group in ("uniform","texture"):
        raw = [r for r in rows if r["group"] == group]
        both = [r for r in raw if r["polar"]]
        usable = [r for r in raw if labels[r["key"]]["within"]]
        other = [r for r in raw if labels[r["key"]]["exceeds"]]
        nonzero = [r for r in usable if abs(float(r["z_disparity_m"])) > .01]
        mae = {}
        for method in ("polar", "pool", "balance", "pairs", "constant", "affine", "affine_flow", "ssd"):
            mae[method] = np.mean([abs(float(r[method])-float(r["z_disparity_m"])) for r in both])
        group_data[group] = dict(n=len(raw), mimicked=len(usable), over=len(other),
                         centre_above_10mm=len(nonzero), both=len(both), common_mae=mae,
                         transport_opposite=sum(float(r["plus_transport"])*float(r["minus_transport"])<0
                                                for r in both),
                         ideal_opposite=sum(float(r["plus_ideal"])*float(r["minus_ideal"])<0 for r in both),
                         true_gap_max=max(float(r["ideal_gap"]) for r in both),
                         all_zero_in_V=sum(any(lo<=0<=hi for lo,hi in json.loads(r["V_union"])) for r in raw))
    return group_data


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--record"]), "review.py [--record]")
    t = perf_counter()
    with (HERE/"cases.csv").open("r", encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    observations = list(cases(5))
    lp = linear_programs(observations, rows)
    gauss = gaussian()
    evidence = substitute()
    need([r["key"] for r in evidence] == [r["key"] for r in rows[:120]], "keys")
    audit = dict(lp=lp, gaussian=gauss, groups=summary(rows,evidence), pairing=tie_order())
    print(audit["lp"], audit["gaussian"], audit["groups"])
    print("s", perf_counter()-t, "peak_MiB", psutil.Process().memory_info().peak_wset/2**20)
    for name, text in (("review.json", json.dumps(audit, indent=2, allow_nan=False)+"\n"),
                       ("surrogate.csv", csv_text(evidence))):
        path = HERE/name
        if sys.argv[1:] == ["--record"]:
            with path.open("x", encoding="ascii", newline="\n") as f:
                f.write(text)
        else:
            need(path.read_text("ascii") == text, name)
