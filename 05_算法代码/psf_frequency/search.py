"""PF01. A small in-memory transfer sweep. No reference file inputs."""
from physical import (np, SCALES, OFFSETS, SIGN, STEP, ANGLES, FREQUENCIES, PHASES,
                      HERE, CODE, METHODS, PRIMARY, positions, bank, diagnostics,
                      over_modes, exact, validation)
import argparse
import csv
import hashlib
import itertools
import json
import sys
import time

FIELDS = ("d", "no_bias", "real_J", "estimate_j", "gain_j", "bias", "rotation",
          "remainder", "score", "corrected_score", "bias_rms", "j_error")
META = ("scale", "origin", "angle", "centi", "phase", "sign", "B", "J",
        "change", "oracle", "material", "sensor", "strong")
BANDS = ("both_inside", "material_fold_only", "remaining")


def band(freq):
    return np.where(abs(freq-.5) <= 1.e-12, 0, np.where(freq < .5, -1, 1))


def dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def rms(x):
    return np.sqrt(dot(x, x)/x.shape[1])


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                     where=denominator > 1.e-20)


def evaluate():
    total = 39424
    meta = np.zeros(total, dtype=[(k, "f8") for k in META])
    results = {m: np.full(total, np.nan, dtype=[(k, "f8") for k in FIELDS]) for m in METHODS}
    info = {m: [] for m in METHODS}
    failures = []
    nu, phi = np.repeat(FREQUENCIES, 8), np.tile(PHASES, 77)
    first = 0
    for sc, p in itertools.product(SCALES, range(len(OFFSETS))):
        sites = positions(sc, OFFSETS[p])
        kernels, bad = bank(sc, OFFSETS[p])
        failures.extend(bad)
        for m, group in kernels.items():
            info[m].extend(diagnostics(k) for k in group)
        for a, e in enumerate(ANGLES):
            y, J, B, _ = exact(sc, sites, e, nu, phi)
            energy = dot(J, J)
            trials = {m: over_modes(ks, e) for m, ks in kernels.items()}
            for sign in SIGN:
                t = STEP*sign
                sel = slice(first, first+len(nu))
                first += len(nu)
                r = meta[sel]
                r["scale"], r["origin"], r["angle"] = sc, p, a
                r["centi"] = np.rint(nu*100)
                r["phase"] = np.tile(np.arange(8), 77)
                r["sign"] = sign
                change = exact(sc, sites, e, nu, phi, t)[0]-y
                r["B"], r["J"], r["change"] = B, rms(J), rms(change)
                r["oracle"] = divide(dot(J, change), energy)
                r["material"] = band(nu*max(e))
                r["sensor"] = band(.9*nu*max(e[0]/sc, e[1]))
                r["strong"] = ((B >= .02) & (r["J"] >= .05) & (r["change"] >= .001)
                               & (abs(r["oracle"]/t-1.) < .25))
                for m, (value, j) in trials.items():
                    h = results[m][sel]
                    D = dot(j, j)
                    zero = y-value
                    h["d"] = divide(dot(j, change+zero), D)
                    h["no_bias"] = divide(dot(j, change), D)
                    h["real_J"] = divide(dot(J, change+zero), energy)
                    h["estimate_j"] = rms(j)
                    h["gain_j"] = divide(dot(j, J), energy)
                    h["bias"] = divide(dot(j, zero)*sign, STEP*energy)
                    h["rotation"] = divide(dot(j-J, J), energy)
                    h["remainder"] = divide(dot(j, change-t*J)*sign, STEP*energy)
                    h["score"] = divide(dot(j, change+zero)*sign, STEP*energy)
                    h["corrected_score"] = divide(dot(j, change)*sign, STEP*energy)
                    h["bias_rms"], h["j_error"] = rms(zero), rms(j-J)
    if first != total:
        raise ArithmeticError("grid size")
    diag = {}
    for m, rows in info.items():
        if rows:
            diag[m] = {k: float((min if k == "minimum" else max)(r[k] for r in rows))
                       for k in rows[0]}
            diag[m]["count"] = len(rows)
    return meta, results, diag, failures


def groups(r):
    strict = (r["material"] == -1) & (r["sensor"] == -1)
    aliased = (r["material"] == 1) & (r["sensor"] == -1)
    b = r["strong"].astype(bool)
    return dict(all=np.ones(len(b), dtype=bool), strong=b, weak=~b,
                both_inside=b & strict, material_fold_only=b & aliased,
                remaining=b & ~(strict | aliased))


def classify(t, h, sel):
    d = h["d"]
    ok = sel & np.isfinite(d)
    err = abs(d[ok]*t[ok]/STEP-1.)
    weak = h["estimate_j"] < .02
    flip = (d*t < 0.) & ok
    fixed = h["no_bias"]*t
    true_j = h["real_J"]*t
    residual = (h["score"][ok]-1.-h["bias"][ok]-h["rotation"][ok]-h["remainder"][ok])
    # Decomposition is ill scaled at vanishing truth, also report the unscaled counts.
    return dict(n=int(sel.sum()), valid=int(ok.sum()), failures=int((sel & ~ok).sum()),
                reversed=int(sum_np(flip)), zero=int(sum_np(ok & (d == 0))),
                pass25=int(sum_np(err < .25)), weak_estimate=int(sum_np(ok & weak)),
                reversed_nonweak=int(sum_np(flip & ~weak)),
                no_bias_reversed=int(sum_np(ok & (fixed < 0))),
                real_J_reversed=int(sum_np(sel & (true_j < 0))),
                real_J_failures=int(sum_np(sel & ~np.isfinite(true_j))),
                gain_negative=int(sum_np(ok & (h["gain_j"] < 0))),
                reversed_fixed_by_zero=int(sum_np(flip & (fixed > 0))),
                reversed_fixed_by_J=int(sum_np(flip & (true_j > 0))),
                both_wrong=int(sum_np(flip & (fixed < 0.))),
                median_rel=float(np.median(err)) if err.size else None,
                max_rel=float(np.max(err)) if err.size else None,
                score_error=float(max(abs(residual[np.isfinite(residual)]), default=0.)))


sum_np = np.count_nonzero


def finite_dict(r):
    return {k: float(r[k]) if np.isfinite(r[k]) else None for k in r.dtype.names}


def select(meta, results, masks):
    main = results[PRIMARY]
    out = {}
    for b in BANDS:
        base = masks[b] & (main["estimate_j"] >= .02)
        for target, score in (("raw", "score"), ("corrected", "corrected_score")):
            key = b+"/"+target
            direction = main["d"] if target == "raw" else main["no_bias"]
            sel = base & (meta["sign"]*direction < 0.)
            if target == "corrected":
                sel &= main["gain_j"] < 0.
            ids = np.flatnonzero(sel)
            group = dict(candidates=len(ids))
            if ids.size:
                pos = ids[np.argmin(main[score][ids])]
                group.update(row_id=int(pos), scene=finite_dict(meta[pos]),
                             methods={m: finite_dict(h[pos]) for m, h in results.items()})
            out[key] = group
    return out


def sources():
    src = [HERE/"physical.py", HERE/"search.py", HERE/"PLAN.md",
           CODE/"psf_study/design.md", CODE/"psf_study/sample.py",
           CODE/"positive_splat/moment.py", CODE/"psf_quadrature/__init__.py",
           CODE/"psf_quadrature/_core.py", CODE/"psf_baseline/__init__.py",
           CODE/"psf_baseline/detector.py", CODE/"psf_baseline/inverse.py"]
    return {p.relative_to(CODE).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in src}


def sweep():
    start = time.perf_counter()
    tests = validation()
    r, z, diag, failed = evaluate()
    t, masks = r["sign"], groups(r)
    mask_names = {**masks, **{"strong_scale_"+str(s): masks["strong"] & (r["scale"] == s)
                              for s in SCALES}}
    counts = {g: {m: classify(t, h, sel) for m, h in z.items()} for g, sel in mask_names.items()}
    oracle = {g: dict(n=int(sel.sum()), rejected=int(sum_np(~np.isfinite(r["oracle"][sel]))),
                      reversed=int(sum_np((t*r["oracle"] < 0) & sel)))
              for g, sel in mask_names.items()}
    freq = []
    for centi in range(4, 81):
        mask = (r["centi"] == centi)
        strong = mask & masks["strong"]
        for m, h in z.items():
            ok = np.isfinite(h["d"])
            rev = (t*h["d"] < 0.)
            freq.append([centi, m, int(mask.sum()), int((~ok & mask).sum()),
                         int((rev & mask).sum()), int(strong.sum()), int((~ok & strong).sum()),
                         int((rev & strong).sum()), int((rev & strong & (h["estimate_j"] >= .02)).sum()),
                         int(((t*h["no_bias"] < 0.) & strong).sum()),
                         int(((t*h["real_J"] < 0.) & strong).sum()),
                         int((strong & (abs(h["d"]*t/STEP-1.) < .25)).sum())])
    choices = select(r, z, masks)
    out = dict(scope="PF01 artificial planes", versions=[sys.version.split()[0], np.__version__],
               hashes=sources(), failures=failed, kernel=diag, tests=tests,
               oracle=oracle, counts=counts, witnesses=choices)
    print("seconds", round(time.perf_counter()-start, 2), "failures", len(failed))
    for k, row in counts.items():
        v = row[PRIMARY]
        print(k, v["n"], v["reversed"], v["reversed_nonweak"], v["no_bias_reversed"])
    for key, value in choices.items():
        print(key, value["candidates"], value.get("row_id"))
    return out, freq


HEADER = "centi,method,n,fail,rev,strong,s_fail,s_rev,s_rev_nonweak,s_no_bias_rev,s_real_J_rev,s_pass25".split(",")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    result, freq = sweep()
    if args.save:
        (HERE/"summary.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n",
                                         encoding="utf-8", newline="\n")
        with (HERE/"frequency.csv").open("w", encoding="ascii", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([HEADER, *freq])


if __name__ == "__main__":
    main()
