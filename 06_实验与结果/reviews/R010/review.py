"""R010. Recompute development scores and evaluate hypothetical designs only.

Read fixed Git blobs, never import reconstruction/terrain code or read new data.
A gain is control minus candidate, in metres. No project thresholds are set.
"""
import argparse
import csv
from fractions import Fraction as Q
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from math import comb, isclose, isfinite
from pathlib import Path
from statistics import fmean
import subprocess


REV = "f88f694c1fb9974d8dbdc949425f7197cae58423"
DIR = Path(__file__).resolve().parent
SOURCE = "05_算法代码/curvature/"
CODE = "05_算法代码/src/lunargs/curvature.py"
ALLOWED = ("plan.md", "study.py", "lock.json", "run3.json", "run9.json",
           "worlds3.csv", "worlds9.csv", "pairs3.csv", "pairs9.csv")
METHODS = ("curvature", "robust", "init_mean", "slope_half", "anchor", "init",
           "centers", "slope", "uniform", "unbalanced", "pyramid")
CELLS = tuple(product((16, 4), (8, 12), ("fixed", "change")))
TERMS = ("P", "M", "F", "PM", "PF", "MF")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def blob(name):
    require(name in ALLOWED or name == CODE, "outside fixed development manifest")
    path = name if name == CODE else SOURCE+name
    return subprocess.check_output(["git", "show", REV+":"+path], cwd=DIR)


def close(a, b):
    require(isclose(a, b, abs_tol=1e-12, rel_tol=0.), f"mismatch {a} vs {b}")


def signed(e):
    p, m, f = e
    require(all(isfinite(x) for x in e), "missing or nonfinite")
    return p, m, f, p-m, p-f, m-f


def score(e):
    """Single-cell absolute score in m, including an independent algebraic check."""
    values = tuple(map(abs, signed(e)))
    out = fmean(values)
    close(out, (sum(map(abs, e))+2*(max(e)-min(e)))/6)
    x = sorted((0., *e))
    close(out, (3*(x[3]-x[0])+x[2]-x[1])/6)
    close(max(values), x[3]-x[0])
    return out


def rows(raw, seed, worlds):
    out = {}
    for r in csv.DictReader(StringIO(raw.decode("utf-8-sig"))):
        require(int(r["terrain"]) == seed, "terrain")
        key = (int(r["angle"]), int(r["diameter_m"]), r["light"], r["method"])
        if worlds:
            key += (r["world"],)
            close(float(r["native_coverage"]), 1.)
            require(len(r["image_sha"]) == len(r["prediction_sha"]) == 64, "hash field")
            for k in ("mae_m", "rim_ae_m", "floor_ae_m"):
                require(isfinite(float(r[k])) and float(r[k]) >= 0, k)
        for field in ("coverage", "rim_coverage", "floor_coverage"):
            close(float(r[field]), 1.)
        require(key not in out, "duplicate planned key")
        out[key] = r
    expected = {(*c, m) for c in CELLS for m in METHODS}
    if worlds:
        expected = {(*k, w) for k in expected for w in "PMF"}
    require(set(out) == expected, "incomplete or extra keys")
    return out


def read_development():
    data = {p: blob(p) for p in (*ALLOWED, CODE)}
    lock = json.loads(data["lock.json"])
    for name, expected in lock["development"].items():
        require(sha256(data[name]).hexdigest() == expected, "development hash "+name)
    for name in ("study.py", CODE):
        require(sha256(data[name]).hexdigest() == lock["files"][name.split("/")[-1]],
                "code hash "+name)
    out = {}
    for seed in (3, 9):
        run = json.loads(data[f"run{seed}.json"])
        require(run["seed"] == seed and run["files"] == lock["files"]
                and run["methods"] == lock["methods"], "inconsistent run metadata")
        require(len(run["groups"]) == 2 and {g["angle"] for g in run["groups"]} == {4, 16},
                "angle groups")
        for group in run["groups"]:
            require(group["initialization_exact"] and len(group["repeat_max_abs"]) == 9
                    and all(x == 0 for x in group["repeat_max_abs"].values()), "reported repeat")
        for name in (f"worlds{seed}.csv", f"pairs{seed}.csv"):
            require(sha256(data[name]).hexdigest() == run["reports"][name], "run hash "+name)
        worlds = rows(data[f"worlds{seed}.csv"], seed, True)
        pairs = rows(data[f"pairs{seed}.csv"], seed, False)
        masks = {r["mask_sha"] for r in (*worlds.values(), *pairs.values())}
        require(len(masks) == 1, "support hash")
        for cell in CELLS:
            for method in METHODS:
                key = (*cell, method)
                labels = [worlds[(*key, w)] for w in "PMF"]
                actual = [float(r["D_true_m"]) for r in labels]
                close(actual[1], actual[2])
                for i, w in enumerate("PMF"):
                    ref = worlds[(*cell, METHODS[0], w)]
                    require(labels[i]["image_sha"] == ref["image_sha"], "unequal input")
                    close(actual[i], float(worlds[(16, cell[1], "fixed", METHODS[0], w)]["D_true_m"]))
                e = tuple(float(r["D_m"])-t for r, t in zip(labels, actual))
                ae = tuple(map(abs, signed(e)))
                for r, val in zip(labels, ae):
                    close(float(r["D_ae_m"]), val)
                # P-F is not supplied in the pair table. Derive it from the signed depths.
                mae = fmean(float(r["mae_m"]) for r in labels)
                pair = pairs[key]
                for field, val in zip(("P_ae_m", "M_ae_m", "F_ae_m", "L_m", "MF_ae_m",
                                       "signed_m", "mae_m"),
                                      (*ae[:4], ae[5], e[0]-e[1], mae)):
                    close(float(pair[field]), val)
                out[seed, cell, method] = (e, ae, score(e), mae)
    return out


def development(data):
    yield ("terrain", "method", "six_m", *[t+"_ae_m" for t in TERMS],
           "map_mae_m", "max_term_m", "max_abs_common_m", "gain_vs_curvature_m",
           "cells_favor_curvature", "gain_fixed_m", "gain_change_m", "gain_16_m", "gain_4_m",
           "gain_8m_m", "gain_12m_m", "worst_component_increase_m")
    for seed, method in product((3, 9), METHODS):
        group = [data[seed, c, method] for c in CELLS]
        cand = [data[seed, c, METHODS[0]] for c in CELLS]
        gains = [x[2]-y[2] for x, y in zip(group, cand)]
        strat = [fmean(g for c, g in zip(CELLS, gains) if c[j] == val)
                 for j, val in ((2, "fixed"), (2, "change"), (0, 16), (0, 4), (1, 8), (1, 12))]
        worst = max(b-a for x, y in zip(group, cand) for a, b in zip(x[1], y[1]))
        yield (seed, method, fmean(x[2] for x in group),
               *(fmean(x[1][j] for x in group) for j in range(6)),
               fmean(x[3] for x in group), max(max(x[1]) for x in group),
               max(abs(fmean(x[0])) for x in group), fmean(gains),
               sum(g > 0 for g in gains), *strat, worst)


def cells(data):
    yield ("terrain", "angle_deg", "diameter_m", "light", "method", "eP_m", "eM_m", "eF_m",
           "ePM_m", "ePF_m", "eMF_m", "common_m", "six_m", "gain_vs_curvature_m",
           "worst_component", "worst_component_increase_m")
    for seed, cell, method in product((3, 9), CELLS, METHODS[:5]):
        e, ae, loss, _ = data[seed, cell, method]
        _, other, candidate, _ = data[seed, cell, METHODS[0]]
        regress = [y-x for x, y in zip(ae, other)]
        worst = max(regress)
        yield (seed, *cell, method, *signed(e), fmean(e), loss, loss-candidate,
               TERMS[regress.index(worst)] if method != METHODS[0] else "-", worst)

def red_summary(candidate, control, map_bias):
    """Aligned complete cell dictionaries. Bias is the candidate's signed map mean by world."""
    require(all(set(d) == set(CELLS) for d in (candidate, control, map_bias)), "need eight cells")
    require(all(len(x) == 3 and all(isfinite(v) for v in x) for x in map_bias.values()),
            "need all map biases")
    gains, increases = [], []
    for c in CELLS:
        gains.append(score(control[c])-score(candidate[c]))
        increases.extend(abs(x)-abs(y) for x, y in zip(signed(candidate[c]), signed(control[c])))
    return dict(gain_m=fmean(gains),
                absolute_m=max(abs(x) for e in candidate.values() for x in signed(e)),
                increase_m=max(increases),
                common_m=max(abs(fmean(e)) for e in candidate.values()),
                bias_m=max(abs(v) for row in map_bias.values() for v in row))


def tail(n, k, p):
    """Exact Pr[Bin(n,p) >= k] for rational p."""
    require(type(n) is int and n >= 1 and type(k) is int and 0 <= k <= n+1
            and 0 <= p <= 1, "invalid tail")
    p = Q(p)
    a, b = p.numerator, p.denominator
    return Q(sum(comb(n, j)*a**j*(b-a)**(n-j) for j in range(k, n+1)), b**n)


def critical(n, alpha):
    require(0 < alpha < 1, "alpha")
    return next(k for k in range(n+2) if tail(n, k, Q(1, 2)) <= alpha)


def assess(gains, danger, delta, risk_limit=None):
    """One comparison. A technical failure has gain None and vetoes that comparison.

    Use one entry per independent block. danger includes any prespecified red line.
    The score uses strict greater-than. No final engineering margin is supplied.
    """
    n = len(gains)
    require(n >= 2 and len(danger) == n and all(type(x) is bool for x in danger), "plan")
    require(isfinite(delta) and delta >= 0, "margin")
    require(all(g is None or isfinite(g) for g in gains), "use explicit failures")
    require(risk_limit is None or 0 < risk_limit < 1, "risk limit")
    # Compare at the input decimal precision; never compare rounded display values.
    x = [Q(str(g)) if g is not None else None for g in gains]
    d = Q(str(delta))
    veto = [flag or g is None for flag, g in zip(danger, x)]
    wins = sum(not bad and g > d for g, bad in zip(x, veto))
    sign = tail(n, wins, Q(1, 2))
    trimmed = None if None in x else (sum(x)-max(x))/(n-1)
    p = Q(1) if any(veto) or trimmed is None or trimmed <= d else sign
    if risk_limit is not None:
        p = max(p, (1-Q(str(risk_limit)))**n)
    return dict(wins=wins, red=sum(veto), sign_p=sign, leave_best_m=trimmed, gated_p=p)


def family(p, alpha):
    """Serial gate for robust, then Holm among the three mechanistic contrasts."""
    require(set(p) == set(METHODS[1:5]) and all(0 <= v <= 1 for v in p.values())
            and 0 < alpha < 1, "comparison family")
    accepted = []
    if p["robust"] <= alpha:
        accepted.append("robust")
        order = sorted(METHODS[2:5], key=lambda k: (p[k], k))
        for j, key in enumerate(order):
            if p[key]*(len(order)-j) > alpha:
                break
            accepted.append(key)
    return tuple(accepted)


def power(n, alpha, win_given_clean, q, loss_ratio):
    """Two-point clean model: gains delta+a, delta-b with b/a = loss_ratio.
    q is probability of any red line, including missingness. No risk target assumed.
    """
    require(0 <= q <= 1 and 0 <= win_given_clean <= 1 and loss_ratio > 0, "power")
    k = critical(n, alpha)
    ratio = Q(loss_ratio)
    need = 2 + (n-1)*ratio//(1+ratio)
    sign = tail(n, k, win_given_clean)
    chance = (1-q)**n * tail(n, max(k, need), win_given_clean)
    return k, need, sign, chance


def planning():
    # Numerical scenarios for review only. Do not select a final cutoff from these.
    yield ("n", "illustrative_alpha", "p_win_given_clean", "q_red", "loss_over_gain",
           "min_wins_sign", "min_wins_leave_best", "sign_power_if_all_clean",
           "zero_red_ceiling", "joint_power_model", "zero_red_upper_at_alpha")
    settings = [(Q(i, 100), Q(0), Q(1)) for i in (60, 65, 70, 75)]
    settings += [(Q(65, 100), Q(i, 1000), Q(1)) for i in (1, 5, 10)]
    settings += [(Q(65, 100), Q(0), r) for r in (Q(3, 2), Q(2))]
    for n, alpha in product((64, 80, 96, 112, 128), (Q(1, 20), Q(1, 60))):
        for p, q, ratio in settings:
            k, need, sign, prob = power(n, alpha, p, q, ratio)
            yield (n, alpha, p, q, ratio, k, need, sign, (1-q)**n,
                   prob, 1-float(alpha)**(1/n))


def tables():
    data = read_development()
    for name, content in (("development.csv", development(data)), ("cells.csv", cells(data)),
                          ("power.csv", planning())):
        out = StringIO()
        writer = csv.writer(out, lineterminator="\n")
        for row in content:
            writer.writerow(format(float(v), ".12g") if isinstance(v, (float, Q)) else v
                            for v in row)
        yield name, out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, text in tables():
        path = DIR/name
        if args.write:
            path.write_text(text, encoding="utf8", newline="\n")
        if args.check:
            require(path.read_text(encoding="utf8") == text, "table mismatch "+name)
        print(name, "data rows", len(text.splitlines())-1)
