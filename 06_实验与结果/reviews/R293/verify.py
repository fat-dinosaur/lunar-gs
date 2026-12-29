"""Recompute primary R293 scores from 7 by 7 band moments, without images or Q."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"

import csv
from hashlib import sha256
from pathlib import Path
import math

import numpy as np

from geometry import local

HERE = Path(__file__).resolve().parent
MODELS = ("mean", "i30", "i270", "ratio", "pair", "xy", "xy30", "xy270", "xyr", "xypair")
AXES = ("p", "q", "along", "across")


def need(t, why):
    if not t:
        raise ValueError(why)


def close(x, y):
    need(math.isclose(float(x), float(y), abs_tol=1.e-8, rel_tol=1.e-8), (x, y))


def read(file):
    with (HERE/(file+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def indexed(file, fields, nrows):
    rows = read(file)
    table = {tuple(r[k] for k in fields.split()):r for r in rows}
    need(len(rows) == len(table) == nrows, file)
    return table


def matrix(r):
    g = np.zeros((7, 7))
    if r:
        for i in range(7):
            for j in range(i, 7):
                g[i, j] = g[j, i] = float(r[f"m{i}{j}"])
        need(g[0, 0] >= 16 and np.min(np.linalg.eigvalsh(g)) > -1.e-7, "band moments")
    return g


def centred(g):
    mean = g[0, 1:]/g[0, 0]
    return mean, g[1:, 1:]-g[0, 0]*np.outer(mean, mean)


def direction(site, yaw):
    g = local(site, yaw=yaw)[1]
    return g/np.linalg.norm(g)


def axes(site):
    u, v = direction(site, 0)
    return np.array([[1., 0.], [0., 1.], [u, v], [-v, u]])


def check_band(site, test, record):
    _, cov = centred(test)
    vec = np.array([0., 0., 1., -1.])
    vr = vec@cov[:4, :4]@vec
    close(np.sqrt(vr/test[0, 0]), record["sd_ratio"])
    vectors = [*axes(site), direction(site, -10), direction(site, 10)]
    for label, target in zip([*AXES, "yaw_m10", "yaw_p10"], vectors, strict=True):
        v = target@cov[4:, 4:]@target
        close(vec@cov[:4, 4:]@target/np.sqrt(vr*v), record["r_"+label])
        if label in AXES:
            close(np.sqrt(v/test[0, 0]), record["sd_"+label])


def recalc(site, train, test, name, record):
    # Independent centred regression; split into within-test and mean-shift terms.
    m, c = centred(train)
    u, d = centred(test)
    a = np.eye(4)
    f = {"mean":[], "i30":[a[2]], "i270":[a[3]], "ratio":[a[2]-a[3]], "pair":[a[2], a[3]],
         "xy":[a[0], a[1]], "xy30":list(a[:3]), "xy270":[a[0], a[1], a[3]],
         "xyr":[a[0], a[1], a[2]-a[3]], "xypair":list(a)}[name]
    b = np.zeros((4, 2))
    if f:
        v = np.asarray(f)
        sol = np.linalg.solve(v@c[:4, :4]@v.T, v@c[:4, 4:])
        b = v.T@sol
        if record["coef_p"]:
            close(sol[-1, 0], record["coef_p"])
            close(sol[-1, 1], record["coef_q"])
            close(sol[-1]@direction(site, 0.), record["coef_along"])
    delta = u[4:]-m[4:]-(u[:4]-m[:4])@b
    cross = d[4:, :4]@b
    scatter = d[4:, 4:]+b.T@d[:4, :4]@b-cross-cross.T+test[0, 0]*np.outer(delta, delta)
    err = np.diag(axes(site)@scatter@axes(site).T)
    close(err[:2].sum(), err[2:].sum())
    for tag, e in zip(AXES, err, strict=True):
        close(e, record["sse_"+tag])
    return err


def consistency(support, quality, sums):
    for site in "ABC":
        for group in ("q", "both_s", "lower_both_s"):
            a = quality[site, group]
            need(sum(int(a[k]) for k in ("t", "band", "other", "unresolved")) == int(a["n"]), "labels")
        k4, k16 = (support[site, span] for span in ("4", "16"))
        for r in (k4, k16):
            v = [int(r[k]) for k in list(r)[2:13]]
            need(v == sorted(v, reverse=True) and int(r["main"]) <= int(r["front"]), "nested support")
            for label, group in [("q", "q"), ("both_s", "both_s"), ("lower", "lower_both_s")]:
                need(r[label] == quality[site, group]["n"], "coverage")
            prefix = (site, r["span"])
            def results(group):
                return sums[*prefix, group, "ratio"]
            for key in ("main", "weak", "strong"):
                need(r[key] == results(key)["eligible"], "strata")
            n = int(r["main"])
            need(int(r["weak"])+int(r["strong"]) == n, "contrast partition")
            need(int(results("full4")["eligible"]) == n-int(r["missing_neighbor"]), "neighbours")
            for key in ("common", "jitter", "bright", "lag"):
                need(int(results(key)["eligible"]) <= n, "subset")
            for key in ("no_s", "any_label", "positive"):
                need(int(results(key)["eligible"]) >= n, "superset")
        need(sums[site, "4", "common", "ratio"]["eligible"] ==
             sums[site, "16", "common", "ratio"]["eligible"], "cross-scale comparison")
    need(sum(int(quality[site, "both_s"]["n"]) for site in "ABC") == 554767, "E049")
    for row in sums.values():
        n = int(row["used"])
        need(0 <= n <= int(row["eligible"]) and int(row["rank_fail"]) == 0, "test size")
        need(len(row["test_folds"]) == int(row["folds"]), "fold IDs")
        if n:
            close(1.-float(row["sse"])/float(row["sse0"]), row["skill"])
            close(np.sqrt(float(row["sse"])/n), row["rmse"])
        else:
            need(row["sse"] == row["skill"] == "", "empty")


def main():
    for line in (HERE/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ")
        need(sha256((HERE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected, name)
    support = indexed("support", "site span", 6)
    quality = indexed("quality", "site group", 9)
    moments = indexed("moments", "site span fold", 21)
    folds = indexed("folds", "site span fold model", 360)
    bands = indexed("bands", "site span fold", 36)
    sums = indexed("scores", "site span group model", 582)
    consistency(support, quality, sums)
    independent = indexed("check/a", "span fold model", 48)
    for key, r in independent.items():
        z = folds[("A", *key)]
        for col in ("train", "test", "sse_p", "sse_q"):
            if r[col]:
                close(r[col], z[col])
            else:
                need(not z[col], "unscored")
    print("站 跨距 合格折 方向正相关折 比值优于训练均值折 二维分数 顺向分数 正交分数 主判据")
    for site, span in support:
        grams = [matrix(moments.get((site, span, str(i)))) for i in range(6)]
        need(int(sum(grams)[0, 0]) == int(support[site, span]["main"]), "moments sum")
        err = {m:np.zeros(4) for m in MODELS}
        used = positive = beats = 0
        valid = []
        for i, g in enumerate(grams):
            key = (site, span, str(i))
            train = sum(grams[:i]+grams[i+1:])
            n, nt = int(g[0, 0]), int(train[0, 0])
            ok = n >= 256 and nt >= 1000
            band = bands[key]
            need((n, nt) == (int(band["test"]), int(band["train"])), "n")
            if ok:
                used += n
                valid.append(str(i))
                check_band(site, g, band)
                positive += float(band["r_along"]) > 0
            for m in MODELS:
                r = folds[*key, m]
                need((n, nt) == (int(r["test"]), int(r["train"])), "fold n")
                need(r["status"] == ("ok" if ok else "small"), "status")
                if ok:
                    e = recalc(site, train, g, m, r)
                    if m == "mean":
                        baseline = e[:2].sum()
                    score = 1.-e[:2].sum()/baseline
                    close(score, r["skill"])
                    beats += int(m == "ratio" and score > 0.)
                    err[m] += e
        skill = {}
        for m in MODELS:
            row = sums[site, span, "main", m]
            need(int(row["used"]) == used and row["test_folds"] == "".join(valid), "pool")
            if used:
                for tag, num, den in zip(AXES, err[m], err["mean"], strict=True):
                    close(1.-num/den, row["skill_"+tag])
                close(err[m][:2].sum(), row["sse"])
                close(err["mean"][:2].sum(), row["sse0"])
                skill[m] = float(row["skill"])
        if len(valid) >= 2:
            passed = skill["ratio"] > max(0., skill["i30"], skill["i270"]) and (
                skill["xyr"] > max(skill["xy"], skill["xy30"], skill["xy270"]))
            r = sums[site, span, "main", "ratio"]
            print(site, span, len(valid), positive, beats,
                  *[round(float(r[tag]), 6) for tag in ("skill", "skill_along", "skill_across")],
                  "通过" if passed else "未通过")
        else:
            print(site, span, len(valid), "拒判")
    print("R293 公开复核通过")


if __name__ == "__main__":
    main()
