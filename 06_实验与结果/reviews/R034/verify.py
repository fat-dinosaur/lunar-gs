"""只读已提交表。禁止调用或导入作者程序。使用标准库与 R034 的独立公式。"""
from collections import Counter
from csv import DictReader
from hashlib import sha256
from io import StringIO
import json
from math import floor, log2, hypot
from pathlib import Path
from statistics import median
from subprocess import check_output

from sensor import sensor, f32
from projection import kernels, Point, scan
from predict import S, TAU

HERE = Path(__file__).resolve().parent
BASE = "8b8c56d612dd2368f768a570a1eed90c7ccd050e:05_算法代码/official_tangent/"
NAMES = {"main": "main", "aa": "aa", "thin": "narrow", "norm": "normalized", "x": "x"}


def blob(name):
    return check_output(["git", "show", BASE+name], cwd=HERE)


def records(name):
    for r in DictReader(StringIO(blob(name+".csv").decode("utf-8"))):
        yield {k: v if k in ("kind", "case", "ok", "failures", "active", "ids", "endpoint",
                             "lost", "added") else float(v) for k, v in r.items()}


def index(name, keys, count):
    rows = list(records(name))
    table = {tuple(r[k] for k in keys): r for r in rows}
    assert len(rows) == len(table) == count
    return table


def shift_ratio(s, x):
    # 正排 d z / dδ = 1。Cauchy–Binet 公式按列对展开，无须再求逆。
    r = hypot(1, s)
    d = 30*r+(s*x-.37)/r
    h, l, f = 29.63, 30*s+x, 30*(1+s*s)
    a, b, c = 1.15**2, .95**2, .15**2
    tr = (f/d**2)**2*(a*h*h+c*l*l+(a*s*s+c)*.25/(r*r)+b*d*d)
    det = f**4/d**6*(a*b*h*h+a*c*.25+b*c*l*l)
    dt = 4*tr/(r*d) - (f/d**2)**2*2*(a*h+b*d/r)
    dd = 6*det/(r*d) - f**4/d**6*2*a*b*h
    w = .3
    def ratio_prime(t, v, dv):
        return w*((t+w)*dv-v*dt)/(v+w*(t+w))**2
    plus = det+w*(tr+w)
    gain2 = det/plus
    assert gain2 > .000025
    return (ratio_prime(tr+2*w, plus, dd+w*dt)-ratio_prime(tr, det, dd))/(2*gain2)


def shifted_gradient(s, phase, g):
    # 只替换增益链中的内层求导点。逐核传播余下场景的亮度与一阶方向。
    order = sorted(kernels(s, phase, .37+1e-20j, True), key=lambda item: item[0].real)
    value, rate = g, 0.
    for _, identity, alpha, x in reversed(order):
        if Point.emits(alpha):
            correction = shift_ratio(s, x) if identity < 41 else 0.
            da = alpha.imag*1e20+alpha.real*correction
            color = .9 if identity < 41 else .2
            rate = rate*(1-alpha.real)+da*(color-value)
            value += alpha.real*(color-value)
    return rate


def verify():
    forecast = json.loads((HERE/"forecast.json").read_text(encoding="utf-8"))
    author = json.loads(blob("summary.json"))
    for field in ("tables", "input_code"):
        for name, digest in author[field].items():
            assert sha256(blob(name)).hexdigest() == digest
    phys = index("physical", ("s", "w", "kind"), 8)
    camera = index("views", ("case", "j", "s"), 240)
    trials = index("pairs", ("case", "j", "tau"), 480)
    paths = index("path", ("case", "j", "s", "endpoint"), 16)
    aa = index("aa", ("j", "s"), 48)
    singles = index("single", ("sigma", "aa"), 8)
    detail = {}
    pdiff = []
    for f in forecast["sensor"]:
        r = phys[f["s"], f["half_width"], f["color"]]
        pdiff.extend([abs(f["value"]-r["P"]), abs(f["slope"]-r["dP"])])
        assert r["surface"] <= 1e-12 and r["max16_32"] <= 1e-10 and abs(r["fd"]-r["dP"]) <= 1e-8
    assert max(pdiff) <= 1e-10
    detail["max_P_dP"] = max(pdiff)
    e1, e2, e3 = [], [], []
    for (sigma, on), r in singles.items():
        assert sigma in (.2, .4, 1., 2.) and on in (0, 1)
        v = sigma*sigma
        exact = on*v*.01/(v+.3)**2
        shifted = on*.01*(v+.3)**2/(v+.6)**3
        assert abs(r["C"]-(.5*v/(v+.3) if on else .5)) <= 2e-6
        assert abs(r["exact"]-exact) < 1e-14 and abs(r["shifted"]-shifted) < 1e-14
        assert abs(r["J"]-shifted) < (2e-6 if on else 1e-7)
        if on:
            e1.append(abs(r["J"]-exact))
            e2.append(abs(r["J"]-shifted))
        for k, h in enumerate((.01, .02)):
            fd = (r[f"high{k}"]-r[f"low{k}"])/(2*h)
            assert abs(fd-r[f"fd{k}"]) < 1e-13
            e3.append(abs(fd-exact))
    assert min(e1) > 5e-5 and max(e3) <= 1e-5
    detail["single"] = dict(min_error=min(e1), max_shift_error=max(e2), max_fd_error=max(e3))

    for mode, case in NAMES.items():
        w, x, anti = (.25 if mode == "thin" else .5), mode == "x", mode == "aa"
        stats, errors, out, result = {}, Counter(), [], {}
        def discrepancy(key, diff):
            stats[key] = max(stats.get(key, 0.), abs(diff))

        views = {}
        for f in forecast[mode]["views"]:
            j, s = f["j"], f["s"]
            row = camera[case, j, s]
            phase = (.17+j/48) % .5
            assert phase == row["phase"]
            p, dp = sensor(s, 0, w, x)
            assert f32(p) == row["P32"] == row["C"] and abs(row["C64"]-p) < 1e-12
            assert abs(dp-row["dP"]) < 1e-10 and abs(row["P"]-p) < 1e-10
            assert f32((f32(p)-row["Cp"])/row["T"]) == row["g"]
            assert abs(row["Cp"]-row["N"]*row["A"]) < 1e-14
            assert abs(row["beta"]*row["N"]-f32(p)) < 1e-14
            assert abs(row["coverage"]-(row["N"]-row["g"])*row["dA"]) < 1e-14
            assert abs(row["mix"]-row["A"]*row["dN"]) < 1e-14
            assert .75 <= row["beta"] <= 1.25 and .05 <= row["g"] <= .95
            assert abs(row["decomposition"]) <= 2e-6
            J = row["J"]
            if mode == "norm":
                assert abs(J-row["beta"]*row["dN"]) < 1e-14
            else:
                assert abs(J-row["mix"]-row["coverage"]-row["decomposition"]) < 1e-14
            assert (J*dp > 0 if x else J > 0 and dp < 0) and abs(J) >= .005 and abs(dp) >= .0001
            assert abs(f["J"]-row["J64"]) < 1e-12
            discrepancy("vs_J64", f["J"]-row["J64"])
            discrepancy("vs_J", f["J"]-J)
            discrepancy("vs_fd", J-row["fd"])
            assert abs((row["hi"]-row["lo"])/.004-row["fd"]) < 1e-13
            assert abs(J-row["fd"]) <= 4e-4
            fail = set() if abs(f["J"]-J) <= 2e-5 and f["J"]*J > 0 else {"explicit"}
            assert fail == set(row["failures"].split())
            ids = tuple(tuple(map(int, row[k].split())) for k in ("ids", "active"))
            assert all(scan(s, phase, d, anti, x)[2] == ids for d in (0, .002, -.002))
            assert row["min_gap"] > 0 and len(ids[1]) == row["nactive"]
            if anti:
                shifted = shifted_gradient(s, phase, f["g"])
                assert abs(shifted-aa[j, s]["shifted"]) < 1e-12 and aa[j, s]["official"] == J
                discrepancy("aa_shift_vs_J", shifted-J)
                discrepancy("aa_shift_vs_table", shifted-aa[j, s]["shifted"])
            views[j, s] = (row, ids, fail)
        result["single"] = sum(not v[-1] for v in views.values())
        hits = Counter()
        missing = 0
        for f in forecast[mode]["trials"]:
            j, tau = f["j"], f["tau"]
            r = trials[case, j, tau]
            step = r["step"]
            discrepancy("step", step-f["step"])
            assert abs(step) <= .01
            jac, residual, units, fail = [], [], [], set()
            q0, q1, l1 = 0, 0, 0
            for k, s in enumerate(S):
                row, ids, local = views[j, s]
                jac.append(row["J"])
                fail |= local
                p = sensor(s, 0, w, x)[0]
                a = sensor(s, tau, w, x)[0]
                b = sensor(s, step, w, x)[0]
                discrepancy("physical", b-r[f"physical{k}"])
                discrepancy("physical", a-r[f"target{k}"])
                assert abs(a-r[f"target{k}"]) < 1e-10 and abs(b-r[f"physical{k}"]) < 1e-10
                dr = f32(a)-f32(p)
                assert f32(a) == r[f"sensor{k}"] and dr == r[f"r{k}"]
                residual.append(dr)
                units.append(abs(dr)/2.**(floor(log2(f32(p)))-23))
                q0 += (p-a)**2
                q1 += (b-a)**2
                l1 += (r[f"after{k}"]-f32(a))**2
                fixed = True
                for endpoint in ("tau", "step"):
                    B, T, actual, gap = scan(s, row["phase"], r[endpoint], anti, x)
                    fixed &= actual == ids and gap > 0
                    if not r[f"fixed{k}"]:
                        path = paths[case, j, s, endpoint]
                        missing += 1
                        assert path["delta"] == r[endpoint]
                        assert path["tile_same"] == (ids[0] == actual[0])
                        assert path["active_same"] == (ids[1] == actual[1])
                        assert set(map(int, path["lost"].split())) == set(ids[1])-set(actual[1])
                        assert set(map(int, path["added"].split())) == set(actual[1])-set(ids[1])
                assert fixed == r[f"fixed{k}"] and r[f"gap{k}"] > 0
                if not fixed:
                    fail.add("path")
                model = B.real+row["g"]*T.real
                if mode == "norm":
                    model = row["beta"]*B.real/(1-T.real)
                discrepancy("model_after", model-r[f"after{k}"])
            assert min(units) == r["ulp"] and min(units) > 8
            assert sum(a*b for a, b in zip(jac, residual))/sum(a*a for a in jac) == step
            l0, e0, e1 = sum(a*a for a in residual), abs(tau), abs(step-tau)
            assert (l0, l1, e0, e1) == tuple(r[k] for k in ("L0", "L1", "E0", "E1"))
            assert abs(q0-r["Q0"]) < 1e-18 and abs(q1-r["Q1"]) < 1e-18
            if l1 > .25*l0:
                fail.add("image")
            assert (step*tau > 0 and e1 <= .99*e0 and q1 <= .99*q0 if x
                    else step*tau < 0 and e1 >= 1.01*e0 and q1 >= 1.01*q0)
            assert fail == set(r["failures"].split())
            errors.update(fail)
            hits[j] += int(not fail)
            out.append((l1/l0, e1/e0, q1/q0, int(bool(fail) != bool(f["fail"]))))
        result.update(count=sum(hits.values()), phases=sum(n == 4 for n in hits.values()),
                      failures=dict(errors), path_rows=missing, decisions_changed=sum(a[3] for a in out),
                      median_LEQ=[median(a[n] for a in out) for n in range(3)], max_abs=stats)
        summary = author["results"][case]
        assert summary["total"] == len(out) == 96 and summary["views"] == result["single"]
        assert all(summary[key] == result[key] for key in ("count", "phases", "failures"))
        detail[case] = result
    assert sum(detail[k]["path_rows"] for k in NAMES.values()) == len(paths)
    return detail


if __name__ == "__main__":
    assert __debug__
    report = json.dumps(verify(), sort_keys=True, indent=2, allow_nan=False)+"\n"
    print(report)
    path = HERE/"comparison.json"
    if path.exists():
        assert path.read_text(encoding="utf-8") == report
    else:
        path.write_text(report, encoding="utf-8", newline="\n")
