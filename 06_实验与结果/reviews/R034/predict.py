"""生成独立预测。模型采用连续实数公式，只有传感器读数刻意转 FP32。"""
import json
from collections import Counter
from math import floor, log2
from pathlib import Path

from projection import probe
from sensor import f32, sensor

GROUPS = ('main', 'aa', 'thin', 'norm', 'x')
S = (.75, -.9)
TAU = (-.004, -.002, .002, .004)


def physical(s, w, x):
    p0, dp = sensor(s, 0, w, x)
    differences = []
    for d in (0., *TAU):
        a, b = sensor(s, d, w, x)
        u, v = sensor(s, d, w, x, 5)
        differences.extend((abs(a-u), abs(b-v)))
    fd = (sensor(s, .0001, w, x)[0]-sensor(s, -.0001, w, x)[0])/.0002
    assert max(differences) <= 1e-10 and abs(fd-dp) <= 1e-8
    if w == 0:
        assert dp == 0 and p0 == .55
    return dict(s=s, half_width=w, color="x" if x else "y", value=p0,
                slope=dp, cross=max(differences), diff=abs(fd-dp))


def predict(mode):
    aa, w, x = mode == "aa", .25 if mode == "thin" else .5, mode == "x"
    views, trials = [], []
    for j in range(24):
        evaluations = []
        failures = []
        for s in S:
            p, dp = sensor(s, 0, w, x)
            evaluate, g, ids, gap, black, t = probe(s, j, aa, x, mode, p)
            f0, J, _ = evaluate(0)
            r, _, ok1 = evaluate(.002)
            l, _, ok2 = evaluate(-.002)
            flags = set()
            if not (dp*J > 0 and abs(dp) >= .0001 and abs(J) >= .005 if x
                    else dp <= -.0001 and J >= .005):
                flags.add("slope")
            if not (.75 <= g <= 1.25 if mode == "norm" else .05 <= g <= .95):
                flags.add("cal")
            if abs((r-l)/.004-J) > .0004:
                flags.add("fd")
            if not ok1[0] or not ok2[0]:
                flags.add("tile")
            if not ok1[1] or not ok2[1]:
                flags.add("active")
            assert abs(f0-p) < 1e-14
            evaluations.append((s, evaluate, p, J))
            views.append(dict(j=j, s=s, g=g, J=J, fd=(r-l)/.004, gap=gap, n=len(ids[0]),
                              active=len(ids[1]), T=t.real, dT=t.imag*1e20, B=black.real,
                              dB=black.imag*1e20, fail=sorted(flags)))
            failures.extend(flags)
        for tau in TAU:
            flags = set(failures)
            obs = [sensor(s, tau, w, x)[0] for s in S]
            dr = [f32(o)-f32(p) for o, (_, _, p, _) in zip(obs, evaluations)]
            step = sum(row[-1]*a for row, a in zip(evaluations, dr))/sum(row[-1]**2 for row in evaluations)
            if abs(step) > .01:
                flags.add("domain")
            if not (step*tau > 0 if x else step*tau < 0):
                flags.add("direction")
            L, L0, Q, Q0 = 0, 0, 0, 0
            for o, res, (s, evaluate, p, _) in zip(obs, dr, evaluations):
                if abs(res) <= 8*2.**(floor(log2(f32(p)))-23):
                    flags.add("ulp")
                for d in (tau, step):
                    v, _, branch = evaluate(d)
                    if not branch[0]:
                        flags.add("tile")
                    if not branch[1]:
                        flags.add("active")
                L += (v-p-res)**2
                L0 += res*res
                Q += (sensor(s, step, w, x)[0]-o)**2
                Q0 += (p-o)**2
            E = abs(step-tau)/abs(tau)
            if L > .25*L0:
                flags.add("L")
            if not (E <= .99 if x else E >= 1.01):
                flags.add("E")
            if not (Q <= .99*Q0 if x else Q >= 1.01*Q0):
                flags.add("Q")
            trials.append(dict(j=j, tau=tau, step=step, L=L/L0, Q=Q/Q0, E=E, fail=sorted(flags)))
    valid = [t for t in trials if not t["fail"]]
    count = Counter(t["j"] for t in valid)
    summary = dict(single=sum(not v["fail"] for v in views), pair=len(valid),
                   all4=sum(n == 4 for n in count.values()),
                   flags=dict(Counter(e for t in trials for e in t["fail"])))
    for key in ("E", "Q", "L", "step"):
        summary[key] = [op(t[key] for t in valid) for op in (min, max)] if valid else []
    for s in S:
        a = [v for v in views if v["s"] == s]
        for key in ("g", "J"):
            summary[f"{key}_{s}"] = [op(v[key] for v in a) for op in (min, max)]
    return dict(summary=summary, views=views, trials=trials)


if __name__ == "__main__":
    result = {"sensor": [physical(s, w, x) for s in S for w, x in
                         ((.5, False), (.25, False), (0, False), (.5, True))]}
    for mode in GROUPS:
        result[mode] = predict(mode)
        print(mode, result[mode]["summary"])
    file = Path(__file__).with_name("forecast.json")
    def serialize(value):
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return "[\n" + ",\n".join(serialize(x) for x in value) + "\n]"
        if isinstance(value, dict) and any(isinstance(x, dict) or
                                            (isinstance(x, list) and x and isinstance(x[0], dict))
                                            for x in value.values()):
            return "{\n" + ",\n".join(json.dumps(k)+": "+serialize(v) for k, v in value.items()) + "\n}"
        return json.dumps(value, allow_nan=False, sort_keys=True)
    data = serialize(result)+"\n"
    if file.exists():
        assert data == file.read_text(encoding="utf-8")
    else:
        file.write_text(data, encoding="utf-8", newline="\n")
