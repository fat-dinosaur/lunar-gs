"""R371 两核联合解冻。使用 pair.py 的渲染，复用已登记的人工输入。"""

import json
import math
import runpy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

api = runpy.run_path(str(Path(__file__).with_name("pair.py")))
FG, BG, IN = api["FG"], api["BG"], api["INIT"]
samples, render = api["SAMPLES"], api["render"]
pack, unpack = api["pack"], api["unpack"]
target = render([FG, BG])
FILE = Path(__file__).with_name("joint.json")


def bounds(front, B_gray=None, limit=0.8):
    """仅一个冻结前景，黑底。目标核的灰度在所有射线间共享。"""
    optical = np.array([-math.log1p(-front.alpha) *
                        math.exp(-0.5*((x-front.u+eye*front.d)/front.sigma(eye))**2)
                        for eye, x in samples])
    trans = np.exp(-optical)
    f = front.gray * (-np.expm1(-optical))
    # 目标不透明度可在 [0,limit] 中逐条射线任选，构成放松界。
    # 列为 不插入、插在最前、插在最后。分支分别为 k*c+b。
    k = np.stack([np.zeros_like(f), np.full_like(f, limit), limit*trans])
    b = np.stack([f, (1-limit)*f, f])
    ix = np.arange(len(f))

    def score(c):
        values = k*c+b
        signed = target-np.clip(target, values.min(axis=0), values.max(axis=0))
        return float(signed @ signed), signed

    if B_gray is None:
        # 求所有直线两两相交点及与目标值相交点，再逐段求二次极小。
        cuts = {0., 1.}
        for row in range(3):
            for dk, db in ([(k[row], target-b[row])] +
                           [(k[row]-k[j], b[j]-b[row]) for j in range(row)]):
                nz = dk != 0
                cuts.update(x for x in db[nz]/dk[nz] if 0 < x < 1)
        candidates = sorted(cuts)
        for low, high in zip(sorted(cuts), sorted(cuts)[1:]):
            mid = (low+high)/2
            v = k*mid+b
            which = np.where(target < v.min(axis=0), v.argmin(axis=0), v.argmax(axis=0))
            out = (target < v.min(axis=0)) | (target > v.max(axis=0))
            a = k[which, ix]*out
            if a @ a > 0:
                point = (a @ (target-b[which, ix])) / (a @ a)
                if low < point < high:
                    candidates.append(point)
        B_gray = min(candidates, key=lambda c: (score(c)[0], c))
    value, residual = score(B_gray)
    violated = abs(residual) > 1e-12
    trigger = value > 1e-4 and np.any(optical[violated] > 0.05)
    print("gate", "gray", B_gray, "SSE bound", value, "violations", int(violated.sum()),
          "unlock", trigger)
    for x in (10, 13):
        i = samples.index((1, x))
        roots = (target[i]-b[1:, i])/k[1:, i]
        print("R", x, "c >=", min(roots)) if target[i] >= f[i] else print(
            "R", x, "c <=", max(roots))
    return trigger


def joint(free, swap=False):
    first = replace(FG, d=2 if swap else 3)
    second = replace(IN, d=3 if swap else 2, gray=0.55 if free else IN.gray)
    v = np.r_[first.state(), second.state(), [first.gray, second.gray] if free else []]

    def scene(state):
        f, b = first.moved(state[:4]), second.moved(state[4:8])
        if free:
            f, b = replace(f, gray=state[8]), replace(b, gray=state[9])
        return [f, b]

    def residual(state):
        return render(scene(state))-target

    def valid(state):
        return (api["legal"](state[:4]) and api["legal"](state[4:8])
                and np.all((state[8:] >= 0) & (state[8:] <= 1)))

    r = residual(v)
    scores = [float(r @ r)]
    ratios = []
    reason = "budget"
    for _ in range(15):
        eps = 1e-5
        jac = np.column_stack([(residual(v+h)-residual(v-h))/(2*eps)
                               for h in eps*np.eye(len(v))])
        u, s, vt = np.linalg.svd(jac, full_matrices=False)
        ratio = float(s[-1]/s[0]) if s[0] > 1e-9 else 0.
        ratios.append(ratio)
        if ratio < 1e-3:
            reason = "rank"
            break
        if scores[-1] < 1e-24:
            reason = "small"
            break
        step = -vt.T @ ((u.T @ r)*s/(s*s+1e-3))
        for eta in (1., 0.5, 0.25):
            trial = v+eta*step
            if valid(trial):
                rt = residual(trial)
                if rt @ rt < scores[-1]:
                    scores.append(float(rt @ rt))
                    v, r = trial, rt
                    break
        else:
            reason = "no descent"
            break
    print("steps", len(scores)-1, "min ratio", min(ratios), "stop", reason,
          "SSE", scores[0], scores[-1])
    for k in scene(v):
        print("u,d,left,right,gray", k.u, k.d, k.left, k.right, k.gray)
    return [first, second], scene(v), scores[-1], reason


def multilayer():
    # 对任意有序区段，求一次插入在每个区段端点处的亮度响应。
    for a, b in ((0., 1.), (1., 0.)):
        f = 0.9*a + 0.09*b
        v = 0.9*a + 0.1*(0.8*0.5+0.2*0.9*b)
        end = [0.2*f+0.8*0.5, f+0.8*0.01*0.5]
        old = [f]+end
        gains = [0.5-f, 0.1*0.5-0.09*b, 0.01*0.5, 0.]
        lo, hi = f+0.8*min(gains), f+0.8*max(gains)
        print("interior", v, "whole", min(old), max(old), "intervals", lo, hi)
        assert not min(old) <= v <= max(old)
        assert lo-1e-12 <= v <= hi+1e-12


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    scenes = {}
    for free in (False, True):
        label = "S2" if free else "S1"
        print(label)
        trigger = bounds(replace(FG, d=3), None if free else IN.gray)
        # 直接联合对照无论门是否触发都运行，门未触发则不可算作其结果。
        initial, updated, sse, reason = joint(free)
        scenes[label] = (initial, updated, bool(trigger), reason)
        if sse > 1e-4 and bounds(updated[0], None if free else IN.gray):
            print("extra swap only")
            joint(free, swap=True)

    if sys.argv[1:] == ["--freeze"]:
        with FILE.open("x", encoding="utf-8", newline="\n") as f:
            json.dump({name: {"initial": [pack(k) for k in start],
                              "updated": [pack(k) for k in end],
                              "trigger": gate, "terminal": why}
                       for name, (start, end, gate, why) in scenes.items()},
                      f, indent=2, allow_nan=False)
            f.write("\n")
    elif sys.argv[1:]:
        raise SystemExit("仅首次写出人工核使用 --freeze")
    saved = json.loads(FILE.read_text("utf-8"))
    for label, (start, end, gate, why) in scenes.items():
        assert gate == saved[label]["trigger"] and why == saved[label]["terminal"]
        for key, contrast in (("initial", start), ("updated", end)):
            replay = [unpack(row) for row in saved[label][key]]
            diff = np.max(abs(render(replay)-render(contrast)))
            print("reload", label, key, diff)
            assert diff < 1e-10
    multilayer()


if __name__ == "__main__":
    main()
