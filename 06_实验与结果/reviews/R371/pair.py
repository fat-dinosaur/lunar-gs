"""R371 两核重合成。仅用 26 个人工像素拟合四个横向变量。"""

import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_name("pair.json")
RHO = 0.995
CAM = dict(focal_px=100.0, baseline_m=1.0)
SAMPLES = [(eye, x) for eye in (0, 1) for x in range(4-eye, 17-eye)]


@dataclass(frozen=True)
class Blob:
    u: float
    d: float
    left: float
    right: float
    alpha: float
    gray: float

    def sigma(self, eye):
        return self.right if eye else self.left

    def state(self):
        return np.array([self.u, self.d, math.log(self.left), math.log(self.right)])

    def moved(self, state):
        u, d, log_l, log_r = state
        return replace(self, u=u, d=d, left=math.exp(log_l), right=math.exp(log_r))


FG = Blob(14, 4, 1.5, 1.5, 0.9, 0.9)
BG = Blob(10, 1, 2.0, 1.6, 0.8, 0.4)
INIT = Blob(10, 2, 1.4, 2.2, 0.8, 0.4)


def pixel(blobs, eye, x, base=0.0, conditional_left=None):
    """从近到远按所有端点分段。视差宽为 1，故密度等于该射线光学厚度。"""
    layers = []
    for k, obj in enumerate(blobs):
        dx = x - (obj.u-eye*obj.d)
        g = math.exp(-0.5*(dx/obj.sigma(eye))**2)
        rate = -math.log1p(-obj.alpha)*g
        z = obj.d
        if conditional_left is not None:
            assert eye == 0
            z += (1-conditional_left[k]*obj.right/obj.left)*dx
        layers.append((z-0.5, z+0.5, rate, obj.gray))

    ends = sorted({x for lo, hi, _, _ in layers for x in (lo, hi)}, reverse=True)
    T, score = 1., 0.
    for high, low in zip(ends, ends[1:]):
        # 端点闭开不影响积分。每段只访问在该段内常量有效的核。
        active = [(r, gray) for lo, hi, r, gray in layers if lo <= low and high <= hi]
        total = sum(r for r, _ in active)
        if total:
            weight = -math.expm1(-total*(high-low))
            score += T*weight*sum(r*gray for r, gray in active)/total
            T *= 1-weight
    return score+T*base, 1-T


def render(blobs, base=0.0):
    return np.array([pixel(blobs, eye, x, base)[0] for eye, x in SAMPLES])


def legal(v):
    u, d, l, r = v
    return (0.25 <= d <= 8 and 4 <= u <= 16 and 3 <= u-d <= 15
            and math.log(0.25) <= min(l, r) <= max(l, r) <= math.log(8)
            and abs(1 - RHO*math.exp(r-l)) <= 0.65)


def estimate(frozen, truth, initial=INIT, base=0.0):
    target = render(truth, base)

    def residual(state):
        return render([frozen, initial.moved(state)], base) - target

    state = initial.state()
    errors = residual(state)
    track = [(float(errors @ errors), *state[:2], initial.left, initial.right)]
    for _ in range(15):
        if track[-1][0] < 1e-24:
            break
        eps = 1e-5
        jac = np.column_stack([(residual(state+axis)-residual(state-axis))/(2*eps)
                               for axis in eps*np.eye(4)])
        u, s, vt = np.linalg.svd(jac, full_matrices=False)
        if s[0] < 1e-9:
            break
        use = s >= 1e-3*s[0]
        step = -vt[use].T @ ((u[:, use].T @ errors)*s[use]/(s[use]**2 + 1e-3))
        for fraction in (1., 0.5, 0.25):
            trial = state + fraction*step
            if legal(trial):
                test = residual(trial)
                loss = float(test @ test)
                if loss < track[-1][0]:
                    state, errors = trial, test
                    track.append((loss, *state[:2], *np.exp(state[2:])))
                    break
        else:
            break
    return initial.moved(state), np.array(track)


def pack(blob):
    """局部针孔映射，f=100 px，B=1 m，竖向屏幕宽固定 1 px。"""
    u, d, l, r = blob.u, blob.d, blob.left, blob.right
    uv = np.array([[l*l, RHO*l*r, 0], [RHO*l*r, r*r, 0], [0, 0, 1.]])
    # (L,R,V) -> (X,Y,Z) = (L/d, V/d, 100/d)，在 V=0 求导
    j = np.array([[1/d-u/d**2, u/d**2, 0], [0, 0, 1/d], [-100/d**2, 100/d**2, 0]])
    cov = j @ uv @ j.T
    block = cov[np.ix_([0, 2], [0, 2])]
    theta = math.atan2(2*block[0, 1], block[0, 0]-block[1, 1])/2
    small, large = np.linalg.eigvalsh(block)
    assert min(small, large, cov[1, 1]) > 0
    return dict(center=[u/d, 0., 100/d],
                axes=np.sqrt([large, cov[1, 1], small]).tolist(),
                quat_wxyz=[math.cos(theta/2), 0., -math.sin(theta/2), 0.],
                covariance=cov.tolist(), alpha=blob.alpha, gray=blob.gray)


def unpack(row):
    w, x, y, z = row["quat_wxyz"]
    assert x == z == 0 and abs(w*w+y*y-1) < 1e-12
    c, s = w*w-y*y, -2*w*y
    rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    assert min(row["axes"]) > 0 and np.linalg.det(rotation) > 0
    cov = rotation @ np.diag(np.square(row["axes"])) @ rotation.T
    assert np.allclose(cov, row["covariance"], atol=1e-10, rtol=1e-12)
    X, Y, Z = row["center"]
    assert Y == 0 and Z > 0
    u, d = 100*X/Z, 100/Z
    j = np.array([[100., 0, -u], [100., 0, -(u-d)], [0, 100., 0]]) / Z
    uv = j @ cov @ j.T
    l, r, vertical = np.sqrt(np.diag(uv))
    assert abs(vertical-1) < 1e-10 and abs(uv[0, 1]/(l*r)-RHO) < 1e-10
    return Blob(u, d, l, r, row["alpha"], row["gray"])


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    results = {}
    for name, fixed_d, gray, base in [("clean", 4, None, 0.), ("wrong", 3, None, 0.),
                                      ("same", 4, 0.5, 0.), ("blank", 4, 0.5, 0.5)]:
        front, back, first = [(k if gray is None else replace(k, gray=gray))
                              for k in (FG, BG, INIT)]
        fixed = replace(front, d=fixed_d)
        fitted, trace = estimate(fixed, [front, back], first, base)
        results[name] = [fixed, fitted]
        print(name, "steps", len(trace)-1, "SSE", trace[0, 0], trace[-1, 0],
              "last (u,d,L,R)", trace[-1, 1:])
        assert np.all(np.diff(trace[:, 0]) < 0)
        if name == "wrong":
            # 仅作诊断，不用参考择步。
            idx = np.argmin(abs(trace[:, 2]-BG.d))
            print("wrong nearest step", idx, trace[idx, :3])

    if sys.argv[1:] == ["--freeze"]:
        with FILE.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(dict(camera=CAM, rho=RHO, initial=[pack(FG), pack(INIT)],
                           updated=[pack(k) for k in results["clean"]]),
                      f, indent=2, allow_nan=False)
            f.write("\n")
    elif sys.argv[1:]:
        raise SystemExit("仅首次写出人工核使用 --freeze")
    saved = json.loads(FILE.read_text("utf-8"))
    assert saved["camera"] == CAM and saved["rho"] == RHO
    for key, direct in (("initial", [FG, INIT]), ("updated", results["clean"])):
        replay = [unpack(row) for row in saved[key]]
        diff = np.max(abs(render(replay)-render(direct)))
        print("reload", key, diff)
        assert diff < 1e-10

    dark = render([FG, replace(BG, gray=0)])
    print("wrong appearance SSE", [np.sum((render([FG, replace(
        BG, left=t*BG.left, right=t*BG.right)])-dark)**2) for t in (1, 0.5)])
    other = [Blob(0, 6, 1, 1, 0.75, 1), Blob(1, 6, 1, 1, 0.75, 0)]
    print("fixed", pixel(other, 0, 1))
    for rho in (0.25, 0.75):
        print("conditioned", rho, pixel(other, 0, 1, conditional_left=[rho, RHO]))


if __name__ == "__main__":
    main()
