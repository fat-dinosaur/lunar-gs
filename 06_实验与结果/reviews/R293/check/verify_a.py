"""R293 A 站的独立复算。仅输出逐带计数与未归一化的误差平方和。"""
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

for lib in ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "BLIS"):
    os.environ[lib + "_NUM_THREADS"] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[2] / "records"
LABELS = HERE.parents[1] / "R278"
BASE = HERE.parents[4] / "dec29-polar/local/polar"
SHAPE = (1216, 1936)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked(path, digest):
    require(path.resolve() == path, path.name)
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, path.name)
    return path


def sources():
    ref = checked(RECORDS / "E042/scores.json",
                  "a9bc5601198bfe880bdb2cda86b26abaf889b2d40ede3ac3e5af69605b72fcbd")
    views = checked(RECORDS / "E044/predictions.json",
                    "61550e23fc28d2f041b25bf163895507079fd8f7cd8c93af5b8bbdce973e7350")
    checked(LABELS / "terrain278.py",
            "69e7851c74cf8bb3a27d2290c60c75bd5f2123921f7573a2263479953601307f")
    checked(LABELS / "reader1.json",
            "03fba7d2d838d6875d1c2bc374da8f566bfc86e54928a30e25c2560e440c6977")
    checked(LABELS / "reader2.json",
            "7984850f4b1775dffaf58c885d572ffd6777a3add49ff8d399352d8afbee463c")
    sys.path.insert(0, str(LABELS))
    import terrain278
    require(Path(terrain278.__file__).resolve() == LABELS / "terrain278.py", "标签入口")
    terrain = terrain278.masks("A")["lower"]
    stamp = json.loads(ref.read_bytes())["A"]
    view = json.loads(views.read_bytes())["views"]
    with np.load(checked(BASE / "eval/A.npz", stamp["reference_sha256"]),
                 allow_pickle=False) as f:
        Q, z = f["q"], f["depth_m"].astype(float, copy=False)
    require(Q.shape == z.shape == SHAPE and Q.dtype == bool and Q.sum() == stamp["q"]
            and np.isfinite(z[Q]).all() and (z[Q] > 0).all(), "Q 格式")
    cameras, lights = [], []
    support, bright = Q.copy(), terrain.copy()
    for name in ("A_30", "A_270"):
        with np.load(checked(BASE / "run/predictions" / (name + ".npz"),
                             view[name]["sgbm_sha256"]), allow_pickle=False) as f:
            d = f["disparity_px"]
            require(d.shape == SHAPE, "S 形状")
            support &= np.isfinite(d)
            del d
        with np.load(checked(BASE / "run/inputs" / (name + ".npz"),
                             view[name]["input_sha256"]), allow_pickle=False) as f:
            cameras.append(f["K"])
            dn, valid = f["left"], f["valid_left"]
            require(dn.shape == valid.shape == SHAPE and dn.dtype == np.uint16
                    and valid.dtype == bool and dn.max() <= 4095, "左片格式")
            lights.append(dn)
            bright &= valid & (dn >= 16) & (dn <= 4094)
    K = cameras[0]
    require(np.array_equal(K, cameras[1]) and K[0, 0] > 0 and K[1, 1] > 0
            and K[0, 1] == K[1, 0] == 0 and np.array_equal(K[2], [0, 0, 1]), "K 格式")
    starts = range(96, 1057, 192)
    require(sum(support[y:y+64, 400:1904].sum() for y in starts) == 259124, "双 S")
    return Q, z, terrain, lights, K, support & bright


def slopes(a, b, x, y):
    # 两条弦正比例于 e1+a(x,y,1) 和 e2+b(x,y,1)。
    # 相机系共法向 (-a,-b,D) 与两弦点积均为零。
    D = 1 + a*x + b*y
    c, s = math.cos(math.radians(23)), math.sin(math.radians(23))
    up = c*b - s*D
    good = up < 0
    p = np.divide(a, up, where=good, out=np.zeros_like(up))
    q = np.divide(-s*b - c*D, up, where=good, out=np.zeros_like(up))
    return good & (p*p + q*q <= 1), p, q


def strip(arrays, y0, h):
    Q, z, terrain, lights, K, enabled = arrays
    v, u = np.nonzero(enabled[y0:y0+64, 400:1904])
    v, u = v + y0, u + 400
    keep = np.ones(len(v), bool)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        near = v + dy, u + dx
        far = v + h*dy, u + h*dx
        keep &= ~(Q[near] & (abs(z[near] - z[v, u]) > .25))
        keep &= Q[far] & terrain[far] & (abs(z[far] - z[v, u]) <= .25)
    v, u = v[keep], u[keep]
    fx, fy = K[0, 0], K[1, 1]
    zl, zr, zt, zb = z[v, u-h], z[v, u+h], z[v-h, u], z[v+h, u]
    a = fx*(zr-zl)/(h*(zr+zl))
    b = fy*(zb-zt)/(h*(zb+zt))
    ok, p, q = slopes(a, b, (u-K[0, 2])/fx, (v-K[1, 2])/fy)
    i, j = (np.log(dn[v[ok], u[ok]].astype(float)) for dn in lights)
    return np.column_stack((p[ok], q[ok], i, j, i-j))


def sse(training, test, k):
    if len(training) < 1000 or len(test) < 256:
        return "", ""
    delta = test[:, :2] - training[:, :2].mean(axis=0)
    if k:
        center = training[:, k].mean()
        t = training[:, k] - center
        den = t @ t
        require(den > 0, "退秩")
        beta = (t @ (training[:, :2] - training[:, :2].mean(axis=0))) / den
        delta -= np.outer(test[:, k] - center, beta)
    return tuple(float(d @ d) for d in delta.T)


def main():
    arrays = sources()
    rows = []
    for span in (4, 16):
        samples = [strip(arrays, 96 + 192*j, span//2) for j in range(6)]
        for i, test in enumerate(samples):
            train = np.vstack(samples[:i] + samples[i+1:])
            for k, model in ((0, "mean"), (2, "i30"), (3, "i270"), (4, "ratio")):
                rows.append((span, i, len(train), len(test), model, *sse(train, test, k)))
            del train
    with (HERE / "a.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("span", "fold", "train", "test", "model", "sse_p", "sse_q"))
        writer.writerows(rows)
    print("A 站复算完成，共", len(rows), "行")


if __name__ == "__main__":
    main()
