"""R204/R208. Renderable geometry, checked against archived interval enclosures."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REV = HERE.parents[1] / "reviews"
VEC = ROOT / "04_月球数据/ratio_geometry/vectors.json"
LOCK = {
    "vectors.json": "00fbbdd41248c57a43b0b7d43fcf2a88b9dfa6558865ae0d7df93a1e080e3c44",
    "R204/PROOF.md": "53ae111ce94c71850ccf956b34de4c359ca8cf4827350d1fe7b0251f037ff2e3",
    "R204/two.py": "553f8296938dcbe3abbfb5bed716129059bd1e8f69029f567894a0d45da4eab9",
    "R204/two.json": "2b9fab8cf33e52cee780d4e6cf59423464ec7cd43468124ec4c9147ac9d31d04",
    "R208/PROOF.md": "926d1fb8855fa3a971f1ff5e3e1f0f031582b149687aee54af3b8f68fc5671b7",
    "R208/area.py": "0b25e591229c934107e37a40df2c2dd680be0d3112f91e7bc8046a8d9e894be4",
    "R208/area.json": "f5591039dc6ea77d777512d0db3c5574864d5c477de355839c875769badad891",
    "R193/bounds.py": "7dd9eaf86e4ba712389259073823eec07d8c48ff411ca9bf0a517b0e539b9379",
}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def lf(path):
    return path.read_bytes().replace(bytes([13, 10]), b"\n")


def inside(values, interval):
    lo, hi = map(float, interval)
    check(np.min(values) >= lo and np.max(values) <= hi, str(interval))


def height(x, sign=1):
    return sign*2*np.exp(-np.sum(x*x, axis=-1)/2048)


def project(x, a, sign):
    return x-height(x, sign)[..., None]*a


def inverse(u, a, sign):
    x = u
    for _ in range(12):
        x = u+height(x, sign)[..., None]*a
    check(abs(project(x, a, sign)-u).max() < 2e-13, "inverse ray")
    return x


def transfer(u, a, j, other):
    x = inverse(u, a[2], 1)
    old = project(x, a[j], 1)
    y = inverse(old, a[j], other)
    result = project(y, a[2], other)
    delta = (a[2]-a[j])*(height(x)-height(y, other))[..., None]
    check(abs(result-u-delta).max() < 2e-13, "transfer direction")
    return result


def seams(a, case, y):
    """L, R, A=T1(R), B=T2(L). The second step uses both horizontal coordinates."""
    c, alt = case["center"], case["alternative"]
    m = np.stack([0*y+c, y], axis=-1)
    l, r = [transfer(m, a, j, alt) for j in (0, 1)]
    end1, end2 = transfer(r, a, 0, alt), transfer(l, a, 1, alt)
    baseline = a[0]-a[1]
    for p in (l, r, end1, end2):
        check(np.max(abs(p[..., 1]-y-(p[..., 0]-c)*baseline[1]/baseline[0])) < 2e-13,
              "line invariant")
    L, R, A, B = (p[..., 0] for p in (l, r, end1, end2))
    check(np.all((L < c) & (R > c) & (A > L) & (B < R)), "return order")
    inside(L-c, case["left"])
    inside(R-c, case["right"])
    inside(A-B, case["gap"])
    return np.column_stack([y, L, R, A, B, (A-B)*1e6])


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def data():
    for name, digest in LOCK.items():
        check(sha256(lf(VEC if name == "vectors.json" else REV/name)).hexdigest() == digest, name)
    old = json.loads(lf(REV/"R204/two.json"))["first"]
    area = json.loads(lf(REV/"R208/area.json"))
    views, = [row["views"] for row in json.loads(lf(VEC)) if row["k"] == 0]
    s, v = (unit(np.array([r[key] for r in views])) for key in ("s", "v"))
    a = v[:, :2]/v[:, 2:]
    b = s[:, :2]/s[:, 2:]
    w = (s[:, :2]+v[:, :2])/(s[:, 2:]+v[:, 2:])
    g = (w-b)[1]-(w-b)[0]
    for x, bound in zip(g, old["g"], strict=True):
        inside(x, bound)
    D = a[0]-a[1]
    check(g@D < 0, "texture sign")
    H = -np.outer(g, g)/(1024*(g@D))
    ell = s[:, 2]/(s[:, 2]+v[:, 2])
    # F is the log texture of the fixed target images, not a material map.
    u = np.linspace(-64., 64., 513)
    xy = np.stack(np.meshgrid(u, u), axis=-1)
    F = .5*np.sum((xy@H)*xy, axis=-1)
    check(F.min() >= -1e-14 and F.max() < float(old["F_upper"][1]), "target range")
    target = ell[:, None, None]*np.exp(F)
    check(np.min(target) > 0 and np.ptp(np.log(target[1]/target[0])) < 1e-14, "old images")
    a = np.vstack([a, .7*a[0]+.3*a[1]])
    v3 = unit(np.r_[a[2], 1.])
    U = s[0, 2]+v[0, 2]-v3[2]
    N = s[0, 1]+(77/63)*(U-s[0, 2])
    t = np.array([-np.sqrt(1-N*N-U*U), N, U])
    for x, bound in zip(np.r_[v3, t], area["view"]+area["sun"], strict=True):
        inside(x, bound)
    skew = D[1]/D[0]
    inside(skew, area["skew"])
    check(np.linalg.norm(a, axis=1).max() < .42 and U > .35, "geometry")
    info = dict(sha256_LF=LOCK, v=np.vstack([v, v3]).tolist(), s=np.vstack([s, t]).tolist(),
                a=a.tolist(), H=H.tolist(), ell=ell.tolist(), target_range=[target.min(), target.max()],
                skew=skew, bands=[])
    curves = {}
    y = np.linspace(-.5, .5, 201)
    for case in area["cases"]:
        c = case["center"]
        lo, hi = map(float, case["gap"])
        check((lo > 0 if c < 0 else hi < 0) and min(case["strict_slack"]) > 0,
              "archived geometric and radiometric inequalities")
        line = seams(a, case, y)
        curves[c] = line
        _, L, R, A, B, gap = line[100]
        info["bands"].append(dict(case=case, y0_m=dict(L=L, R=R, T1T2=A, T2T1=B), delta_um=gap))
    check(set(curves) == {-29, 34, -20, 20}, "band centres")
    return info, target, curves


def table(info):
    return (json.dumps(info, indent=2, allow_nan=False)+"\n").encode()


if __name__ == "__main__":
    info, target, curves = data()
    check(table(info) == lf(HERE/"source.json"), "source.json")
    print("2 target images, 4 bands at 201 ordinates each. Archived interval endpoints checked.")
