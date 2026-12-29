"""合成反证、Jacobian 差分、封存后独立显式矩阵抽查，不使用参考或区域。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct
from predict import (ARMS, CACHE, TOPS, anchor, engine, images, indices,
                     refine, require, verify)


def artificial():
    lib = engine()
    h, w = 21, 48
    y, x, d = 10, 30, 9.
    v, u = np.mgrid[:h, :w]
    ok = np.ones((2, h, w), np.uint8)
    d0 = np.full((1, w), np.nan)
    d0[0, x] = d

    def out(a, b, vl=ok, vr=ok):
        ans = refine(lib, (a, b, vl, vr), d0, y)
        return np.array([ans[m][0, x] for m in ARMS]), ans["info"][:, 0, x]

    def texture(t):
        return .38+.09*np.sin(.63*t+.25*v)+.06*np.cos(.3*t-.48*v)
    l = np.stack([texture(u), texture(u+2)])
    r = np.stack([.03+1.1*texture(u+9.31), .1+.8*texture(u+2+9.31)])
    pred, code = out(l, r)
    require(abs(pred-9.31).max() < .01 and code[0] == 3, "direction")
    require(abs(pred-direct.one(l, r, x, y, d)).max() < 1e-9, "direct")
    for alt in (1.-r, np.full_like(r, .25)):
        a, c = out(l, alt)
        require((a == d).all() and c[0] == 0, "polarity/constant")
    hole = ok.copy()
    hole[1, y, x-int(d)-6] = 0
    a, c = out(l, r, ok, hole)
    require(c[0] == 1 and (a == a[0]).all(), "single lamp")
    z = np.array([.16, -.052, .073])
    probe = np.empty(15)
    require(lib.probe(w, h, x, y, d, l[0], r[0], ok[0], z, probe), "probe")
    vv, uu = np.mgrid[-4:5, -4:5].reshape(2, -1)
    phi = np.column_stack([np.ones(81), uu/4., vv/4.])
    q = l[0, y+vv, x+uu]
    q = (q-q.mean()) / np.linalg.norm(q-q.mean())

    def resid(t):
        zz = direct._cubic(r[0], y+vv, x+uu-d-phi@t)[0]
        p = (zz-zz.mean())/np.linalg.norm(zz-zz.mean())
        return p-q*(q@p)
    e = resid(z)
    dh = 2e-6
    jac = np.array([(resid(z+b)-resid(z-b))/(2*dh) for b in np.eye(3)*dh]).T
    err = max(abs(probe[0]-e@e), abs(probe[3:6]+jac.T@e).max(),
              abs(probe[6:].reshape(3, 3)-jac.T@jac).max())
    require(err < 1e-8, "Jacobian")
    print("synthetic d=9.31", pred, "normal-equations max discrepancy", err)

    # 相反标定漂移。所用窗口内为精确二次式，窗外仅截短远端数值。
    amp = np.array([.012, .006])[:, None, None]
    delta = np.array([.2, -.2])[:, None, None]
    l = np.clip(.2+amp*(u-x)**2, 0, 1)
    r = np.clip(.2+amp*(u-x+d+delta)**2, 0, 1)
    for mode in ("continuous", "DN12"):
        if mode == "DN12":
            l, r = [np.sqrt(np.rint(a*a*4095.)/4095.) for a in (l, r)]
        a, c = out(l, r)
        require(abs(a-direct.one(l, r, x, y, d)).max() < 1e-9 and c[0] == 3 and
                ((c[1:] & 3) == 3).all() and abs(a[0]-d) > .12 and abs(a[1]-d) < .001,
                "counterexample")
        print(mode, "E,U,G offsets", a-d, "codes", c)


def spot():
    verify()
    idx = indices()
    maximum = np.zeros(3)
    counts = np.zeros(4, int)
    for site in "ABC":
        img = images(site, idx)
        l, r, vl, vr = img
        # 每站第一条带，先按行列排序，只要求两灯采样完整，不用预测值挑点。
        t = TOPS[0]
        d = anchor(idx, site, t)
        rows, cols = np.where(np.isfinite(d))
        y = rows+t+16
        j = np.floor(cols-d[rows, cols]).astype(int)
        valid = (cols >= 5) & (cols+5 < l.shape[-1]) & (j >= 6) & (j+7 < r.shape[-1])
        for mask, xx, offsets in ((vl, cols, range(-5, 6)), (vr, j, range(-6, 8))):
            for du in offsets:
                for dv in range(-4, 5):
                    valid &= mask[:, y+dv, np.clip(xx+du, 0, l.shape[-1]-1)].all(0)
        select = np.flatnonzero(valid)
        require(len(select) >= 10, "spot check")
        with np.load(CACHE / f"{site}_{t}.npz", allow_pickle=False) as f:
            pred = np.stack([f[k] for k in ARMS])
            info = f["info"]
        for k in select[np.linspace(0, len(select)-1, 10, dtype=int)]:
            i, x = rows[k], cols[k]
            ref = direct.one(l, r, x, y[k], d[i, x])
            maximum = np.maximum(maximum, abs(pred[:, i, x]-ref))
            counts[info[0, i, x]] += 1
        del img, l, r, vl, vr
    print("30 spots: mask counts", counts, "E,U,G max abs px", maximum)
    require(maximum.max() < 1e-7, "spot discrepancy")


if __name__ == "__main__":
    artificial()
    if sys.argv[1:] == ["--spot"]:
        spot()
