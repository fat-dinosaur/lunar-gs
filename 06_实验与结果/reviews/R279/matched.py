"""对照阶段。保留第一次 D/F/X，另按作者坐标边界、灰度精度与取向逐格复算五纹理。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from direct import interp, plane, corr, GH
from locked import TMP, PAIRS, STARTS, POL, gate, require
from source import FB, K, OUT, pose, W, H

MATCH = TMP / 'matched'


def image(pair):
    with np.load(POL / f'run/inputs/{pair}.npz') as f:
        a = np.sqrt(f['left'].astype(np.float32)/4095.).astype(float)
        a[~f['valid_left']] = np.nan
    return a


def closed(mat, x, y, d, g):
    # 先在齐次坐标验 0 <= u-d' <= u <= W-1 和 0 <= v <= H-1。
    u, v, w = mat @ np.array([x, y, np.ones(x.size), d])
    hit = (w > 0) & (v >= 0) & (v <= (H-1)*w) & (u <= (W-1)*w) & (u >= d)
    require(not np.any(hit & (g < 3)), 'closed vs nearest')
    out = np.where((g >= 3) & ~hit, 2, g).astype('u1')
    require(np.array_equal(out >= 6, g >= 6), 'changed comparison state')
    return out


def sqrt_filter(img, pl, scale):
    px, large, small, sn, cs = pl
    if scale is None:
        a, b, c = 1., 0., 1.
        cap = False
    else:
        high, low = large*scale-.49, small*scale-.49
        require(np.min(low) > -1e-10, 'negative eigenvalue')
        cap = high > 16.
        # 谱分解旋回原轴构造唯一半正定平方根。方向不同于首轮主轴乘积。
        f, g = [np.sqrt(np.maximum(0, e)) for e in (high, low)]
        a = cs*cs*f + sn*sn*g
        b = cs*sn*(f-g)
        c = sn*sn*f + cs*cs*g
    out = np.zeros(px.shape[1:])
    for i, m in GH:
        for j, n in GH:
            delta = np.array([b*i+c*j, a*i+b*j]).reshape(2, -1, 1)
            out += (m*n)*interp(img, px + delta)
    return out, cap


def compute(key, mat, a, b, pool, batch=768):
    with np.load(OUT / (key+'.npz')) as f:
        x, y, s, h = [f[name] for name in ('x', 'y', 's', pool)]
        g0 = closed(mat, x, y, s, f['g0'])
        g1 = closed(mat, x, y, h, f['g'+pool])
        idx = np.flatnonzero((g0 >= 4) & (g1 >= 4))
    out = {m+k: np.empty((len(idx), 2), dtype=typ)
           for k, typ in (('', float), ('_why', 'u1')) for m in 'DFVIX'}
    out['c'] = np.empty((len(idx), 2))
    for lo in range(0, len(idx), batch):
        cut = slice(lo, lo+batch)
        ii = idx[cut]
        hyp = [[plane(m, x[ii], y[ii], d[ii]) for m in (np.eye(3, 4), mat)] for d in (s, h)]
        c = np.array([.49/np.minimum(r[2], t[2]) for r, t in hyp])
        out['c'][cut] = c.T
        joint = c.max(axis=0)
        for j, (r, t) in enumerate(hyp):
            u = interp(a, r[0])
            out['D'][cut, j], out['D_why'][cut, j] = corr(u, interp(b, t[0]))
            moved = t[0] + np.array([24, 0])[:, None, None]
            out['X'][cut, j], out['X_why'][cut, j] = corr(u, interp(b, moved))
            for mode, scale in (('F', joint), ('V', c[j]), ('I', None)):
                u, cap1 = sqrt_filter(a, r, scale)
                v, cap2 = sqrt_filter(b, t, scale)
                out[mode][cut, j], out[mode+'_why'][cut, j] = corr(u, v, cap1 | cap2)
    np.savez(MATCH / f'{key}_{pool}.npz', idx=idx, g0=g0, g1=g1, **out)
    return len(idx)


if __name__ == '__main__':
    gate()
    MATCH.mkdir(exist_ok=True)
    for pair in PAIRS:
        other = ('B' if pair[0] == 'A' else 'A') + pair[1:]
        img, partner = image(pair), image(other)
        m = pose(pair)
        A = K @ np.column_stack((m[:3, :3] @ np.linalg.inv(K), m[:3, 3] / FB))
        for start in STARTS:
            key = f'{pair}_{start}'
            print(key, *(compute(key, A, img, partner, p) for p in 'tp'), flush=True)
