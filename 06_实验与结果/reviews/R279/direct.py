"""额外全量核验 D/X/F。只在双候选双眼中心有效处取像，不读取参考列。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.ndimage import map_coordinates

from locked import TMP, PAIRS, STARTS, POL, gate
from source import FB, K, OUT, pose, W, H

DIR = TMP / 'direct'
DU, DV = (a.reshape(1, -1) * .004 for a in np.meshgrid(range(-3, 4), range(-3, 4)))
GH = ((0., 2/3), (-np.sqrt(3.), 1/6), (np.sqrt(3.), 1/6))


def image(pair):
    with np.load(POL / f'run/inputs/{pair}.npz') as f:
        a = np.sqrt(f['left'].astype(float)/4095)
        a[~f['valid_left']] = np.nan
    return a


def plane(mat, x, y, d):
    # 用源切面齐次坐标。斜对站的中心导数以商法则计算。
    cen = mat @ np.array([x, y, np.ones(x.size), d])
    scale = K[0, 0] * d / FB
    j = ((mat[:2, :2, None] - mat[2, :2, None] * (cen[:2] / cen[2])[:, None, :])
         * (scale / cen[2]))
    a = np.sum(j[0] * j[0], axis=0)
    b = np.sum(j[1] * j[1], axis=0)
    e = np.sum(j[0] * j[1], axis=0)
    theta = np.arctan2(2*e, a-b) / 2
    radius = np.hypot(2*e, a-b)
    large, small = (a+b+radius)/2, (a+b-radius)/2
    # 坐标顺序为行、列。分母随采样点变，中心雅可比仅用于补偿。
    pixels = []
    for k in (2, 1, 0):
        elements = (mat[k, 0]*DU + mat[k, 1]*DV)*scale[:, None] + cen[k, :, None]
        if k == 2:
            w = elements
        else:
            pixels.append(elements/w)
    return np.array(pixels), large, small, np.sin(theta), np.cos(theta)


def interp(img, px):
    return map_coordinates(img, px, order=1, mode='constant', cval=np.nan,
                           prefilter=False)


def compensated(img, pl, c):
    px, large, small, sn, cs = pl
    major = np.sqrt(np.maximum(0, c*large-.49))
    minor = np.sqrt(np.maximum(0, c*small-.49))
    out = np.zeros(px.shape[1:])
    for g, m in GH:
        for h, n in GH:
            delta = np.array([g*major*sn + h*minor*cs,
                              g*major*cs - h*minor*sn])
            out += (m*n)*interp(img, px + delta[:, :, None])
    return out, major > 4


def corr(a, b, too_big=False):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    s, t = [(v*v).mean(axis=1)**.5 for v in (a, b)]
    # 1/2/4 为源不全、对站不全、过模糊。8/16 为各自低方差。
    why = ((~np.isfinite(s)).astype('u1') + 2*(~np.isfinite(t)).astype('u1')
           + 4*np.uint8(too_big) + 8*(s < .005).astype('u1') + 16*(t < .005).astype('u1'))
    return np.divide((a*b).mean(axis=1), s*t, out=np.full_like(s, np.nan),
                     where=(why == 0)), why


def compute(key, mat, a, b, pool, batch=768):
    with np.load(OUT / (key+'.npz')) as f:
        # 源 S 有值集合中，按双眼最近格有效，未以 Q 或目标深度挑选。
        idx = np.flatnonzero((f['g0'] >= 4) & (f['g'+pool] >= 4))
        y, x, s, h = (f[name][idx] for name in ('y', 'x', 's', pool))
    out = {k: np.empty((idx.size, 2), dtype=dt)
           for d, dt in (('', float), ('_why', 'u1')) for k in ('D'+d, 'F'+d, 'X'+d)}
    eye = np.eye(3, 4)
    for lo in range(0, idx.size, batch):
        cut = slice(lo, lo+batch)
        hyp = [[plane(m, x[cut], y[cut], d[cut]) for m in (eye, mat)] for d in (s, h)]
        c = .49/np.minimum.reduce([pl[2] for item in hyp for pl in item])
        for j, (src, tgt) in enumerate(hyp):
            u = interp(a, src[0])
            out['D'][cut, j], out['D_why'][cut, j] = corr(u, interp(b, tgt[0]))
            displaced = tgt[0] + np.array([24, 0])[:, None, None]
            out['X'][cut, j], out['X_why'][cut, j] = corr(u, interp(b, displaced))
            u, left_cap = compensated(a, src, c)
            v, right_cap = compensated(b, tgt, c)
            out['F'][cut, j], out['F_why'][cut, j] = corr(u, v, left_cap | right_cap)
    np.savez(DIR / (key+'_'+pool+'.npz'), idx=idx, **out)
    return len(idx)


if __name__ == '__main__':
    gate()
    DIR.mkdir(exist_ok=True)
    for pair in PAIRS:
        other = ('B' if pair[0] == 'A' else 'A') + pair[1:]
        img, partner = image(pair), image(other)
        m = pose(pair)
        A = K @ np.column_stack((m[:3, :3] @ np.linalg.inv(K), m[:3, 3] / FB))
        for start in STARTS:
            key = f'{pair}_{start}'
            print(key, *(compute(key, A, img, partner, p) for p in 'tp'), flush=True)
