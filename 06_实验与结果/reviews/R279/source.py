"""R279 第一阶段。逆深度投影，不使用 E057 预测列与任何作者实现。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from locked import (REC, TMP, LAB, POL, INI, PAIRS, STARTS, checked, gate, load,
                    require, save)

# 旧评估包只在 E057 验锁后取得，以下为本次复核时的本机指纹。
EVAL = {'A': 'eb8ebcfa3c08da04a98b17029c35c4296840921068ca8d5674a2c63021cd8861',
        'B': 'bcfeedce990d322eee9457331d257e4c8ff6f77c7c8ca33ac734c99f7b27bb54'}
OUT = TMP / 'base'
CAL = load(REC / 'E042' / 'predictions.json')
K = np.array(CAL['K'])
FB = K[0, 0] * CAL['baseline_m']
W, H = 1936, 1216


def pose(pair):
    name = '270' if pair.endswith('_30') else '30'
    motion = np.array(load(REC / 'E042' / 'poses.json')['B'][name]['transform'])
    # 约定 A 至 B。反向用线性方程解出逆阵。
    require(abs(np.linalg.det(motion[:3, :3]) - 1) < 1e-11, 'rotation')
    require(np.max(abs(motion[:3, :3].T @ motion[:3, :3] - np.eye(3))) < 1e-11, 'rigid')
    return motion if pair.startswith('A') else np.linalg.solve(motion, np.eye(4))


def calibrated(pair):
    with np.load(POL / 'run' / 'inputs' / f'{pair}.npz') as f:
        require(np.array_equal(K, f['K']) and CAL['baseline_m'] == f['baseline_m'], 'camera')
        return f['valid_left'], f['valid_right'], f['roi']


def reference(pair):
    st = pair[0]
    path = POL / 'eval' / f'{st}.npz'
    checked(path, EVAL[st])
    left, right, roi = calibrated(pair)
    with np.load(path) as f:
        q, z, d = f['q'], f['depth_m'], f['disparity_px']
    require(q.dtype == bool and q.shape == z.shape == d.shape == (H, W), 'reference')
    for y0 in range(0, H, 64):
        cut = np.s_[y0:y0 + 64]
        sel = np.isfinite(z[cut])
        require(np.array_equal(sel, np.isfinite(d[cut])), 'reference support')
        require(np.all(z[cut][sel] > 0) and np.all(abs(z[cut][sel]*d[cut][sel]-FB) < 1e-10),
                'reference calibration')
        y, x = np.where(q[cut])
        y = y + y0
        require(np.all(roi[y, x] & left[y, x] & np.isfinite(z[y, x])), 'Q left')
        r = np.floor(x - d[y, x] + .5).astype(int)
        require(np.all((0 <= r) & (r < W)) and np.all(right[y, r]), 'Q right')
    return q, z, d


def initial(pair, start, method, disparity):
    path = LAB / f'e49/run/{pair}_{method}_{start}/init.npz'
    with np.load(path) as f:
        m, start_d, raw = f['mask'], f['start'], f['raw']
    require(np.array_equal(m, np.isfinite(disparity)), 'init support')
    require(np.array_equal(disparity[m], start_d), 'init disparity')
    require(np.all(abs(start_d.astype(float) * raw - FB) < 0.0002), 'init depth')
    y = m.nonzero()[0]
    return raw[(16 <= y) & (y < 80)].astype(float)


def project(mat, target, y, x, disp):
    """将 [u, v, 1, d] 映射到 [U*w, V*w, w]，w=Z_target/Z_source。"""
    left, right, s = target
    g = np.zeros(x.size, dtype=np.uint8)
    idx = np.flatnonzero(np.isfinite(disp))
    u, v, w = mat @ np.array([x[idx], y[idx], np.ones(idx.size), disp[idx]])
    g[idx] = 1
    pos = w > 0
    idx, w = idx[pos], w[pos]
    a, b = u[pos] / w, v[pos] / w
    d = disp[idx] / w
    i, j, k = np.floor(np.array((a, b, a-d)) + 0.5).astype(np.int64)
    g[idx] = 2
    ok = (i >= 0) & (i < W) & (k >= 0) & (k < W) & (j >= 0) & (j < H)
    i, j, k, d, idx = i[ok], j[ok], k[ok], d[ok], idx[ok]
    g[idx] = 3
    ok = left[j, i] & right[j, k]
    i, j, d, idx = i[ok], j[ok], d[ok], idx[ok]
    g[idx] = 4
    ok = (i > 0) & (i < W-1) & (j > 0) & (j < H-1)
    i, j, d, idx = i[ok], j[ok], d[ok], idx[ok]
    st = np.array([s[j+dy, i+dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    span, r = np.ptp(st, axis=0), d-st[4]
    g[idx[np.isfinite(span)]] = 5
    ok = span <= 2
    g[idx[ok]] = np.where(r[ok] < -2, 6, np.where(r[ok] <= 2, 7, 8))
    return g


def components(mask, y, x):
    """在条带中原超米集合上四连通。保留水平跨度超过百格者。"""
    todo = set((y[mask] * W + x[mask]).tolist())
    large = np.zeros(mask.size, np.uint8)
    groups = []
    while todo:
        cluster = [todo.pop()]
        for p in cluster:
            for t in (p-W, p+W, p-1, p+1):  # 评分列远离两条竖边
                if t in todo:
                    cluster.append(t)
                    todo.remove(t)
        if max(p % W for p in cluster) - min(p % W for p in cluster) + 1 > 100:
            groups.append(sorted(cluster))
    for n, cluster in enumerate(sorted(groups), 1):
        large[np.isin(y*W + x, cluster)] = n
    return large


def generate(pair, locked):
    other = ('B' if pair[0] == 'A' else 'A') + pair[1:]
    with np.load(POL / 'run/predictions' / f'{other}.npz') as f:
        target = (*calibrated(other)[:2], f['disparity_px'])
    with np.load(POL / 'run/predictions' / f'{pair}.npz') as f:
        s, z = f['disparity_px'], f['depth_m']
    with np.load(INI / f'{pair}.npz') as f:
        p = f['disparity_px']
    require(np.array_equal(np.isfinite(s), np.isfinite(p)), 'S/photo mask')
    motion = pose(pair)
    mat = K @ np.column_stack((motion[:3, :3] @ np.linalg.inv(K), motion[:3, 3] / FB))
    q, zr, dr = reference(pair)
    for start in STARTS:
        key = f'{pair}_{start}'
        cut = np.s_[start+16:start+80]
        y, x = np.where(np.isfinite(s[cut]))
        y += start + 16
        require(y.size == locked['blocks'][key]['n'], 'row count')
        a, b = s[y, x].astype(float), p[y, x].astype(float)
        with np.load(LAB / f'e56/run/{key}.npz') as f:
            peaks = f['T'][:, :2, 0]
        require(peaks.shape == (len(a), 2), 'T order')
        require(np.all((peaks == -1) | ((64 <= peaks) & (peaks <= 367))), 'T range')
        eligible = (peaks > 0) & (np.abs(peaks-a[:, None]) > 2)
        pick = (eligible.any(axis=1) * (eligible.argmax(axis=1) + 1)).astype('u1')
        t = np.where(pick > 0, peaks[np.arange(a.size), pick.astype(int)-1], np.nan)
        b[abs(b-a) <= 2] = np.nan
        old = initial(pair, start, 'sgbm', s[start:start+96])
        photo = initial(pair, start, 'photo', p[start:start+96])
        states = [project(mat, target, y, x, d) for d in (a, t, b)]
        # Q 与深度只参与分母及以下的标签，不参加几何状态。
        roi = (400 <= x) & (x < 1904)
        score = roi & q[y, x]
        big = abs(z[y, x] - zr[y, x]) > 1
        block = components(score & big, y, x)
        np.savez(OUT / (key + '.npz'), y=y.astype('i2'), x=x.astype('i2'),
                 s=a, t=t, p=b, pick=pick, g0=states[0], gt=states[1], gp=states[2],
                 score=score, old=old, photo=photo, saved=z[y, x],
                 zr=zr[y, x], dr=dr[y, x], block=block)
        yield key, dict(n=len(y), roi=int(roi.sum()), q=int(q[cut].sum()), score=int(score.sum()),
                        big=int((score & big).sum()), components=np.bincount(block)[1:].tolist(),
                        q_left=int(np.isfinite(zr[cut, 400:1904]).sum()))


def read(key):
    with np.load(OUT / (key + '.npz')) as f:
        return dict(f)


if __name__ == '__main__':
    locked = gate()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {k: v for pair in PAIRS for k, v in generate(pair, locked)}
    save(TMP / 'coverage.json', rows)
    for pair in PAIRS:
        t = [r for k, r in rows.items() if k.startswith(pair+'_')]
        print(pair, {k: sum(r[k] for r in t) for k in t[0] if k != 'components'},
              [r['components'] for r in t if r['components']])
