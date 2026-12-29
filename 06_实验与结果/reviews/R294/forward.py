"""纯影像投送。O 的像素面参数 -> S 的射影包围盒 -> 逐格解二阶方程组。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from collections import Counter
from tempfile import TemporaryFile
import numpy as np
from inputs import (RAW, TMP, PAIRS, W, H, ROWS, INDEX, SIZE, other, gate42, project_from,
                    view, stereo, need, save)

EVENT = np.dtype([('at', '<i4'), ('src', '<i4'), ('d', '<f8'), ('rr', '<f8')])


def stable(d):
    m = d[1:-1, 1:-1]
    top, low = m.copy(), m.copy()
    for dv in range(3):
        for du in range(3):
            z = d[dv:H-2+dv, du:W-2+du]
            np.minimum(low, z, out=low)
            np.maximum(top, z, out=top)
    v, u = np.nonzero((top-low) <= 2.)
    return (u+1).astype('i4'), (v+1).astype('i4')


class Front:
    """每个接收格保存最大视差。相等时源图行优先，计数不去重。"""

    def __init__(self, n):
        self.count = np.zeros(n, 'i4')
        self.best = np.zeros(n)
        self.win = np.full(n, -1, 'i4')

    def push(self, at, src, d):
        if len(at) == 0:
            return
        prior = self.best[at]
        np.add.at(self.count, at, 1)
        np.maximum.at(self.best, at, d)
        hits = d == self.best[at]
        self.win[at[hits & (d > prior)]] = np.iinfo('i4').max
        np.minimum.at(self.win, at[hits], src[hits])

    def extract(self, tag):
        need(np.array_equal(self.count > 0, self.win >= 0), 'winner '+tag)
        return {tag: np.where(self.count > 0, self.best, np.nan),
                'count'+tag: self.count, 'winner'+tag: self.win}


def point(center, good, d, src, ctr):
    front = center[2] > 0
    mask = good & front & (d >= 64*center[2]) & (d <= 367*center[2])
    j = np.flatnonzero(mask)
    x, y = center[:2, j]/center[2, j]
    col, row = np.floor(np.array([x, y])+.5).astype(int)
    inview = (0 <= col) & (col < W) & (0 <= row) & (row < H)
    keep = inview & (INDEX[row.clip(0, H-1)] >= 0)
    ctr['P_in_range'] += int(mask.sum())
    ctr['P_in_view'] += int(inview.sum())
    ctr['P_edge'] += int((keep & ((x < 0) | (x > W-1))).sum())
    at = INDEX[row[keep]]*W+col[keep]
    rr = (x-col)**2+(y-row)**2
    return at, src[j[keep]], d[j[keep]]/center[2, j[keep]], rr[keep]


def raster(center, ax, ay, d, a, b, src, ctr, cap=12., *, rowmap=INDEX):
    # 角点同号，射影分式在方框上的极值可在角点取得。
    corners = np.array([center+i*ax+j*ay for i in (-1, 1) for j in (-1, 1)])
    valid = (corners[:, 2] > 0).all(axis=0)
    ctr['behind'] += int((~valid).sum())
    with np.errstate(divide='ignore', invalid='ignore'):
        pts = corners[:, :2]/corners[:, 2:3]
        xl, yl = pts.min(axis=0)
        xh, yh = pts.max(axis=0)
        wide = ((xh-xl) > cap) | ((yh-yl) > cap)
    ctr['wide'] += int((valid & wide).sum())
    valid &= ~wide
    ctr['box_ok'] += int(valid.sum())
    j = np.flatnonzero(valid & (xl <= W-1) & (xh >= 0) & (yl <= H-1) & (yh >= 0))
    if not len(j):
        return None
    left, up = [np.maximum(0, np.ceil(val[j])).astype(int) for val in (xl, yl)]
    right = np.minimum(W-1, np.floor(xh[j])).astype(int)
    down = np.minimum(H-1, np.floor(yh[j])).astype(int)
    nx = right-left+1
    totals = nx*(down-up+1)
    k = np.repeat(np.arange(len(j)), totals)
    order = np.arange(len(k))-(totals.cumsum()-totals)[k]
    x, y = left[k]+order%nx[k], up[k]+order//nx[k]
    keep = rowmap[y] >= 0
    n, x, y = j[k[keep]], x[keep], y[keep]
    if not len(n):
        return None
    # 消去目标齐次尺度后，解 O 面片内的 dx、dy。
    m, p, h = [v[:2, n]-np.array([x, y])*v[2, n] for v in (ax, ay, center)]
    det = m[0]*p[1]-m[1]*p[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        dx = (h[1]*p[0]-h[0]*p[1])/det
        dy = (m[1]*h[0]-m[0]*h[1])/det
        rr = dx*dx+dy*dy
        div = center[2, n]+ax[2, n]*dx+ay[2, n]*dy
        source = d[n]+a[n]*dx+b[n]*dy
        target = source/div
    ctr['box_cells'] += len(n)
    ctr['singular'] += int((det == 0).sum())
    ctr['disk_edge'] += int((abs(rr-1) < 1e-10).sum())
    inside = (rr <= 1) & (div > 0) & (source > 0)
    ctr['disk_hits'] += int(inside.sum())
    ok = inside & (target >= 64.) & (target <= 367.)
    return n[ok], (rowmap[y[ok]]*W+x[ok]).astype('i4'), src[n[ok]], target[ok], rr[ok]


def store(file, at, src, d, rr):
    e = np.empty(len(at), dtype=EVENT)
    for k, val in zip(EVENT.names, (at, src, d, rr)):
        e[k] = val
    e.tofile(file)


def layers(file, track, point_mode=False, size=SIZE):
    """在全局最前层确定之后才归入层内，避免按输入顺序截留旧层。"""
    count, exact, tied = (np.zeros(size, 'i4') for _ in range(3))
    total, wt, blend = (np.zeros(size) for _ in range(3))
    closest, nearest_d = np.full(size, np.inf), np.full(size, np.nan)
    file.seek(0)
    while len(e := np.fromfile(file, dtype=EVENT, count=32768)):
        at, rr, d = e['at'], e['rr'], e['d']
        gap = track.best[at]-d
        need(np.all(gap >= 0), 'front')
        np.add.at(exact, at[gap == 0], 1)
        np.add.at(tied, at[gap <= 1.e-10], 1)
        prev = closest[at]
        np.minimum.at(closest, at, rr)
        # 仅作最近半径对照。源行优先处理相等半径。
        ids = np.flatnonzero((rr == closest[at]) & (rr < prev))
        _, first = np.unique(at[ids], return_index=True)
        idx = ids[first]
        nearest_d[at[idx]] = d[idx]
        take = gap <= 1.
        j = at[take]
        np.add.at(count, j, 1)
        if not point_mode:
            weights = np.exp(-2*rr[take])
            np.add.at(total, j, d[take])
            np.add.at(wt, j, weights)
            np.add.at(blend, j, d[take]*weights)
    need(np.array_equal(count > 0, track.count > 0), 'layer support')
    result = dict(near=count, exact=exact, tied=tied, closest=nearest_d)
    if not point_mode:
        result.update(G=np.divide(blend, wt, out=np.full(size, np.nan), where=wt > 0),
                      U=np.divide(total, count, out=np.full(size, np.nan), where=count > 0))
    return result


def forward(pair, part=6144):
    source = other(pair)
    left, right, disp = view(source)
    mat = project_from(source)
    cols, rows = stable(disp)
    boxes = {tag: Front(SIZE) for tag in 'NWPZ'}
    tallies = {m: Counter() for m in ('W', 'N', 'Z')}
    tallies['W'].update(source=int(np.isfinite(disp).sum()), stable=len(rows))
    with TemporaryFile(dir=RAW) as nlog, TemporaryFile(dir=RAW) as plog:
        for lo in range(0, len(rows), part):
            u, v = cols[lo:lo+part], rows[lo:lo+part]
            oid = v*W + u
            d = disp[v, u].astype(float)
            a, b = [sum((disp[v+dy+i*dx, u+dx+i*dy]-disp[v-dy+i*dx, u-dx+i*dy])
                        for i in (-1, 0, 1)).astype(float)/12 for dx, dy in [(1, 0), (0, 1)]]
            corr = stereo(left, right, u, v, d)
            good = corr >= .8
            tallies['N'].update(readable=int(np.isfinite(corr).sum()), accepted=int(good.sum()))
            h = mat @ np.array([u, v, np.ones(len(d)), d])
            event = point(h, good, d, oid, tallies['N'])
            boxes['P'].push(*event[:3])
            store(plog, *event)
            for name in ('W', 'Z'):
                if name == 'W':
                    z, slope, shear, c, origin = d, a, b, h, oid
                else:
                    z, c, origin = d[good], h[:, good], oid[good]
                    slope = shear = np.zeros(len(z))
                ax = mat[:, 0:1]+mat[:, 3:4]*slope
                ay = mat[:, 1:2]+mat[:, 3:4]*shear
                event = raster(c, ax, ay, z, slope, shear, origin, tallies[name])
                if event is None:
                    continue
                pos, dest, src, depth, rad = event
                boxes[name].push(dest, src, depth)
                if name == 'W':
                    ok = good[pos]
                    event = dest[ok], src[ok], depth[ok], rad[ok]
                    boxes['N'].push(*event[:3])
                    store(nlog, *event)
        del left, right, cols, rows, disp
        out = {}
        for m, box in boxes.items():
            out.update(box.extract(m))
        for tag, stream in (('N', nlog), ('P', plog)):
            more = layers(stream, boxes[tag], tag == 'P')
            for col, val in more.items():
                out[col if col in ('G', 'U') else col+tag] = val
    need(np.all(out['countN'] <= out['countW']), 'N subset W')
    for m in ('N', 'P', 'W', 'Z'):
        n = out['count'+m]
        tallies.setdefault(m, Counter()).update(contributions=int(n.sum()), cells=int((n > 0).sum()),
                                                multiple=int((n > 1).sum()), max=int(n.max()))
    return out, tallies


def artificial():
    f = Front(3)
    with TemporaryFile(dir=RAW) as t:
        for row in (((0, 1, 0), (5, 7, 1), (72., 70., 72.), (.4, .5, .3)),
                    ((1, 0, 0), (9, 2, 10), (71., 70., 71.), (.8, .01, .2))):
            item = [np.array(x) for x in row]
            f.push(*item[:3])
            store(t, *item)
        q = layers(t, f, size=3)
    need(f.win.tolist() == [1, 9, -1] and f.count.tolist() == [4, 2, 0], 'tie/front')
    need(q['near'].tolist() == [3, 2, 0] and q['closest'][0] == 70 and
         abs(q['U'][0]-(72+72+71)/3) < 1e-12 and np.isnan(q['G'][2]), 'layer')
    need(q['exact'].tolist() == [2, 1, 0], 'exact tie')
    # 恒等投影，圆边四点恰好进，四角排除。
    h = np.array([[600.], [120.], [1.]])
    axes = np.eye(3)
    e = raster(h, axes[:, :1], axes[:, 1:2], np.array([64.]), np.zeros(1),
               np.zeros(1), np.array([1]), Counter())
    need(len(e[0]) == 5 and np.all(e[3] == 64), 'closed circle')
    r = raster(h, 7*axes[:, :1], axes[:, 1:2], np.array([64.]), np.zeros(1),
               np.zeros(1), np.array([1]), Counter())
    need(r is None, 'oversized')
    print('artificial OK')


if __name__ == '__main__':
    RAW.mkdir(exist_ok=True, parents=True)
    artificial()
    if '--selftest' not in sys.argv:
        gate42()
        records = {}
        for key in PAIRS:
            out, counter = forward(key)
            np.savez(RAW/f'{key}.npz', **out)
            records[key] = counter
            del out
            print(key, {m: counter[m]['cells'] for m in 'NWPZ'}, flush=True)
        save(TMP/'sources.json', records)
