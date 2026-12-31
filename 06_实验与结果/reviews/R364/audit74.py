"""E074 封存后预测端抽检。只读指定照片与输出，不导入匹配器，不用参考或评分。

python audit74.py A30_NPZ RUN
全图独立判定可用性、回退链和竞争。样本直接复算四次光度及绝对峰。
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SHAPE = 385, 1281
ARMS = ('photo_zero', 'photo_simple', 'zero', 'photo', 'depth', 'field', 'ablation')
ATOL = dict(mid=1e-10, score=1e-10, estimate=1e-9, d=1e-9, xr=1e-9, right=2e-9)
I = np.tile(np.arange(-3, 4), 7)
J = np.repeat(np.arange(-3, 4), 7)


class Mismatch(Exception):
    """只报告核验位置，不打印文件路径或原始数据。"""


def require(condition, msg):
    if not np.all(condition):
        raise Mismatch(msg)


def same(a, b, msg):
    require(np.array_equal(a, b, equal_nan=True), msg)


def near(a, b, key, maxima):
    require(a.shape == b.shape, key + ' shape')
    same(np.isnan(a), np.isnan(b), key + ' missing')
    ok = ~np.isnan(a)
    err = float(np.abs(a[ok] - b[ok]).max(initial=0.))
    require(err <= ATOL[key], key + ' tolerance')
    maxima[key] = max(maxima.get(key, 0.), err)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fingerprints(photo, root):
    doc = json.loads((root/'predictions.json').read_text(encoding='utf8'))
    expected = json.loads((ROOT/'06_实验与结果/records/E073/starts.json').read_text(encoding='utf8'))
    require(expected['source'] == doc['config']['photo'] == sha(photo), 'photo hash')
    files = ['original', 'zer', 'photo_bank', 'common_bank']
    files.extend(a+suffix for a in ARMS for suffix in ('', '_trace', '_samples'))
    for key in files:
        name = key+'.npz'
        require(doc['files'][name] == sha(root/name), key+' hash')
    code = doc['config']['code']
    require(bool(code), 'empty code')
    for rel, expected in code.items():
        p = Path(rel)
        require(not p.anchor and '..' not in p.parts and
                p.parts[0] in ('05_算法代码', '06_实验与结果') and
                p.suffix in ('.py', '.md', '.json') and
                'local' not in {s.lower() for s in p.parts}, 'nonpublic code path')
        path = (ROOT/p).resolve()
        require(path.is_relative_to(ROOT) and sha(path) == expected, 'source hash')
    return dict(predictions_sha256=sha(root/'predictions.json'), input_files=len(files),
                sources=len(code), audit_sha256=sha(Path(__file__)))


def read(root, tag, keys):
    with np.load(root/(tag+'.npz'), allow_pickle=False) as f:
        return tuple(f[name] for name in keys.split())


def images(photo):
    crop = np.s_[408:793, 326:1607]
    with np.load(photo, allow_pickle=False) as f:
        a, b = [np.sqrt(f[key][crop].astype('f4') / 4095.).astype('f8')
                for key in ('left', 'right')]
        l, r = [f[key][crop] for key in ('valid_left', 'valid_right')]
    for v, m in ((a, l), (b, r)):
        require(v.shape == m.shape == SHAPE and m.dtype == bool, 'crop')
        require((v[m] >= 0) & (v[m] <= 1), 'brightness')
        v[~m] = 0.
    return a, b, l, r


def support(l, r, bank):
    """用二维缺测积分像复核七行矩形，闭端点计入。"""
    h, w = l.shape
    y, x = np.ogrid[:h, :w]

    def clear(mask):
        s = np.pad(~mask, ((1, 0), (1, 0))).cumsum(0, dtype='i4').cumsum(1, dtype='i4')
        vertical = s[(y.ravel()+4).clip(0, h)] - s[(y.ravel()-3).clip(0, h)]
        return lambda lo, hi: vertical[y, lo] == vertical[y, hi+1]

    left = ((x >= 3) & (x < w-3) & (y >= 3) & (y < h-3) &
            clear(l)((x-3).clip(0), (x+3).clip(max=w-1)))
    right = clear(r)
    good = np.empty(bank.shape, bool)
    for k in range(bank.shape[2]):
        c = x-bank[..., k]
        inside = left & (c >= 6.25) & (c <= w-1-6.25)
        u = np.where(inside, c, 6.25)
        good[..., k] = inside & right(np.floor(u-6.25).astype(int),
                                      np.ceil(u+6.25).astype(int))
    return good


def validate_bank(data, l, r, raw, z=None):
    bank, usable, backup = data
    h, w = l.shape
    require(bank.shape == (h, w, 4+int(z is not None)) and usable.shape == bank.shape and
            usable.dtype == bool and backup.shape == (h, w), 'bank shape')
    require((np.isfinite(bank) & (bank > 0)) | np.isnan(bank), 'bank value')
    same(bank[..., 0], raw, 'raw slot')
    yp, xp = np.nonzero(np.isfinite(raw))
    v = raw[yp, xp]
    require((v >= 64) & (v < 368) & (16*v == np.rint(16*v)), 'raw range')
    rp = np.floor(xp-v+.5).astype(int)
    require((rp >= 0) & (rp < w), 'raw projection')
    require(l[yp, xp] & r[yp, rp], 'raw validity')
    peaks = bank[..., 1:4]
    require(np.isnan(peaks) | ((peaks >= 64) & (peaks <= 367) &
                              (np.rint(peaks) == peaks)), 'absolute range')
    for j in (1, 2):
        require(np.isnan(peaks[..., j]) |
                (np.abs(peaks[..., j, None]-peaks[..., :j]) >= 3).all(-1), 'peak spacing')
    same(usable, support(l, r, bank), 'sampling support')
    src = np.full((h, w), -1, np.int8)
    if z is not None:
        same(bank[..., 4], z, 'frozen slot')
        c = np.arange(w)-z
        y, x = np.nonzero(l & (c >= 0) & (c <= w-1))
        f = c[y, x]
        can = r[y, np.floor(f).astype(int)] & r[y, np.ceil(f).astype(int)]
        src[y[can], x[can]] = 4
    src[np.isfinite(peaks[..., 0])] = 1
    src[np.isfinite(raw)] = 0
    fallback = np.take_along_axis(bank, src.clip(0)[..., None], 2)[..., 0]
    same(backup, np.where(src < 0, np.nan, fallback), 'backup')
    return src


def choose(bank, usable, backup, src, trace):
    """全址从逐槽轨迹重新决定。保留首槽光度基准，竞争按槽顺序递推。"""
    mid, peak, est, score = trace
    for val in (mid, peak, est, score):
        require(val.shape == bank.shape, 'trace dimensions')
    require(peak.dtype == bool and not np.any(peak & ~usable), 'trace peak mask')
    for val in (mid, est, score):
        require(val.dtype == np.float64, 'trace decimal type')
        same(np.isnan(val), ~usable, 'trace occupancy')
    for corr in (mid, score):
        require(~usable | (corr == -2.) | (np.abs(corr) <= 1.), 'correlation')
    require(~peak | (mid > 0), 'nonpositive peak')
    require(~usable | ((est > 0) & (np.abs(est-bank) <= .5) & (score >= mid)),
            'refinement range')
    advanced = peak & (score > mid)
    kept = usable & ~advanced
    same(est[kept], bank[kept], 'unearned refinement')
    same(score[~peak], mid[~peak], 'unqualified score')
    orig = bank[..., 0]
    has = np.isfinite(orig)
    blocked = has & ~usable[..., 0]
    flat = has & (mid[..., 0] == -2.)
    best = np.where(has, mid[..., 0], -np.inf)
    winner = np.full(backup.shape, -1, np.int8)
    for k in range(bank.shape[-1]):
        gain = score[..., k] - np.where(np.abs(est[..., k]-orig) > 1, 2/49, 0.)
        upgrade = peak[..., k] & ~blocked & ~flat & (gain > best+1.e-9)
        winner[upgrade] = k
        best[upgrade] = gain[upgrade]
    accepted = winner >= 0
    fallback = np.where(accepted, -1, src)
    y, x = np.where(accepted)
    answer = backup.copy()
    answer[y, x] = est[y, x, winner[y, x]]
    why = np.full(backup.shape, 6, np.int8)
    why[~peak.any(-1)] = 5
    why[~(mid >= -1).any(-1)] = 4
    why[~usable.any(-1)] = 1
    why[flat] = 3
    why[blocked] = 2
    why[accepted] = 0
    return answer, winner, why, fallback

def locations(root):
    """随机地址与每臂、每种实有原因和胜槽的行主序首址合并。"""
    n = int(np.prod(SHAPE))
    def pick(seed, count):
        return np.random.Generator(np.random.PCG64(seed)).choice(n, count, replace=False)
    taps = pick(364, 256)
    extra = pick(740364, 512)
    first = []
    for arm in ARMS:
        for values in read(root, arm, 'reason winner'):
            for k in np.unique(values):
                first.append(int(np.argmax(values == k)))
    flat = np.unique(np.concatenate((taps, extra, np.array(first, dtype=int))))
    return (*np.unravel_index(flat, SHAPE), np.isin(flat, taps))


def integer_peaks(pair, ys, xs):
    """直接取各窗 49 点去均值，按 float32 排序规则选择绝对正峰。"""
    a, b, l, r = pair
    h, w = a.shape
    result = np.full((len(ys), 3), np.nan)
    for n, (y, x) in enumerate(zip(ys, xs)):
        if not (3 <= y < h-3 and 3 <= x < w-3 and l[y+J, x+I].all()):
            continue
        left = a[y+J, x+I]
        left -= left.mean()
        energy = left @ left
        if energy <= 49.e-8:
            continue
        ds = np.arange(64, min(368, x-2))
        if not ds.size:
            continue
        col = x-ds[:, None]+I
        rr = b[y+J, col]
        rr -= rr.mean(1, keepdims=True)
        power = np.sum(rr*rr, axis=1)
        valid = r[y+J, col].all(1) & (power > 49.e-8)
        corr = (rr @ left)/np.sqrt(energy*np.maximum(power, 1.e-30))
        z = np.where(valid & (corr > 0.), corr.clip(max=1.), -np.inf).astype('f4')
        keep = ((z > np.r_[-np.inf, z[:-1]]) & (z >= np.r_[z[1:], -np.inf]))
        candidates = np.flatnonzero(keep)
        picked = []
        for i in sorted(candidates, key=lambda j: (-z[j], j)):
            if all(abs(ds[i]-d) >= 3 for d in picked):
                picked.append(ds[i])
                if len(picked) == 3:
                    break
        result[n, :len(picked)] = picked
    return result


def slope_pair(d, y, x):
    h, w = d.shape
    bad = (np.nan, np.nan)
    if not np.isfinite(d[y, x]):
        return bad
    result = []
    for axis in range(2):
        slopes = []
        for step in (2, 4, 6):
            for j in (-2, 0, 2):
                dy, dx = ((0, step), (step, 0))[axis]
                yy, xx = ((y+j, x), (y, x+j))[axis]
                if yy-dy >= 0 and yy+dy < h and xx-dx >= 0 and xx+dx < w:
                    u, v = d[yy-dy, xx-dx], d[yy+dy, xx+dx]
                    if abs((u+v)/2-d[y, x]) <= 1:
                        slopes.append((v-u)/(2*step))
        if len(slopes) < 5:
            return bad
        med = np.median(slopes)
        if np.median(np.abs(np.asarray(slopes)-med)) > .08:
            return bad
        result.append(med)
    return result if abs(result[0])+abs(result[1]) <= .75 else bad


def direct(pair, y, x, center, slopes):
    """从原图单独取出所有样本的 7×7 小窗。二次项在视差坐标中拟合。"""
    a, b, l, r = pair
    row = y[:, None]+J
    col = x[:, None]+I
    require(l[row, col], 'left taps')
    left = a[row, col]
    left -= left.mean(1, keepdims=True)
    left_sq = (left**2).sum(1)
    sx, sy = slopes.T
    c = (x-center)[:, None] + I*(1-sx[:, None])-J*sy[:, None]
    coords, bright = [], []

    def at(offset):
        u = c - offset
        require((u >= 0) & (u <= b.shape[1]-1), 'right taps range')
        lo = np.floor(u).astype(int)
        hi = np.ceil(u).astype(int)
        require(r[row, lo] & r[row, hi], 'right taps validity')
        fraction = u-lo
        right = (1-fraction)*b[row, lo] + fraction*b[row, hi]
        right -= right.mean(1, keepdims=True)
        coords.append(u)
        bright.append(right)
        right_sq = (right**2).sum(1)
        valid = (right_sq > 49.e-8) & (left_sq > 49.e-8)
        answer = np.full(len(x), -2.)
        answer[valid] = ((left*right).sum(1)[valid] /
                         np.sqrt(left_sq[valid]*right_sq[valid])).clip(-1, 1)
        return answer

    mid, low, high = [at(t) for t in (0., -1., 1.)]
    bend = 2*mid-low-high
    peak = ((np.minimum(low, high) >= -1.) & (mid > np.maximum(low, high)) &
            (mid > 0.) & (bend > 1.e-6))
    delta = np.zeros(len(y))
    delta[peak] = ((high[peak]-low[peak])/(2*bend[peak])).clip(-.5, .5)
    fourth = at(delta[:, None])
    use = (fourth > mid) & (center+delta > 0.)
    estimates = np.where(use, center+delta, center)
    scores = np.where(use, fourth, mid)
    trials = (mid, peak, estimates, scores)
    return trials, np.stack(coords, 1), np.stack(bright, 1)


def verify_sample(pair, points, data, src, trace, slope, output, taps, maxima):
    bank, usable, backup = data
    ys, xs, recorded = points
    # 按槽、行、列排序。先验证样本坐标，再核对四次独立光度。
    k, p = np.where(usable[ys, xs].T)
    y, x = ys[p], xs[p]
    trial, u, brightness = direct(pair, y, x, bank[y, x, k], slope[y, x])
    for key, value, saved in zip(('mid', 'peak', 'estimate', 'score'), trial, trace):
        if key == 'peak':
            same(value, saved[y, x, k], 'strict peak')
        else:
            near(value, saved[y, x, k], key, maxima)
    at = recorded[p]
    for a, b in zip((y, x, k), taps[:3]):
        require(b.dtype.kind in 'iu', 'tap index dtype')
        same(a[at], b, 'tap ordering')
    for a, b, key in zip((u, brightness), taps[3:], ('xr', 'right')):
        require(b.dtype == np.float64, 'tap dtype')
        near(a[at], b, key, maxima)
    # 另一个逐点裁决器，仅使用重算的光度，不把 trace 的选择带回样本。
    rows = [[] for _ in ys]
    for i, slot in enumerate(k):
        rows[p[i]].append((slot, *(v[i] for v in trial)))
    d, winner, reason, fallback = output
    fresh = backup[ys, xs].copy()
    for j, options in enumerate(rows):
        q = ys[j], xs[j]
        raw = bank[q][0]
        has = np.isfinite(raw)
        win = -1
        if has and (not options or options[0][0] != 0):
            why = 2
        elif has and options[0][1] < -1:
            why = 3
        elif not options:
            why = 1
        elif all(opt[1] < -1 for opt in options):
            why = 4
        elif not any(opt[2] for opt in options):
            why = 5
        else:
            best = options[0][1] if has else -np.inf
            for slot, _, peak, estimate, score in options:
                if not peak:
                    continue
                adjusted = score - (2/49 if has and abs(raw-estimate) > 1 else 0.)
                if adjusted > best+1.e-9:
                    best, win, fresh[j] = adjusted, slot, estimate
            why = 0 if win >= 0 else 6
        require(win == winner[q] and why == reason[q] and
                (-1 if win >= 0 else src[q]) == fallback[q], 'sample decision')
    near(fresh, d[ys, xs], 'd', maxima)
    return dict(sample_slots=len(p), tap_slots=int(at.sum()))

def verify_arm(root, arm, pair, points, data, src, gradients, maxima):
    d, winner, reason, zeroed, slopes, fallback = read(
        root, arm, 'd winner reason zeroed slopes fallback')
    require(slopes.shape == (*SHAPE, 2) and slopes.dtype == np.float64 and
            d.shape == SHAPE and d.dtype == np.float64, 'arm data type')
    require(all(v.shape == SHAPE and v.dtype.kind in 'iu' for v in (winner, reason, fallback))
            and zeroed.shape == SHAPE and zeroed.dtype == bool, 'arm flag type')
    if arm in ('zero', 'photo_zero'):
        require(slopes == 0., 'zero arm')
    if arm in gradients:
        same(slopes[points[0], points[1]], gradients[arm], 'sample slope')
    if arm == 'photo':
        same(slopes, read(root, 'photo_simple', 'slopes')[0], 'shared photo slope')
    with np.errstate(over='ignore', invalid='ignore'):
        bad = ~np.isfinite(slopes).all(-1) | (np.abs(slopes).sum(-1) > .75)
    same(bad, zeroed, 'slope reset')
    slopes[bad] = 0.
    trace = read(root, arm+'_trace', 'mid peak estimate score')
    output = d, winner, reason, fallback
    for key, value, observed in zip(('d', 'winner', 'reason', 'fallback'),
                                    choose(*data, src, trace), output):
        same(value, observed, 'full '+key)
    taps = read(root, arm+'_samples', 'y x slot xr right')
    summary = verify_sample(pair, points, data, src, trace, slopes, output, taps, maxima)
    summary['answer'] = int(np.isfinite(d).sum())
    summary['zeroed'] = int(bad.sum())
    summary['reason'] = np.bincount(reason.ravel().astype(int), minlength=7).tolist()
    summary['fallback_0_1_4'] = [int((fallback == k).sum()) for k in (0, 1, 4)]
    return summary


def audit(photo, root):
    result = fingerprints(photo, root)
    pair = images(photo)
    raw, = read(root, 'original', 'd')
    z, = read(root, 'zer', 'd')
    banks = [read(root, s+'_bank', 'bank usable backup') for s in ('photo', 'common')]
    for a, b in zip(banks[0][:2], banks[1][:2]):
        same(a, b[..., :4], 'shared photo candidates')
    sources = [validate_bank(data, *pair[2:], raw, extra) for data, extra in zip(banks, (None, z))]
    points = locations(root)
    y, x, recorded = points
    same(integer_peaks(pair, y, x), banks[0][0][y, x, 1:4], 'integer labels')
    simple, depth = [np.array([slope_pair(d, yy, xx) for yy, xx in zip(y, x)]) for d in (raw, z)]
    gradients = dict(photo_simple=simple, photo=simple, depth=depth)
    result.update(addresses=len(y), tap_addresses=int(recorded.sum()), max_abs={}, arms={},
                  usable_slots=banks[1][1].sum((0, 1)).tolist())
    for arm in ARMS:
        j = 0 if arm in ARMS[:2] else 1
        try:
            result['arms'][arm] = verify_arm(root, arm, pair, points, banks[j], sources[j],
                                              gradients, result['max_abs'])
        except Mismatch as exc:
            raise Mismatch(arm+' '+str(exc)) from exc
    result['ok'] = True
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('photo', type=Path)
    ap.add_argument('run', type=Path)
    args = ap.parse_args()
    try:
        result = audit(args.photo, args.run)
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=str(exc) if isinstance(exc, Mismatch)
                              else type(exc).__name__)))
        return 1
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
