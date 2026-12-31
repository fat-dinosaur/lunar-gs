"""E076 预测封存后的独立 CPU 一致性检查。仅读清单内指定训练输出，stdout 为汇总。

运行 audit.py RUN [--sha256 已在别处固定的预测清单摘要] 或 audit.py --selftest。
无外部摘要时只验清单自洽。不读照片，不评分，不复算投票、可见性或 CUDA 渲染。
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


ARMS = ('keep', 'volume', 'window', 'plane', 'thin', 'sheet', 'image')
META = ('id', 'parent', 'born')
GEOM = ('xyz', 'scale', 'quat')
KEYS = GEOM + ('alpha', 'gray') + META
PARAM = ('p', 'q', 's', 'a', 'c')
DECISION = ('delta', 'proposed', 'reason', 'fit', 'held')
GRID = np.arange(-4., 4.25, .5)
# 已公开的 starts.py 局部双目内参。只核数值，不读取任何起点或图像。
CAM = dict(width=1281, height=385, fx=2073.606492738691, fy=2073.606492738691,
           cx=640.2096481323242, cy=192.082389831543, base=.30156027102057065)


class Mismatch(ValueError):
    pass


def require(ok, what):
    if not ok:
        raise Mismatch(what)


def maxabs(a):
    return float(np.max(np.abs(a), initial=0.))


def same(a, b, keys, mask=slice(None)):
    return all(np.array_equal(a[k][mask], b[k][mask]) for k in keys)


def check_shape(a, shape, label, kind='f'):
    require(a.shape == shape and a.dtype.kind in kind and np.isfinite(a).all(), label)


def inspect_field(state, n, ref=None):
    """核身份可稀疏，parent 允许已退出场的核。逐行比，不把 id 当下标。"""
    for key, tail in zip(KEYS, [(3,), (3,), (4,)] + [()] * 5, strict=True):
        check_shape(state[key], (n,) + tail, key, 'i' if key in META else 'f')
    require(len(np.unique(state['id'])) == n and (state['id'] >= 0).all()
            and (state['parent'] >= -1).all() and (state['parent'] < state['id']).all()
            and (state['born'] >= 0).all(), 'lineage')
    if ref is not None:
        require(same(state, ref, META), 'lineage or row order changed')
    require((state['xyz'][:, 2] > 0).all() and (state['scale'] > 0).all(), 'nonpositive z or scale')
    for k in ('alpha', 'gray'):
        require(state[k].min() >= 0 and state[k].max() <= 1, k + ' range')
    require(maxabs(np.linalg.norm(state['quat'].astype(float), axis=1) - 1) <= 2e-6, 'nonunit q')


def covariance(state):
    """wxyz 主动旋转，叉乘矩阵独立构造。比较协方差，允许 SVD 翻号和轴重排。"""
    q = state['quat'].astype(float)
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    k = np.zeros((len(q), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -z, y, -x
    k = k - k.transpose(0, 2, 1)
    r = np.eye(3) + 2 * (w[:, None, None] * k + k @ k)
    a = r * state['scale'][:, None, :]
    s = a @ a.transpose(0, 2, 1)
    require(np.isfinite(s).all() and np.linalg.eigvalsh(s).min() > 0, 'not SPD')
    return s


def projection(cam, state):
    x, y, z = state['xyz'].astype(float).T
    u = cam['cx'] + cam['fx'] * x / z
    v = cam['cy'] + cam['fy'] * y / z
    ur = cam['cx'] + cam['fx'] * (x - cam['base']) / z
    return np.column_stack([u, v, ur])


def screen(cam, state, cov):
    """先求 (左 u, v, 右 u) 的联合矩，再变到 (u,v,d)，不从左眼单独推算。"""
    x, y, z = state['xyz'].astype(float).T
    j = np.zeros_like(cov)
    j[:, 0, 0] = j[:, 2, 0] = cam['fx'] / z
    j[:, 1, 1] = cam['fy'] / z
    j[:, 0, 2] = -j[:, 0, 0] * x / z
    j[:, 1, 2] = -j[:, 1, 1] * y / z
    j[:, 2, 2] = -j[:, 2, 0] * (x - cam['base']) / z
    joint = j @ cov @ j.transpose(0, 2, 1)
    d = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., -1.]])
    return {'left': joint[:, :2, :2], 'right': joint[:, 2:0:-1, 2:0:-1],
            'uvd': d @ joint @ d.T}


def relmax(a, b):
    norms = lambda x: np.linalg.norm(x, axis=(1, 2))
    return float(np.max(norms(a - b) / norms(b), initial=0.))


def motion(cam, src, dst, step):
    """局部推前 F(x)=x/(1+δZ/fB)。整核拒动逐值核验。不假定混合后深度不变。"""
    n = len(src['id'])
    inspect_field(dst, n, src)
    moving = step != 0
    require(same(src, dst, GEOM, ~moving), 'partial change of a stationary kernel')
    require(same(src, dst, ('alpha', 'gray')), 'appearance changed before training')
    xyz = src['xyz'].astype(float)
    z = xyz[:, 2]
    r = 1 / (1 + step * z / (cam['fx'] * cam['base']))
    require((r > 0).all(), 'invalid target')
    h = r[:, None, None] * np.broadcast_to(np.eye(3), (n, 3, 3))
    h[:, :, 2] += (r * (r - 1) / z)[:, None] * xyz
    a, b = covariance(src), covariance(dst)
    left = screen(cam, src, a)
    right = screen(cam, dst, b)
    du = projection(cam, dst) - projection(cam, src)
    expected = h @ a @ h.transpose(0, 2, 1)
    errors = dict(center_m=maxabs(dst['xyz'] - xyz * r[:, None]),
                  left_px=maxabs(du[:, :2]), right_px=maxabs(du[:, 2] + step),
                  world_rel=relmax(b, expected))
    errors.update({k + '_rel': relmax(right[k], left[k]) for k in left})
    # sqrt(det Σ) 为三轴尺度积，推前乘 r^4。薄轴单独错缩时 Frobenius 范数可能迟钝。
    errors['logdet'] = 2 * maxabs(np.log(dst['scale'].astype(float) /
                                          src['scale'].astype(float)).sum(1) - 4 * np.log(r))
    require(max(errors.values()) <= 1.e-8, 'stereo centre, covariance or determinant mismatch')
    require((np.abs(du[moving, 2]) > .49).all() and
            (np.linalg.norm((b - a)[moving], axis=(1, 2)) > 0).all(), 'no physical motion')
    return dict(moved=int(moving.sum()), max_error=errors)


def decisions(d, n, keep, protected=False):
    delta, proposal, reason, fit, held = (d[k] for k in DECISION)
    for key in ('delta', 'proposed'):
        check_shape(d[key], (n,), key, 'fi')
        require(np.isin(d[key], GRID).all(), 'disparity grid')
    require(reason.shape == (n,) and reason.dtype.kind == 'U', 'reason')
    scored = np.isfinite(fit).all(axis=1)
    for arr in (fit, held):
        require(arr.shape == (n, len(GRID)) and arr.dtype.kind == 'f'
                and np.isfinite(arr[scored]).all() and np.isnan(arr[~scored]).all()
                and maxabs(arr[scored]) <= 1.000001, 'photometric decision arrays')
    pre = ('support', 'fold', 'occluded', 'small')
    kinds = pre + ('texture', 'retain', 'endpoint', 'fit_low', 'fit_gain', 'ambiguity',
                   'sectors', 'held_texture', 'held_low', 'held_gain', 'held_rank',
                   'held_sectors', 'move', 'post_occluded', 'cascade')
    if protected:
        kinds += ('bound', 'guard_occluded')
    require(np.isin(reason, ('keep',) if keep else kinds).all(), 'unexpected decision')
    require(np.array_equal(~scored, np.isin(reason, pre + ('keep',)))
            and (proposal[~scored] == 0).all(), 'proposal support')
    best = fit[scored].argmax(1)
    require(np.array_equal(proposal[scored], GRID[best]), 'proposal not fit argmax')
    moved = reason == 'move'
    require(np.array_equal(moved, delta != 0) and (delta[moved] == proposal[moved]).all()
            and (abs(delta[moved]) < 4).all(), 'move mask or endpoint')
    i = np.flatnonzero(moved)
    j = fit[i].argmax(1)
    sep = abs(GRID[None] - delta[i, None]) >= 1.5
    second = np.where(sep, fit[i], -np.inf).max(1)
    margins = (fit[i, j] - .6, fit[i, j] - fit[i, 8] - .01, fit[i, j] - second - .03,
               held[i, j] - .6, held[i, j] - held[i, 8] - .01, held[i, j] - held[i].max(1) + .02)
    require(all((gap >= -1.e-12).all() for gap in margins), 'moved with failed photometric test')
    return scored


def protected_decision(d, g, bad, fringe):
    for k in ('proposed', 'fit', 'held'):
        require(np.array_equal(d[k], g[k], equal_nan=True), 'new evidence used for protection')
    back = np.isin(g['reason'], ['bound', 'guard_occluded'])
    bound = g['reason'] == 'bound'
    require(np.all(d['reason'][back] == 'move') and np.all(g['delta'][back] == 0)
            and same(d, g, ('reason', 'delta'), ~back), 'guard is not rejection only')
    require(np.all(bound[bad]) and not np.any(bound & ~fringe), 'guard range')
    return dict(bound=int(bound.sum()), guard_occluded=int((back & ~bound).sum()))


def bounds(cam, state, keep_p, delta):
    """按原生 p 加法判断 d。CPU double 模拟 log(f32(scale))，CUDA 末位留两 ULP。"""
    d = keep_p[:, 2] + delta.astype(np.float32)
    s = np.log(state['scale'].astype(np.float32).astype(float))
    x = np.minimum(s + 11., -1.5 - s)
    tol = 2 * np.abs(np.spacing(s.astype(np.float32)))
    require(np.isfinite(s).all(), 'scale not representable in float32')
    bad_d = (d < 48.) | (d > 396.)
    moved = delta != 0
    bad = moved & (bad_d | (x < -tol).any(axis=1))
    fringe = moved & (bad_d | (x <= tol).any(axis=1))
    z = state['xyz'].astype(float)[:, 2]
    ld = cam['fx'] * cam['base'] / z
    ls = np.log(state['scale'].astype(float))
    double = (ld < 48.) | (ld > 396.) | ((ls < -11.) | (ls > -1.5)).any(axis=1)
    report = dict(raw_moving_violations64=int((double & moved).sum()),
                  raw_moving_outside32=int(bad.sum()), raw_moving_fringe32=int((fringe & ~bad).sum()))
    return bad, fringe, report


def decoded(cam, state, t):
    """从原生参数独立解码，检查每个物理量，不比较四元数的正负号。"""
    u, v, d = t['p'].astype(float).T
    z = cam['fx'] * cam['base'] / d
    xyz = np.column_stack(((u - cam['cx']) * z / cam['fx'], (v - cam['cy']) * z / cam['fy'], z))
    q = t['q'].astype(float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q *= np.where((q * state['quat']).sum(1, keepdims=True) < 0., -1., 1.)
    require(maxabs(state['xyz'] - xyz) <= 5.e-6, 'xyz export')
    require(maxabs(q - state['quat']) <= 2.e-6, 'quaternion export')
    scales = np.exp(t['s'].astype(float))
    require(maxabs(state['scale'] / scales - 1) <= 1.5e-6, 'axis export')
    for k, channel in [('a', 'alpha'), ('c', 'gray')]:
        target = 1 / (1 + np.exp(-t[k].astype(float).ravel()))
        require(maxabs(target - state[channel]) <= 3.e-7, channel + ' export')
    return maxabs(state['xyz'] - xyz)


def train_segment(cam, ready, trace, init, final, cpu, keep, delta):
    n = len(delta)
    require(same(ready, cpu, META), 'native lineage')
    for k in META:
        check_shape(ready[k], (n,), 'native ' + k, 'i')
    require(np.array_equal(trace['step'], np.arange(31)), 'training steps')
    for k, width in zip(PARAM, (3, 4, 3, 1, 1), strict=True):
        a, b = ready[k], trace[k]
        check_shape(a, (n, width), 'ready ' + k)
        check_shape(b, (31, n, width), 'trace ' + k)
        require(a.dtype == np.float32 and np.array_equal(a, b[0]), 'native initial ' + k)
    require(maxabs(np.linalg.norm(trace['q'].astype(float), axis=2) - 1) <= 2.e-6, 'trace q')
    require(trace['p'][:, :, 2].min() >= 48 and trace['p'][:, :, 2].max() <= 396,
            'trace disparity bounds')
    require(trace['s'].min() >= -11 and trace['s'].max() <= -1.5, 'trace axis bounds')
    require(max(maxabs(trace[k][1:]) for k in ('a', 'c')) <= 9., 'trace logit bounds')
    require(same(ready, keep, ('a', 'c')) and same(ready, keep, ('p', 'q', 's'), delta == 0),
            'unmoved native parameters changed')
    require(np.array_equal(ready['p'][:, :2], keep['p'][:, :2])
            and np.array_equal(ready['p'][:, 2], keep['p'][:, 2] + delta.astype(np.float32)),
            'native p mismatch')
    for state, step in ((init, 0), (final, -1)):
        inspect_field(state, n, cpu)
        covariance(state)
        decoded(cam, state, {k: trace[k][step] for k in PARAM})
    init_error = decoded(cam, cpu, ready)
    # 必须跟踪真正的参数变化，训练效果留给另一个检验。
    changed = {k: maxabs(trace[k][-1] - trace[k][0]) for k in PARAM}
    require(any(changed.values()), 'no training movement')
    actual = projection(cam, init)
    source = projection(cam, cpu)
    actual_drift = maxabs(actual - source)
    require(actual_drift <= .0005, 're-encoded stereo projection drift')
    c = covariance(cpu)
    b = covariance(init)
    return dict(init_max_m=init_error, init_max_px=actual_drift,
                init_cov_rel=relmax(b, c), train_max_change=changed)


def view_ok(view, cam):
    for k in ('alpha', 'z', 'image'):
        check_shape(view[k], (cam['height'], cam['width']), 'view ' + k)
    a = view['alpha']
    z = view['z']
    require(a.min() >= 0. and a.max() <= 1.00001 and view['image'].min() >= 0.
            and view['image'].max() <= 1.00001 and z.min() >= 0.
            and np.array_equal(a > 1.e-6, z > 0), 'view channel or depth mask')
    return (a > 0) & (a <= 1) & (z > 0)


def compare_view(cam, old, new):
    x, y = view_ok(old, cam), view_ok(new, cam)
    both = x & y
    dif = abs(old['z'][both].astype(float) - new['z'][both].astype(float))
    return dict(common=int(both.sum()), lost=int((x & ~y).sum()), gained=int((y & ~x).sum()),
                over_0p1mm=int((1000 * dif > .1).sum()), max_m=maxabs(dif),
                mean_m=float(dif.mean()) if dif.size else None,
                max_image=maxabs(old['image'] - new['image']), max_alpha=maxabs(old['alpha'] - new['alpha']))


def compare_field(a, b):
    return dict(xyz_m=maxabs(a['xyz'].astype(float) - b['xyz']),
                rel_cov=relmax(covariance(a), covariance(b)),
                alpha=maxabs(a['alpha'] - b['alpha']), gray=maxabs(a['gray'] - b['gray']))


def validate_arrays(read, cam, n, variant):
    """白名单式构造文件键。合成测试使用同一入口，read 替换成内存字典。"""
    require(variant in ('raw', 'protected'), 'variant')
    base = read('base.npz', KEYS)
    inspect_field(base, n)
    covariance(base)
    observations = {}
    report = dict(variant=variant, kernels=n, arms={}, views={})
    bounds_count = 0
    volume = {}
    score_domain = None

    def view(name):
        pair = [read(name + suffix + '.npz', ('alpha', 'z', 'image'))
                for suffix in ('_view', '_right')]
        for eye in pair:
            view_ok(eye, cam)
        return pair

    def diff(label, ref, est):
        report['views'][label] = {eye: compare_view(cam, a, b)
                                  for eye, a, b in zip(('left', 'right'), ref, est, strict=True)}

    observations['base'] = view('base')
    for arm in ARMS + ('repeat',):
        ready = read('ready/' + arm + '.npz', PARAM + META)
        if arm == 'keep':
            keep = ready
        summary = {}
        if arm == 'repeat':
            state, dec = volume['cpu'], volume['decision']
            require(same(ready, volume['ready'], PARAM + META), 'repeat restart differs')
        else:
            raw = read('cpu/' + arm + '/state.npz', KEYS)
            d = read('cpu/' + arm + '/decision.npz', DECISION)
            scored = decisions(d, n, arm == 'keep')
            if arm != 'keep':
                if score_domain is None:
                    score_domain = scored
                require(np.array_equal(scored, score_domain), 'candidate support differs')
            summary['raw'] = motion(cam, base, raw, d['delta'])
            bad, fringe, counts = bounds(cam, raw, keep['p'], d['delta'])
            summary.update(counts, tried=int(scored.sum()))
            state, dec = raw, d
            if variant == 'protected':
                state = read('protected/' + arm + '/state.npz', KEYS)
                dec = read('protected/' + arm + '/decision.npz', DECISION)
                decisions(dec, n, arm == 'keep', True)
                guards = protected_decision(d, dec, bad, fringe)
                bounds_count += guards['bound']
                summary.update(guards)
                require(same(raw, state, KEYS, dec['delta'] != 0), 'changed surviving kernels')
                summary['protected'] = motion(cam, base, state, dec['delta'])
            else:
                require(not bad.any(), 'raw native range failure')
            if arm == 'volume':
                volume.update(raw=raw, original=d)
        trace = read(arm + '/trace.npz', PARAM + ('step', 'loss'))
        check_shape(trace['loss'], (30,), 'loss')
        require(trace['loss'].min() >= 0., 'negative photometric loss')
        init = read(arm + '/init.npz', KEYS)
        final = read(arm + '/final.npz', KEYS)
        summary['native'] = train_segment(cam, ready, trace, init, final, state, keep, dec['delta'])
        phases = {stage: view(arm + '/' + stage) for stage in ('init', 'final')}
        if arm == 'keep':
            observations['keep'] = phases
            diff('keep0_vs_base', observations['base'], phases['init'])
            base_init = init
        require(same(init, base_init, KEYS, dec['delta'] == 0), 'stationary export differs')
        if arm == 'volume':
            volume.update(ready=ready, cpu=state, decision=dec, init=init, final=final, trace=trace)
            observations['volume'] = phases
            diff('volume0_vs_base', observations['base'], phases['init'])
            for stage in phases:
                diff('volume_vs_keep_' + stage, observations['keep'][stage], phases[stage])
            count = int((dec['delta'] != 0).sum())
            report['effect'] = dict(moved=count, at_least_one_percent=bool(100 * count >= n),
                                    changed_left=report['views']['volume_vs_keep_init']['left']['over_0p1mm'] > 0)
        if arm in ('image', 'repeat'):
            compare = dict(ready_equal=same(ready, volume['ready'], PARAM + META),
                           init_equal=same(init, volume['init'], KEYS),
                           trace_max={k: maxabs(trace[k].astype(float) - volume['trace'][k])
                                      for k in PARAM + ('loss',)},
                           final=compare_field(volume['final'], final))
            if arm == 'image':
                labels = ('delta', 'proposed', 'reason')
                compare.update(raw_decisions_equal=same(d, volume['original'], labels),
                               raw_state_equal=same(raw, volume['raw'], KEYS),
                               decisions_equal=same(dec, volume['decision'], labels),
                               state_equal=same(state, volume['cpu'], KEYS))
            else:
                require(compare['init_equal'], 'repeat exports differ at step 0')
            report[arm + '_vs_volume'] = compare
            for phase in phases:
                diff(arm + '_vs_volume_' + phase, observations['volume'][phase], phases[phase])
        report['arms'][arm] = summary
    require(variant == 'raw' or bounds_count > 0, 'unnecessary protection')
    return report


def unique_object(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), 'duplicate manifest key')
    return out


def check_stats(stats, arm, trace):
    require(stats['method'] == arm and stats['seed'] == 62 and stats['changes'] == []
            and stats['optimizer'] == 'Adam' and stats['betas'] == [.9, .999]
            and stats['learning_rates'] == [.035, .006, .018, .04, .035]
            and stats['eps'] == 1.e-10, 'optimizer or topology declaration ' + arm)
    values = np.asarray(stats['trace'], float)
    require(values.shape == (30, 2) and np.array_equal(values[:, 0], trace['step'][1:])
            and np.array_equal(values[:, 1], trace['loss']), 'trace log ' + arm)


def check_summary(manifest, result):
    for arm in ARMS + ('repeat',):
        actual = result['arms']['volume' if arm == 'repeat' else arm]
        key = 'protected' if result['variant'] == 'protected' else 'raw'
        require(actual[key]['moved'] == manifest['stats'][arm]['moved'], 'arm count ' + arm)
    action = manifest['action']
    for key, label in [('keep', 'volume_vs_keep_init'), ('original', 'volume0_vs_base')]:
        v = result['views'][label]['left']
        for x, y in [('common', 'both'), ('lost', 'before_only'), ('gained', 'after_only'),
                     ('over_0p1mm', 'above_0_1_mm')]:
            require(v[x] == action[key][y], 'action count ' + key)
    effect = result['effect']
    require(action['n'] == result['kernels'] and action['moved'] == effect['moved']
            and action['effect'] == (effect['at_least_one_percent'] and effect['changed_left']),
            'action threshold')
    for arm in ('image', 'repeat'):
        for k, value in result[arm + '_vs_volume']['trace_max'].items():
            require(value == manifest['contrast'][arm]['trace'][k]['max'], 'trace contrast ' + arm)


def audit(root, pin=None):
    """只验指定的预测与轨迹。清单路径不能决定读哪个文件，不回读外部输入与源码。"""
    root = Path(root).resolve(strict=True)

    def take(key):
        name = root / key
        require(name.resolve(strict=True) == name and name.is_file(), 'indirect output path')
        return name.read_bytes()

    seal = take('predictions.json')
    digest = sha256(seal).hexdigest()
    if pin is not None:
        require(digest == pin.lower(), 'wrong manifest')
    manifest = json.loads(seal.decode('utf-8-sig'), object_pairs_hook=unique_object)
    cfg, hashes = manifest['config'], manifest['files']
    cam = cfg['camera']
    require(set(cam) == set(CAM) and all(abs(cam[k] - v) < 1.e-9 for k, v in CAM.items()),
            'A_30 calibration')
    require(cfg['seed'] == 62 and cfg['steps'] == 30 and cfg['reuse'] is False
            and tuple(cfg['method']) == tuple(cfg['arms']) == ARMS + ('repeat',), 'arm declarations')
    for key in ('base.npz', 'base_view.npz', 'base_right.npz'):
        require(hashes[key] == cfg['source'][key], 'source manifest ' + key)
    seen = set()

    def sealed(key):
        require(key in hashes, 'missing manifest entry ' + key)
        payload = take(key)
        require(sha256(payload).hexdigest() == hashes[key], 'hash mismatch ' + key)
        seen.add(key)
        return payload

    def read(key, keys):
        with np.load(BytesIO(sealed(key)), allow_pickle=False) as src:
            require(set(keys) <= set(src.files) and len(src.files) == len(set(src.files)),
                    'missing or duplicate output field ' + key)
            arrays = {name: src[name] for name in keys}
        if key.endswith('/trace.npz'):
            arm = key.split('/')[0]
            stats = json.loads(sealed(arm + '/stats.json'), object_pairs_hook=unique_object)
            check_stats(stats, arm, arrays)
        return arrays

    result = validate_arrays(read, cam, 13580, cfg['variant'])
    check_summary(manifest, result)
    result.update(predictions_sha256=digest, pinned=pin is not None,
                  checked_files=len(seen), unchecked_files=len(hashes) - len(seen))
    return result


def selftest():
    """纯内存构造。轴上位移使横切两轴乘 r，纵深轴乘 r²，另有静止离轴核。"""
    cam = dict(width=9, height=7, cx=4., cy=3., fx=120., fy=135., base=.5)
    n = 3
    base = dict(xyz=np.array([[0., 0., .5], [0., 0., 60 / 395], [.02, .03, .75]]),
                scale=np.tile([.02, .03, .01], (n, 1)),
                quat=np.array([[1., 0., 0., 0.], [2**-.5, 0., 0., 2**-.5], [-1., 0., 0., 0.]]),
                gray=np.full(n, .4), alpha=np.full(n, .7),
                id=np.array([0, 3, 9]), parent=np.array([-1, -1, 4]), born=np.array([0, 0, 80]))

    def cp(s):
        return {k: v.copy() for k, v in s.items()}

    frame = {k: np.full((7, 9), v) for k, v in dict(z=.5, image=.4, alpha=.8).items()}
    blobs = {'base.npz': base, 'base_view.npz': frame, 'base_right.npz': frame}

    def inputs(arm, raw_bad, guard):
        fixed = arm == 'keep'
        d = np.zeros(n) if fixed else np.array([.5, 2. if raw_bad else -1., 0.])
        scores = np.full((n, 17), np.nan)
        why = np.full(n, 'keep', dtype='U20')
        prop = d.copy()
        if not fixed:
            scores[:2] = 0.
            scores[0, GRID == d[0]] = scores[1, GRID == d[1]] = .9
            why[:] = ['move', 'move', 'support']
            if guard:
                why[1], d[1] = 'bound', 0.
        state = cp(base)
        r = 60 / (60 + d * base['xyz'][:, 2])
        state['xyz'] *= r[:, None]
        state['scale'] *= np.column_stack((r, r, r * r))
        prefix = ('protected/' if guard else 'cpu/') + arm + '/'
        blobs[prefix + 'state.npz'] = state
        blobs[prefix + 'decision.npz'] = dict(delta=d, proposed=prop, reason=why, fit=scores, held=scores)
        return state

    def fixture(protected):
        for arm in ARMS + ('repeat',):
            if arm == 'repeat':
                state = blobs[('protected/' if protected else 'cpu/') + 'volume/state.npz']
            else:
                state = inputs(arm, protected, False)
                if protected:
                    state = inputs(arm, True, True)
            xyz = state['xyz']
            z = xyz[:, 2]
            p = np.column_stack([4 + 120 * xyz[:, 0] / z, 3 + 135 * xyz[:, 1] / z, 60 / z])
            ready = dict(p=p.astype('f4'), q=state['quat'].astype('f4'),
                         s=np.log(state['scale']).astype('f4'),
                         a=np.full((n, 1), np.log(.7/.3), 'f4'), c=np.full((n, 1), np.log(.4/.6), 'f4'),
                         **{k: state[k] for k in META})
            blobs['ready/' + arm + '.npz'] = ready
            trace = {k: np.repeat(ready[k][None], 31, 0) for k in PARAM}
            trace['step'] = np.arange(31)
            trace['loss'] = np.linspace(.02, .01, 30)
            trace['p'][:, 0, 2] += np.arange(31) * .01
            blobs[arm + '/trace.npz'] = trace
            blobs[arm + '/init.npz'] = cp(state)
            final = cp(state)
            final['xyz'][0, 2] = 60. / float(trace['p'][-1, 0, 2])
            blobs[arm + '/final.npz'] = final
            for phase in ('init', 'final'):
                for suffix in ('_view', '_right'):
                    img = cp(frame)
                    if arm != 'keep':
                        img['z'][0, 0] -= .0002
                    blobs[arm + '/' + phase + suffix + '.npz'] = img

    def run(variant):
        return validate_arrays(lambda k, fields: blobs[k], cam, n, variant)

    fixture(False)
    raw = run('raw')
    require(raw['effect']['moved'] == 2 and raw['effect']['changed_left'], 'raw selftest')
    fixture(True)
    safe = run('protected')
    require(safe['effect']['moved'] == 1 and safe['arms']['volume']['bound'] == 1, 'guard selftest')
    expected = dict(both=63, before_only=0, after_only=0, above_0_1_mm=1)
    action = dict(moved=1, n=n, effect=True, keep=expected, original=expected)
    summary = dict(action=action, stats={k: {'moved': int(k != 'keep')} for k in ARMS + ('repeat',)},
                   contrast={k: {'trace': {p: {'max': 0.} for p in PARAM + ('loss',)}}
                             for k in ('image', 'repeat')})
    check_summary(summary, safe)
    stats = dict(method='keep', seed=62, optimizer='Adam', changes=[], eps=1.e-10,
                 learning_rates=[.035, .006, .018, .04, .035], betas=[.9, .999],
                 trace=list(enumerate(np.linspace(.02, .01, 30), start=1)))
    check_stats(stats, 'keep', blobs['keep/trace.npz'])
    faults = [('cpu/volume/state.npz', 'scale', (0, 2), base['scale'][0, 2] * 120 / 120.5),
              ('cpu/volume/state.npz', 'xyz', (0, 2), 60 / 119.5),
              ('cpu/volume/state.npz', 'xyz', (2, 1), .04),
              ('protected/volume/decision.npz', 'reason', 1, 'guard_occluded'),
              ('volume/init.npz', 'parent', 2, 3),
              ('volume/trace.npz', 'p', (17, 0, 2), 400.),
              ('repeat/trace.npz', 'q', (0, 0, 0), -1.)]
    for key, channel, idx, x in faults:
        a = blobs[key][channel]
        old, a[idx] = a[idx], x
        try:
            run('protected')
        except Mismatch:
            pass
        else:
            raise Mismatch('missed synthetic fault ' + key)
        finally:
            a[idx] = old
    action['moved'] = 2
    try:
        check_summary(summary, safe)
    except Mismatch:
        pass
    else:
        raise Mismatch('missed forged action count')
    return dict(synthetic=True, raw_moves=raw['effect']['moved'],
                protected_moves=safe['effect']['moved'], faults_detected=len(faults) + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if (args.run is None) != args.selftest or (args.selftest and args.sha256):
        parser.error('supply RUN [--sha256 HASH] or --selftest')
    try:
        with np.errstate(divide='raise', invalid='raise', over='raise'):
            data = selftest() if args.selftest else audit(args.run, args.sha256)
        print(json.dumps(dict(ok=True, **data), allow_nan=False, sort_keys=True))
    except Exception as exc:
        # 不将故障机器的文件路径、逐核读数或外部文件内容写入审计报告。
        message = str(exc) if isinstance(exc, Mismatch) else type(exc).__name__
        print(json.dumps(dict(ok=False, error=message)))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
