"""E077 独立 CPU 封存验收。audit.py RUN [--ready] 或 audit.py --selftest。

只读代码中列出的无参考产物，stdout 输出 JSON。检验封存内部一致性，外部仍需
预先锁定 ready.json 和 predictions.json 的散列。时序、分臂文件和末步回算不能
排除故意伪造运行记录，不能从终态证明 Adam 起初为空，也不重做渲染或可见性。
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import re

import numpy as np


ROLES = ('keep', 'volume', 'window') + tuple(
    a + '_' + b for a in ('plane', 'thin') for b in ('legacy', 'local3', 'stable', 'joint'))
PRIORITY = ('keepA', 'keepB', 'plane_joint', 'plane_stable', 'thin_joint', 'thin_stable')
META = ('id', 'parent', 'born')
FIELD = dict(xyz=3, scale=3, quat=4, alpha=0, gray=0)
WIDTH = dict(p=3, q=4, s=3, a=1, c=1)
LR = dict(p=.035, q=.006, s=.018, a=.04, c=.035)
CAM = dict(width=1281, height=385, fx=2073.606492738691, fy=2073.606492738691,
           cx=640.2096481323242, cy=192.082389831543, base=.30156027102057065)
COPIES = ('init.npz', 'init.json', 'init_native_view.npz', 'init_native_right.npz')


class Mismatch(ValueError):
    pass


def need(test, why):
    if not test:
        raise Mismatch(why)


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def equal(x, y):
    return x.keys() == y.keys() and all(x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k]) for k in x)


def shape(x, target, kind='f'):
    need(x.shape == target and x.dtype.kind in kind and np.isfinite(x).all(), 'shape/type/finiteness')


def field(d, n, ref=None, native=False):
    widths = WIDTH if native else FIELD
    need(d.keys() == widths.keys() | set(META), 'field keys')
    for k in META:
        shape(d[k], (n,), 'i')
        if ref is not None:
            need(np.array_equal(d[k], ref[k]), 'lineage or row order')
    if ref is None:
        need(len(np.unique(d['id'])) == n and d['id'].min() >= 0 and d['born'].min() >= 0
             and d['parent'].min() >= -1 and (d['parent'] < d['id']).all(), 'lineage')
    for k, w in widths.items():
        shape(d[k], (n, w) if w else (n,))
    if native:
        need(all(d[k].dtype == np.float32 for k in WIDTH), 'native dtype')
        need(d['p'][:, 2].min() >= 48 and d['p'][:, 2].max() <= 396
             and d['s'].min() >= -11 and d['s'].max() <= -1.5, 'training range')
    else:
        need(d['xyz'][:, 2].min() > 0 and d['scale'].min() > 0
             and all(d[k].min() >= 0 and d[k].max() <= 1 for k in ('alpha', 'gray')), 'physical bounds')
    q = d['q' if native else 'quat'].astype(float)
    need(abs(np.linalg.norm(q, axis=1) - 1).max() <= 2.e-6, 'unit quaternion')


def decode(cam, raw, exported):
    """原生量以 float64 另算，不靠统计表推断重载成功。"""
    u, v, d = raw['p'].astype(float).T
    z = cam['fx'] * cam['base'] / d
    xyz = np.column_stack(((u - cam['cx']) * z / cam['fx'], (v - cam['cy']) * z / cam['fy'], z))
    err = float(abs(xyz - exported['xyz']).max())
    q = raw['q'].astype(float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    need(err <= 5.e-6 and abs(q - exported['quat']).max() <= 2.e-6
         and abs(exported['scale'] / np.exp(raw['s'].astype(float)) - 1).max() <= 2.e-6,
         'geometry roundtrip')
    for k, dest in (('a', 'alpha'), ('c', 'gray')):
        value = 1 / (1 + np.exp(-raw[k].ravel().astype(float)))
        need(abs(value - exported[dest]).max() <= 4.e-7, 'appearance roundtrip')
    return err


def checkpoint(arr, cam, base, raw, prefix, report):
    """两次物理导出和双眼通道。重读的图不要求无误差。"""
    fields = {k: arr(prefix + k + '.npz') for k in ('', '_reload')}
    errors = []
    for value in fields.values():
        field(value, len(base['id']), base)
        errors.append(decode(cam, raw, value))
    for side, record in zip(('_view', '_right'), report['reload'], strict=True):
        old, new = (arr(prefix + head + side + '.npz') for head in ('_native', ''))
        for v in (old, new):
            need(set(v) == {'alpha', 'z', 'image'}, 'view channels')
            for a in v.values():
                shape(a, (cam['height'], cam['width']))
            need(v['z'].min() >= 0 and np.array_equal(v['z'] > 0, v['alpha'] > 1.e-6)
                 and all(v[k].min() >= 0 and v[k].max() <= 1.00001 for k in ('image', 'alpha')),
                 'view bounds')
        for k in old:
            gap = abs(old[k].astype(float) - new[k])
            item = record['delta'][k]
            need(item['changed'] == np.count_nonzero(gap) and item['max'] == gap.max()
                 and abs(item['mean'] - gap.mean()) < 1.e-12, 'reload report')
            if k == 'image':
                need(gap.mean() < .002, 'view reload drift')
        before, after = ((v['z'] > 0) & (v['alpha'] <= 1) for v in (old, new))
        common = before & after
        mm = 1000 * abs(old['z'][common].astype(float) - new['z'][common])
        for k, mask in (('both', common), ('before_only', before & ~after),
                        ('after_only', after & ~before), ('above_0_1_mm', mm > .1)):
            need(record[k] == np.count_nonzero(mask), 'reload coverage')
        fields['_native' + side], fields[side] = old, new
    return fields, max(errors)


def initial(arr, doc, cam, n):
    base = arr('base.npz')
    field(base, n)
    equivalent, starts, moved, error = {}, {}, {}, 0.
    for role in ROLES:
        cpu = arr('cpu/' + role + '/state.npz')
        nat = arr('ready/' + role + '.npz')
        delta = arr('cpu/' + role + '/decision.npz', 'delta')
        shape(delta, (n,), 'fi')
        need(np.isin(delta, np.arange(-3.5, 4., .5)).all(), 'decision grid')
        field(cpu, n, base)
        field(nat, n, base, True)
        selected = delta != 0
        moved[role] = int(selected.sum())
        if role == 'keep':
            keep = nat
            need(equal(keep, arr('parent.npz')), 'keep native != parent')
            need(not selected.any() and equal(cpu, base), 'keep must be unchanged')
        for k in FIELD:
            m = slice(None) if k in ('gray', 'alpha') else ~selected
            need(np.array_equal(cpu[k][m], base[k][m]), 'unmoved kernel')
        for k in WIDTH:
            m = slice(None) if k in ('a', 'c') else ~selected
            need(np.array_equal(nat[k][m], keep[k][m]), 'unmoved parameter')
        need(np.array_equal(nat['p'][:, :2], keep['p'][:, :2]) and
             np.array_equal(nat['p'][:, 2], keep['p'][:, 2] + delta.astype('f4')), 'disparity restart')
        need(np.array_equal(cpu['xyz'][:, 2] != base['xyz'][:, 2], selected), 'fake motion')
        report = doc(role + '/init.json')
        need(report['empty'] is True and report['seed'] == 62, 'declared initial state')
        init, e = checkpoint(arr, cam, base, nat, role + '/init', report)
        error = max(error, e, decode(cam, nat, cpu))
        # 先以 CPU 完整场筛选，再按值逐项比较原生场、两次导出及四帧。不凭核数或散列去重。
        representative = role
        for other, (x, y) in starts.items():
            if not equal(cpu, x) or not equal(nat, y):
                continue
            if all(equal(v, arr(other + '/init' + k + '.npz')) for k, v in init.items()):
                representative = other
                break
        if representative == role:
            starts[role] = (cpu, nat)
        equivalent[role] = representative
    need(equivalent['plane_legacy'] == equivalent['thin_legacy'] == 'keep', 'legacy not reproduced')
    return base, equivalent, moved, error


def schedule(eq, moved):
    if not moved['plane_joint'] or all(eq[k] == 'keep' for k in PRIORITY[2:]):
        return {}, []
    first = {'keep': 'keepA'}
    mapping = {'keepA': 'keepA', 'keepB': 'keepB'}
    for role in PRIORITY[2:]:
        mapping[role] = first.setdefault(eq[role], role)
    orders = []
    for i in range(8):
        order = [k for k in PRIORITY if mapping[k] == k]
        random.Random(77100 + i).shuffle(order)
        orders.append(order)
    return mapping, orders


def training(start, end, trace, hist, stats, run):
    """逐行核起终点，用末步一二阶矩逆查 Adam 最后一次更新及投影。"""
    n = len(start['id'])
    need(stats['method'] == run and stats['seed'] == 62 and stats['optimizer'] == 'Adam'
         and stats['changes'] == [] and stats['learning_rates'] == list(LR.values())
         and stats['betas'] == [.9, .999] and stats['eps'] == 1.e-10
         and 0 < stats['training_and_io_seconds'] < float('inf'), 'optimizer configuration')
    shape(trace['loss'], (30,))
    need(np.array_equal(trace['step'], np.arange(31)) and trace['loss'].min() >= 0
         and np.array_equal(stats['trace'], np.column_stack((trace['step'][1:], trace['loss']))),
         'training log')
    shape(hist['heat'], (n, 2, 4))
    shape(hist['seen'], (n, 2))
    need(hist['heat'].min() >= 0 and hist['seen'].min() >= 0 and hist['seen'].max() <= 30
         and np.array_equal(hist['seen'], np.rint(hist['seen'])), 'history count')
    # 空 Adam 的必要条件。对 m_t 展开后，按 v_t 的权做 Cauchy 上界。
    # ε 只会缩小步长。截幅为非扩张投影，四元数归一化另留四倍分量界。
    t = np.arange(1, 31)
    factor = .1 / (1 - .9**t) * np.sqrt((1 - .999**t) / .001 * np.cumsum((.9**2 / .999)**(t - 1)))
    changed = np.zeros(30, bool)
    worst = 0.
    for k, w in WIDTH.items():
        v = trace[k]
        shape(v, (31, n, w))
        need(v.dtype == np.float32 and np.array_equal(start[k], v[0]) and np.array_equal(end[k], v[-1]),
             'trajectory endpoints')
        changed |= (v[1:] != v[:-1]).any((1, 2))
        previous = v[:-1].clip(-9., 9.) if k in ('a', 'c') else v[:-1]
        cap = (4 if k == 'q' else 1) * LR[k] * factor[:, None, None]
        need((abs(v[1:] - previous) <= cap + 1.e-5 + 3 * np.spacing(abs(v[1:]))).all(),
             'infeasible Adam trajectory')
        if k == 'p':
            need(v[:, :, 2].min() >= 48 and v[:, :, 2].max() <= 396, 'trace disparity')
        if k == 'q':
            need(abs(np.linalg.norm(v.astype(float), axis=2) - 1).max() <= 2.e-6, 'trace q')
        if k == 's':
            need(v.min() >= -11 and v.max() <= -1.5, 'trace log axes')
        if k in ('a', 'c'):
            need(abs(v[1:]).max() <= 9, 'trace logits')
        need(np.asarray(hist[k + '_step']).shape == () and hist[k + '_step'] == 30, 'Adam steps')
        m, s = [hist[k + '_' + key].astype(float) for key in ('exp_avg', 'exp_avg_sq')]
        shape(m, (n, w))
        shape(s, (n, w))
        need(s.min() >= 0, 'negative second moment')
        expected = v[-2].astype(float) - LR[k] * m / (1 - .9**30) / (np.sqrt(s / (1 - .999**30)) + 1.e-10)
        if k == 'q':
            expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        elif k == 'p':
            expected[:, 2] = expected[:, 2].clip(48, 396)
        else:
            expected = expected.clip(-11., -1.5) if k == 's' else expected.clip(-9., 9.)
        gap = abs(expected - v[-1])
        need((gap <= 3.e-6 + 3 * np.spacing(abs(v[-1]))).all(), 'Adam last update')
        worst = max(worst, float(gap.max()))
    need(changed.any(), 'entire trajectory unchanged')
    return worst


def block_times(block, order, last):
    need(block['order'] == order and len(block['times_ns']) == len(order), 'execution order')
    for start, end in block['times_ns']:
        need(type(start) is type(end) is int and last < start < end, 'timer overlap')
        last = end
    return last


def digest(payload):
    return sha256(payload).hexdigest()


def examine(take, ready_only, n=13580, cam=CAM):
    """按受控文件名取值，清单不决定可读取的路径。每个训练实例有独立封存。"""
    parse = lambda b: json.loads(b.decode('utf-8-sig'), object_pairs_hook=unique)
    rdata = take('ready.json')
    ready = parse(rdata)
    lock = dict(ready['files'])
    lock['ready.json'] = digest(rdata)
    result = dict(ready_sha256=lock['ready.json'], ready_only=ready_only)
    if not ready_only:
        seal = take('predictions.json')
        result['predictions_sha256'] = digest(seal)
        sealed_plan = parse(seal)
        need(all(sealed_plan[k] == ready[k] for k in ('equivalent', 'mapping', 'orders', 'stopped')),
             'plan mismatch')
        total = sealed_plan['files']
        need(lock.items() <= total.items(), 'ready seal changed')
        lock = total
    checked = {'ready.json'}

    def sealed(key):
        payload = take(key)
        need(digest(payload) == lock[key], 'hash mismatch ' + key)
        checked.add(key)
        return payload

    def doc(key):
        return parse(sealed(key))

    def arr(key, name=None):
        with np.load(BytesIO(sealed(key)), allow_pickle=False) as f:
            need(len(f.files) == len(set(f.files)), 'duplicate array')
            return dict(f) if name is None else f[name]

    cpu = doc('cpu.json')
    config = cpu['config']
    need(cpu['files'].items() <= ready['files'].items() and cpu['failed'] == [], 'CPU seal')
    need(ready['config_cpu'] == lock['cpu.json'] and ready['variant'] == 'raw'
         and ready['seed'] == 62 and ready['steps'] == 30, 'ready settings')
    need(set(config['camera']) == set(cam) and all(abs(config['camera'][k] - v) <= 1.e-9 for k, v in cam.items())
         and config['seed'] == 62 and config['steps'] == 30
         and config['roles'] == list(ROLES) and config['source']['base.npz'] == lock['base.npz'],
         'configuration')
    base, eq, moved, err = initial(arr, doc, cam, n)
    need(all(moved[k] == cpu['arms'][k]['moved'] for k in ROLES), 'movement counts')
    mapping, orders = schedule(eq, moved)
    need(ready['plane_moves'] == moved['plane_joint'] and ready['stopped'] == (not orders), 'stop rule')
    need((ready['equivalent'], ready['mapping'], ready['orders']) == (eq, mapping, orders),
         'complete states, priority or shuffle')
    result.update(kernels=n, equivalent=eq, mapping=mapping, moved=moved, init_max_m=err,
                  blocks=len(orders), checked_files=len(checked), unchecked_files=len(lock) - len(checked),
                  executions=0)
    if ready_only:
        return result

    runs = {f'b{i}_{k}' for i, row in enumerate(orders) for k in row}
    need({k.split('/')[0] for k in lock if re.match(r'^b\d+_', k)} == runs and
         {k for k in lock if re.fullmatch(r'b\d+\.json', k)} == {f'b{i}.json' for i in range(len(orders))},
         'missing or extra training')
    traces = {}
    max_adam = last = max_final = 0
    for i, row in enumerate(orders):
        block = doc(f'b{i}.json')
        last = block_times(block, row, last)
        need(block['ready'] == lock['ready.json'] and set(block['trained']) == set(row)
             and block['previous'] == (lock[f'b{i-1}.json'] if i else None), 'block chain')
        prior = []
        for role, (begin, end) in zip(row, block['times_ns'], strict=True):
            run = f'b{i}_{role}'
            folder = run + '/'
            source = 'keep' if role in ('keepA', 'keepB') else role
            key = 'ready/' + run + '.npz'
            trained = doc(folder + 'trained.json')
            sig = lock[folder + 'trained.json']
            need(block['trained'][role] == sig and trained['variant'] == 'raw'
                 and doc(folder + 'clock.json') == dict(ns=[begin, end], block=i, role=role,
                                                         prior=prior, sha=sig), 'clock chain')
            prior.append(sig)
            need(trained['ready'] == lock['ready.json'] and
                 trained['native'] == lock[key] == lock['ready/' + source + '.npz'], 'restart binding')
            need(all(lock[folder + k] == lock[source + '/' + k] for k in COPIES), 'init not copied')
            for k in COPIES:
                sealed(folder + k)
            extra = {folder + s for s in ('trained.json', 'clock.json', 'final_visibility.npz')}
            files = {p[len(folder):]: h for p, h in lock.items()
                     if p.startswith(folder) and p not in extra}
            need(files == trained['files'], 'training submanifest')
            stats = doc(folder + 'stats.json')
            need(stats['phases']['init'] == doc(source + '/init.json') and
                 stats['training_and_io_seconds'] <= (end - begin) * 1.e-9 + .000001, 'timing or init')
            start = arr(key)
            finish = arr(folder + 'end.npz')
            field(finish, n, base, True)
            gap = training(start, finish, arr(folder + 'trace.npz'), arr(folder + 'history.npz'), stats, run)
            max_adam = max(max_adam, gap)
            _, error = checkpoint(arr, cam, base, finish, folder + 'final', stats['phases']['final'])
            max_final = max(max_final, error)
            traces.setdefault(lock[folder + 'trace.npz'], []).append(run)
    result.update(checked_files=len(checked), unchecked_files=len(lock) - len(checked),
                  executions=len(runs), keep_executions=sum(k.endswith(('_keepA', '_keepB')) for k in runs),
                  equal_trace_files=[v for v in traces.values() if len(v) > 1],
                  final_max_m=max_final, last_adam_max_abs=max_adam)
    return result


def audit(root, ready=False):
    root = Path(root).resolve(strict=True)
    used = set()

    def take(key):
        path = root / key
        need(path.is_file() and path.resolve(strict=True) == path, 'missing or indirect path')
        if re.fullmatch(r'b\d+_[^/]+/(trace\.npz|stats\.json|history\.npz|trained\.json|clock\.json)', key):
            identity = path.stat().st_ino
            if identity:
                need(identity not in used, 'same training file reused')
                used.add(identity)
        return path.read_bytes()

    return examine(take, ready)


def selftest():
    """内存中的小型完整封存，刻意让两次 keep 的数值结果完全相同。"""
    blobs = {}
    cam = dict(width=3, height=2, fx=120., fy=100., cx=1., cy=.5, base=.5)
    meta = dict(id=np.array([1, 9]), parent=np.array([-1, 2]), born=np.array([0, 80]))
    frame = {k: np.full((2, 3), x) for k, x in dict(alpha=.7, z=.5, image=.35).items()}
    report = dict(delta={k: dict(changed=0, mean=0., max=0.) for k in frame},
                  both=6, before_only=0, after_only=0, above_0_1_mm=0)
    init = dict(empty=True, seed=62, reload=[report, report])
    export = lambda x: json.dumps(x).encode()
    index = lambda prefix='': {k[len(prefix):]: digest(v) for k, v in blobs.items() if k.startswith(prefix)}

    def save(key, **items):
        mem = BytesIO()
        np.savez(mem, **items)
        blobs[key] = mem.getvalue()

    def physical(t):
        x, y, d = t['p'].astype(float).T
        z = 60 / d
        return dict(xyz=np.column_stack(((x - 1) * z / 120, (y - .5) * z / 100, z)),
                    quat=t['q'], scale=np.exp(t['s'].astype(float)), alpha=np.full(2, .5),
                    gray=np.full(2, .5), **meta)

    def phase(key, t):
        save(key + '.npz', **physical(t))
        blobs[key + '_reload.npz'] = blobs[key + '.npz']
        for s in ('_view', '_right', '_native_view', '_native_right'):
            save(key + s + '.npz', **frame)

    raw, moved = {}, {}
    eq = {}
    for r in ROLES:
        move = int(r in ('volume', 'plane_local3', 'plane_stable', 'plane_joint', 'thin_joint'))
        moved[r] = dict(moved=move)
        eq[r] = 'volume' if move else 'keep'
        t = {k: np.zeros((2, w), 'f4') for k, w in WIDTH.items()}
        t.update(meta)
        t['q'][:, 0] = 1
        t['s'][:] = -4
        t['p'][:] = [1., .5, 120.]
        delta = np.array([.5 * move, 0.])
        t['p'][:, 2] += delta
        t['s'][0] += np.log(120 / float(t['p'][0, 2])) * np.array([1., 1., 2.])
        raw[r] = t
        save('cpu/' + r + '/state.npz', **physical(t))
        save('cpu/' + r + '/decision.npz', delta=delta)
    blobs['base.npz'] = blobs['cpu/keep/state.npz']
    config = dict(camera=cam, roles=list(ROLES), seed=62, steps=30, source={'base.npz': digest(blobs['base.npz'])})
    blobs['cpu.json'] = export(dict(config=config, arms=moved, files=index(), failed=[]))
    for r in ROLES:
        save('ready/' + r + '.npz', **raw[r])
        phase(r + '/init', raw[r])
        blobs[r + '/init.json'] = export(init)
    blobs['parent.npz'] = blobs['ready/keep.npz']
    mapping, orders = schedule(eq, {'plane_joint': 1})
    need(mapping['thin_stable'] == 'keepA' and mapping['plane_stable'] == 'plane_joint'
         and mapping['thin_joint'] == 'plane_joint' and all(len(row) == 3 for row in orders)
         and schedule(eq, {'plane_joint': 0}) == ({}, []), 'synthetic aliases')
    plan = dict(equivalent=eq, mapping=mapping, orders=orders, stopped=False)
    ready = dict(files=index(), variant='raw', seed=62, steps=30, plane_moves=1,
                 config_cpu=digest(blobs['cpu.json']), **plan)
    blobs['ready.json'] = export(ready)
    ready_hash = digest(blobs['ready.json'])
    now = 10
    for i, row in enumerate(orders):
        times, trained = [], {}
        for role in row:
            src = role if role == 'plane_joint' else 'keep'
            t = raw[src]
            run = f'b{i}_{role}'
            folder = run + '/'
            for key in COPIES:
                blobs[folder + key] = blobs[src + '/' + key]
            blobs['ready/' + run + '.npz'] = blobs['ready/' + src + '.npz']
            trace = {k: np.tile(t[k][None], (31, 1, 1)) for k in WIDTH}
            trace['p'][:, 0, 0] -= .035 * np.arange(31)
            trace.update(step=np.arange(31), loss=np.linspace(.2, .1, 30))
            hist = dict(heat=np.ones((2, 2, 4)), seen=np.full((2, 2), 30.))
            for k in WIDTH:
                hist[k + '_step'] = np.array(30.)
                hist[k + '_exp_avg'] = np.zeros_like(t[k])
                hist[k + '_exp_avg_sq'] = np.zeros_like(t[k])
            hist['p_exp_avg'][0, 0] = .1 * (1 - .9**30)
            hist['p_exp_avg_sq'][0, 0] = .01 * (1 - .999**30)
            end = dict(meta, **{k: trace[k][-1] for k in WIDTH})
            stats = dict(method=run, seed=62, changes=[], training_and_io_seconds=.001,
                         trace=np.column_stack((trace['step'][1:], trace['loss'])).tolist(),
                         learning_rates=list(LR.values()), betas=[.9, .999], eps=1.e-10,
                         optimizer='Adam', phases=dict(init=init, final=dict(reload=init['reload'])))
            save(folder + 'end.npz', **end)
            save(folder + 'trace.npz', **trace)
            save(folder + 'history.npz', **hist)
            phase(folder + 'final', end)
            blobs[folder + 'stats.json'] = export(stats)
            blobs[folder + 'trained.json'] = export(dict(files=index(folder), variant='raw',
                ready=ready_hash, native=digest(blobs['ready/' + run + '.npz'])))
            times.append([now, now + 2_000_000])
            now += 3_000_000
            sig = digest(blobs[folder + 'trained.json'])
            blobs[folder + 'clock.json'] = export(dict(ns=times[-1], block=i, sha=sig, role=role,
                                                       prior=list(trained.values())))
            trained[role] = sig
        blobs[f'b{i}.json'] = export(dict(order=row, times_ns=times, trained=trained,
            previous=digest(blobs[f'b{i-1}.json']) if i else None, ready=ready_hash))
    blobs['predictions.json'] = export(dict(files=index(), **plan))
    examine(blobs.__getitem__, True, 2, cam)
    got = examine(blobs.__getitem__, False, 2, cam)
    need(got['executions'] == 24 and got['keep_executions'] == 16 and got['equal_trace_files'],
         'missing real repeat')
    faults = []

    def reject(tag, f):
        try:
            f()
        except Mismatch:
            faults.append(tag)
        else:
            raise Mismatch('missed ' + tag)

    def change(obj, key, bad, fn):
        old, obj[key] = obj[key], bad
        try:
            reject(key, fn)
        finally:
            obj[key] = old

    run_ready = lambda: examine(blobs.__getitem__, True, 2, cam)
    for bad in (dict(mapping=dict(mapping, keepB='keepA')), dict(orders=orders[1:]),
                dict(equivalent=dict(eq, plane_joint='keep'))):
        change(blobs, 'ready.json', export(dict(ready, **bad)), run_ready)
    change(blobs, 'b0_keepB/trace.npz', b'no repeat', lambda: examine(blobs.__getitem__, False, 2, cam))
    change(hist, 'p_step', np.array(60.), lambda: training(t, end, trace, hist, stats, run))
    change(hist, 'p_exp_avg', -hist['p_exp_avg'], lambda: training(t, end, trace, hist, stats, run))
    change(trace, 'q', -trace['q'], lambda: training(t, end, trace, hist, stats, run))
    spike = trace['p'].copy()
    spike[13, 1, 0] += 1.
    change(trace, 'p', spike, lambda: training(t, end, trace, hist, stats, run))
    change(end, 'parent', np.array([-1, 7]), lambda: field(end, 2, t, True))
    reject('clock', lambda: block_times(dict(times_ns=times, order=row), row, times[0][1]))
    return dict(synthetic=True, executions=got['executions'], keep_executions=got['keep_executions'],
                faults_detected=len(faults), last_adam_max_abs=got['last_adam_max_abs'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', type=Path)
    parser.add_argument('--ready', action='store_true')
    parser.add_argument('--selftest', action='store_true')
    opt = parser.parse_args()
    if (opt.run is None) != opt.selftest or (opt.selftest and opt.ready):
        parser.error('RUN [--ready] or --selftest')
    try:
        with np.errstate(invalid='raise', divide='raise', over='raise'):
            report = selftest() if opt.selftest else audit(opt.run, opt.ready)
        print(json.dumps(dict(ok=True, **report), allow_nan=False, sort_keys=True))
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=str(exc) if isinstance(exc, Mismatch) else type(exc).__name__)))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
