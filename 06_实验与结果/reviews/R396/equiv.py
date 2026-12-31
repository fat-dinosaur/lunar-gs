"""R396 — E078 整幅与 E079 分块的独立合成验收。无文件输入输出。"""
from copy import copy
from io import BytesIO
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / '05_算法代码/ellipsoid_gs'))
import birth78_run as app  # 此模块先将数值库限制为单线程 CPU
from birth78_run import b, alg, naive
import numpy as np
import tile79 as t


def require(ok, where):
    if not ok:
        raise AssertionError(where)


def same(x, y, where):
    """比较数组 C 序字节、嵌套结构和标量，报告第一个不等位置。"""
    if isinstance(x, np.ndarray):
        require(isinstance(y, np.ndarray) and (x.dtype, x.shape) == (y.dtype, y.shape), where)
        if x.tobytes() != y.tobytes():
            i = np.flatnonzero(np.frombuffer(x.tobytes(), 'u1') !=
                               np.frombuffer(y.tobytes(), 'u1'))[0] // x.itemsize
            raise AssertionError(f'{where} [{i}] {x.flat[i]!r} != {y.flat[i]!r}')
    elif isinstance(x, alg.Atom):
        require(isinstance(y, alg.Atom), where)
        same(vars(x), vars(y), where)
    elif isinstance(x, dict):
        require(isinstance(y, dict) and x.keys() == y.keys(), where + '.keys')
        for name in x:
            same(x[name], y[name], f'{where}.{name}')
    elif isinstance(x, (tuple, list)):
        require(isinstance(y, type(x)) and len(x) == len(y), where + '.length')
        for j, (u, v) in enumerate(zip(x, y, strict=True)):
            same(u, v, f'{where}[{j}]')
    elif isinstance(x, (float, np.floating)):
        require(isinstance(y, (float, np.floating)) and float(x).hex() == float(y).hex(), where)
    else:
        require(x == y, where)


def layers(k, rows):
    geom = [b.one._geometry(k, u, v, np.array([d]), size)
            for u, v, d, size, a, c, uid in rows]
    f = {key: np.concatenate([g[key] for g in geom]) for key in geom[0]}
    f.update(alpha=np.array([r[4] for r in rows], 'f4'), gray=np.array([r[5] for r in rows], 'f4'),
             id=np.array([r[6] for r in rows], 'i8'), parent=np.full(len(rows), -1, 'i8'),
             born=np.zeros(len(rows), 'i8'))
    return f


def scenes():
    k = b.field.Rig(126, 52, 256., 256., 80., 24., .25)
    # 同深旧核先存 id 53，真正排在前面的 id 9 在两眼中心使 T 精确为 0。
    old = [(80, 24, 64, 3, .77, .88, 53), (80, 24, 52, 18, .26, .15, 40),
           (80, 24, 64, 2, 1., .125, 9), (80, 24, 64, 4, .54, .2, 35),
           (112, 16, 96, 2, .68, .72, 17), (54, 6, 90, 2, .5, .4, 61)]
    actual = old.copy()
    actual[2] = (80, 24, 64, 2, 1., .625, 9)
    actual += [(62, 8, 54, 1.25, .85, .97, 70), (72, 14, 56.5, 2, .75, .81, 71),
               (90, 33, 66, 2, .84, .91, 72), (91, 40, 79, 3, .71, .86, 73)]
    src = layers(k, old)
    im = naive.render(k, layers(k, actual))['image']
    ok = np.ones_like(im, bool)
    ok[0, 27:29, :] = False
    ok[1, :, 30:32] = False
    ok[1, 1::2, 15:17] = False
    im[~ok] = np.nan
    yield 'stack', k, src, im, ok
    yield 'empty', k, src, im, np.zeros_like(ok)

    # 远端只允许 d=48，近端允许整个网格。奇数图高会暴露两眼行号串位。
    k = b.field.Rig(410, 39, 192., 192., 206., 18., .25)
    old = [(52, 28, 48, 2, .32, .17, 4), (400, 8, 230, 2, .43, .16, 2)]
    actual = old + [(52, 28, 48, 2, .9, .95, 8), (400, 8, 396, 1.25, .89, .94, 9)]
    im = naive.render(k, layers(k, actual))['image']
    ok = np.ones_like(im, bool)
    ok[0, 32, 51] = False
    ok[1, 9::2, 7] = False
    im[~ok] = np.nan
    yield 'ends', k, layers(k, old), im, ok


def run(module, k, src, im, ok):
    old = {a: v.copy() for a, v in src.items()}
    s, cells = module.prepare(k, im.copy(), old, ok.copy())
    banks = {}

    def store(j, bank):
        require(j not in banks, f'duplicate bank {j}')
        with BytesIO() as buf:
            np.savez(buf, **bank)
            buf.seek(0)
            with np.load(buf, allow_pickle=False) as out:
                banks[j] = {a: out[a] for a in out.files}

    kw = {} if module is b else dict(cap=32_000_000, height=4)
    pool, tint, details = module.propose_all(s, old, store, lambda: None, **kw)
    same(src, old, 'untouched source')
    require(set(banks) == set(range(len(cells))), 'missing bank')
    common = dict(camera=vars(s.index.cam), grid=s.grid, cells=cells, anchors=s.anchors,
                  photos=s.photos, valid=s.valid, sigma=s.sigma,
                  residual=s.residual, image=s.index.image, banks=banks, pool=pool, tint=tint,
                  raw=details['raw'], legal=details['legal'])
    return s, common


def arm(k, src, s, common, label, ref):
    accepted, trail = b.choose(s, common['pool'].get(b.SOURCES.get(label), []), label)
    full = alg.append(src, accepted, step=121)
    check = naive.check(src, full, rig=k)
    view = naive.render(k, full)
    fast = b.prediction(s, accepted)
    gap = float(np.max(np.abs(view['image'] - fast)))
    require(gap <= 1.e-7, label + '.render')
    stats = app.summarize(k, src, s, full, view, ref, trail, accepted, common['tint'], common['cells'])
    return dict(accepted=accepted, trail=trail, full=full, check=check, view=view,
                prediction=fast, gap=gap, stats=stats)


def collision(s, common):
    # 从真实提名复制一个足迹，另造恰好被一颗核解释的残差。单测不计入自然提名。
    a = next(x for x in common['pool']['joint'] if x is not None and
             x.info['alpha'] >= .1 and x.info['isolated'] == 'pass')
    scene = copy(s)
    scene.residual = np.zeros_like(s.residual)
    scene.residual.ravel()[a.pixel] = a.delta
    pair = [alg.Atom(a.row, a.pixel, a.delta, a.opacity, dict(a.info, anchor=j, far=0.))
            for j in range(2)]
    guard, log = b.choose(scene, pair, 'guard')
    both, raw = b.choose(scene, pair, 'joint')
    require(len(guard) == 1 and log[1]['reason'] == 'conflict' and log[1]['recheck']
            and len(both) == 2, 'duplicate veto')
    return log, raw, b.prediction(scene, guard), b.prediction(scene, both)


def verify(name, k, src, im, ok):
    s, x = run(b, k, src, im, ok)
    st, y = run(t, k, src, im, ok)
    same(x, y, name)
    ref = naive.render(k, src)
    worst = float(np.max(np.abs(ref['image'] - s.index.image)))
    require(worst <= 1.e-7, name + '.old')
    if name == 'stack':
        require(np.ptp([v for u, v in s.anchors]) > 16, 'stripe span')
        require(s.index.image[0, 24, 80] == s.index.image[1, 24, 16] == .125, 'tie order')
        require(any(a.get('id') == 9 and a['gain'] > 0 for a in x['tint']), 'retint')
        require(len({a.z for a in x['pool']['joint'] if a}) >= 3, 'depth diversity')
        same(collision(s, x), collision(st, y), 'duplicate')
    if name == 'ends':
        require({(52, 28), (400, 8)}.issubset(s.anchors), 'end anchors')
        ds = np.concatenate([a['ds'] for a in x['banks'].values()])
        require(ds.min() == 48 and ds.max() == 396, 'end candidates')
        require(None in x['pool']['ncc'], 'invalid ncc')
    if name == 'empty':
        require(not x['banks'], 'empty support')
    counts = {}
    for label in b.ARMS:
        one = arm(k, src, s, x, label, ref)
        two = arm(k, src, st, y, label, ref)
        same(one, two, name + '.' + label)
        worst = max(worst, one['gap'])
        counts[label] = len(one['accepted'])
    print(name, 'anchors', s.anchors, 'raw/legal', sum(x['raw']), sum(x['legal']),
          'joint d', [a.info['d'] if a else None for a in x['pool']['joint']],
          'retint', [a.get('id') for a in x['tint']], 'births', counts, 'max_error', worst)


if __name__ == '__main__':
    for fixture in scenes():
        verify(*fixture)
