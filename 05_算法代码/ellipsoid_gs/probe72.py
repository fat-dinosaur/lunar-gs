"""E072. 仅凭已封存的观测与左眼重载帧计算干预响应，不读参考。"""
import numpy as np

ARMS = ('D', 'G', 'P', 'M', 'R')
SIGNS = {'D': 0, 'G': 0, 'P': 1, 'M': -1, 'R': 0}
A = .75
BLOCK = 16
PERCENTILES = [5, 25, 50, 75, 95]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def blocks(mask):
    h, w = mask.shape
    n, m = h//BLOCK, w//BLOCK
    return mask[:n*BLOCK, :m*BLOCK].reshape(n, BLOCK, m, BLOCK).sum((1, 3))


def design(good, gate):
    """完整块、行主序、严格大于半权重，至少 128 个合格像素。"""
    require(good.dtype == bool and good.shape == gate.shape and np.isfinite(gate).all()
            and ((gate >= 0) & (gate <= 1)).all() and not gate[~good].any(), 'gate')
    high = good & (gate > .5)
    counts = blocks(high)
    candidates = np.flatnonzero(counts >= BLOCK**2//2)
    picked = np.random.Generator(np.random.PCG64(72)).permutation(candidates)[:len(candidates)//10]
    selected = np.zeros(counts.shape, bool)
    selected.flat[picked] = True
    patch = selected.repeat(BLOCK, axis=0).repeat(BLOCK, axis=1)
    mask = np.zeros_like(good)
    mask[:patch.shape[0], :patch.shape[1]] = patch
    use = high & mask
    require(use.sum() == counts.flat[picked].sum() > 0, 'empty injection')
    return counts, candidates, picked, use


def valid(z, alpha):
    return np.isfinite(z) & (z > 0) & np.isfinite(alpha) & (alpha > 0) & (alpha <= 1)


def fuse(z, alpha, gate, x, fb):
    """F 延续 E070，在固定 D 上按米制轴深作凸组合。"""
    k = valid(z, alpha) & (gate > 0)
    require((x[k] > 0).all(), 'invalid F prior')
    out = z.astype(float)
    w = gate[k].astype(float)
    out[k] = (1-w)*out[k] + w*(fb/x[k].astype(float))
    return out


def quant(x):
    require(np.isfinite(x).all(), 'invalid quantile')
    if not x.size:
        return None
    return np.percentile(x, PERCENTILES, method='linear').tolist()


def contrasts(d, ids, x):
    g, p, m, r = [d[k][ids] for k in ('G', 'P', 'M', 'R')]
    return dict(P_raw=quant(p-x), M_raw=quant(m-x), G_raw=quant(g-x), R_raw=quant(r-x),
                P_G=quant(p-g), G_M=quant(g-m), R_G=quant(r-g), abs_R_G=quant(abs(r-g)),
                abs_P_G=quant(abs(p-g)), abs_G_M=quant(abs(g-m)), response=quant((p-m)/(2*A)))


def report(run, fb):
    with np.load(run/'weights.npz', allow_pickle=False) as a:
        raw, good, gate, hit, stereo = [a[k] for k in ('raw','good','gate','hit','stereo')]
        require(np.array_equal(raw, np.where(good, stereo, 0)) and np.all(raw[good] > A), 'prior')
        counts, candidate, picked, check = design(good, gate)
        require(np.array_equal(hit, check), 'selection')
        for key in ('P', 'M'):
            require(np.array_equal(a[key], raw+SIGNS[key]*A*hit), 'wrong intervention')
    d, masks, halves = {}, {}, {}
    for key in ARMS:
        with np.load(run/key/'final_view.npz', allow_pickle=False) as a:
            z, alpha = a['z'].astype(float), a['alpha']
        masks[key] = valid(z, alpha)
        halves[key] = masks[key] & (alpha >= .5)
        d[key] = np.divide(fb, z, out=np.zeros_like(z), where=masks[key])
        if key == 'D':
            dz, da = z, alpha
    for key, sign in (('F', 0), ('FP', 1), ('FM', -1)):
        with np.load(run/(key+'.npz'), allow_pickle=False) as a:
            z = a['z']
            expected = fuse(dz, da, gate, raw + sign*A*hit, fb)
            require(np.array_equal(da, a['alpha']) and np.array_equal(z, expected), 'F depth')
            d[key] = np.divide(fb, z, out=np.zeros_like(z), where=masks['D'])
    for k in ('FP', 'FM'):
        require(np.array_equal(d[k][~hit], d['F'][~hit]), 'F spillover')

    def sample(flags):
        common = np.logical_and.reduce(list(flags.values()))
        ids = hit & common
        r = contrasts(d, ids, raw[ids])
        x, w, u = raw[ids].astype(float), gate[ids].astype(float), d['D'][ids]
        f, p, m = (d[key][ids] for key in ('F', 'FP', 'FM'))
        center = (p-m)/(2*A)
        b = w*u+(1-w)*x
        exact = w*u*u/(b*b-((1-w)*A)**2)
        err = float(np.max(abs(center-exact), initial=0))
        require(err < 1.e-8 and (p-f <= f-m+1.e-9).all(), 'finite difference')
        r.update(n=int(ids.sum()), valid_per_arm={k:int((hit & v).sum()) for k,v in flags.items()},
                 F_response=quant(center), F_plus=quant(p-f), F_minus=quant(f-m),
                 F_identity_error=err, weight=quant(w))
        # 无偏置地址，含全部原来有解处；另列同门槛未注入处。
        for group, use in [('untreated', good), ('high_untreated', gate > .5)]:
            keep = common & use & ~hit
            r[group] = dict(n=int(keep.sum()), **contrasts(d, keep, raw[keep]))
        keep = common & ~hit
        g, p, m, ref = (d[key][keep] for key in ('G', 'P', 'M', 'R'))
        r['all_untreated'] = dict(n=int(keep.sum()), P_G=quant(p-g), G_M=quant(g-m),
                                  R_G=quant(ref-g), abs_P_G=quant(abs(p-g)),
                                  abs_R_G=quant(abs(ref-g)), response=quant((p-m)/(2*A)))
        return r, blocks(ids)

    pos, npos = sample(masks)
    half, nhalf = sample(halves)
    return dict(block=BLOCK, delta=A, percentiles=PERCENTILES, shape=list(raw.shape),
                full_blocks=counts.size, good=int(good.sum()), high=int((gate > .5).sum()),
                candidates=len(candidate), candidate_pixels=int(counts.flat[candidate].sum()),
                candidate_counts=counts.flat[candidate].tolist(), selected=len(picked),
                injected=int(hit.sum()), positive=pos, half=half,
                # 候选序号从零起，按随机抽取次序。无逐点观测。
                per_block=np.column_stack((np.searchsorted(candidate,picked), counts.flat[picked],
                                           npos.flat[picked], nhalf.flat[picked])).tolist())


def decide(checks):
    """仅由公开汇总复核分母、门限与预言，阈值适用于主口径。"""
    a = checks
    require(a['percentiles'] == PERCENTILES and a['delta'] == A and a['block'] == BLOCK, 'design')
    counts, pairs = a['candidate_counts'], a['per_block']
    require(len(counts) == a['candidates'] and len(pairs) == len(counts)//10 == a['selected']
            and all(128 <= n <= 256 for n in counts) and sum(counts) == a['candidate_pixels']
            and sum(p[1] for p in pairs) == a['injected'] > 0, 'denominators')
    order = np.random.Generator(np.random.PCG64(72)).permutation(len(counts))[:len(pairs)]
    require(np.array_equal(order, [p[0] for p in pairs]) and
            all(0 <= h <= n <= size == counts[i] for i,size,n,h in pairs), 'block closure')
    answer = {}
    for key, col in [('positive',2), ('half',3)]:
        r = a[key]
        n = r['n']
        require(n == sum(p[col] for p in pairs) and
                all(n <= j <= a['injected'] for j in r['valid_per_arm'].values()), 'validity')
        passed = n*100 >= 99*a['injected']
        status, response = 'insufficient', None
        if passed:
            offset = r['P_raw'][2]
            status = 'supported' if offset >= .45 else 'refuted' if offset <= .20 else 'between'
            response = (r['response'][2] >= .6 and r['P_G'][2] >= .30 and
                        r['G_M'][2] >= .30 and r['abs_R_G'][2] < .10)
        answer[key] = dict(n=n, eligible=passed, prediction=status, following=response,
                           medians={k:(r[k][2] if n else None) for k in
                                    ('P_raw','G_raw','M_raw','R_raw','P_G','G_M','R_G',
                                     'abs_R_G','response','F_response','weight')})
    return answer
