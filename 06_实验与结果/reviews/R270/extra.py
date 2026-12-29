"""R270 supplemental checks, restricted to R267's high-group bounding rectangle."""
from check import (HERE, POSE, R267, Path, np, json, sys, need, median, load, digest,
                   write, groups, project, corner_bound, windows, correlate)


def verify_pose(source, target, seed):
    sys.path.insert(0, str(HERE.parent/'R264'))
    import camera as ref
    poses = load(POSE)
    pose = np.array(poses['B']['30']['transform'])
    x, y, d, masks = groups(seed)
    u, v, da, za = project(x, y, d, source, target, pose)
    k, b = source['K'], source['baseline_m'].item()
    need(np.array_equal(k, target['K']) and b == target['baseline_m'], 'K, b')
    src = ref.camera_from_a(poses, 'B', 'L', '30', b)
    points = ref.unproject(np.column_stack([x, y]), k[0, 0]*b/d, k)
    errors = {}
    for side, dest in [('L', u), ('R', u-da)]:
        dst = ref.camera_from_a(poses, 'A', side, '30', b)
        uv, z = ref.project(points, ref.relative(src, dst), k)
        need(np.array_equal(z > 0, za > 0), 'sign')
        ok = (z > 0) & (dest >= 0) & (dest < target['left'].shape[1]) & (v >= 0)
        ok &= v < target['left'].shape[0]
        errors[side+'_z_m'] = float(abs(z-za).max())
        errors[side+'_in_frame_px'] = float(abs(uv[ok]-np.column_stack([dest, v])[ok]).max())
    need(max(errors.values()) < 1.e-8, 'R264')
    extra = dict(corner_z_m=corner_bound(source, target, pose),
                 local_right_u_px=[float(f((u-da)[masks['local']])) for f in (min, max)],
                 fx_px=k[0, 0], baseline_m=b, r264_max_abs=errors)
    return extra


def search(cam, x, y, ds, reverse):
    left, right = 'left', 'right'
    if reverse:
        left, right = right, left
    fixed = windows(cam[left], cam['valid_'+left], x, y)
    scores = np.empty((len(x), len(ds)))
    for i in range(0, len(x), 32):
        section = slice(i, i+32)
        u = x[section, None]+(ds if reverse else -ds)
        v = np.broadcast_to(y[section, None], u.shape)
        candidates = windows(cam[right], cam['valid_'+right], u.ravel(), v.ravel())
        scores[section] = np.einsum('ij,ikj->ik', fixed[section], candidates.reshape(*u.shape, -1))
    return scores


def peak(mean, valid):
    ok = valid & np.isfinite(mean)
    return ok.any(1), np.where(ok, mean, -np.inf).argmax(1)


def summarize(masks, a, b, ds, d, reverse, results):
    mean = (a+b)/2
    offset = ds-d[:, None]
    exists, near = peak(mean, abs(offset) <= 3)
    ii = np.arange(len(d))
    for gap in (8, 32):
        found, far = peak(mean, abs(offset) > gap)
        gain = mean[ii, near]-mean[ii, far]
        gain_a = a[ii, near]-a[ii, far]
        gain_b = b[ii, near]-b[ii, far]
        for key, mask in masks.items():
            keep = mask & found & exists
            won = keep & (gain > 0)
            fail = keep & (gain < 0)
            results.append(dict(direction='RL' if reverse else 'LR', group=key, gap_px=gap,
                                n=mask.sum(), compared=keep.sum(), near=median(mean[ii, near][keep]),
                                alt=median(mean[ii, far][keep]), margin=median(gain[keep]),
                                wins=won.sum(), ties=(keep & (gain == 0)).sum(),
                                wins_both=(keep & (gain_a > 0) & (gain_b > 0)).sum(),
                                loses_both=(keep & (gain_a < 0) & (gain_b < 0)).sum(),
                                alt_farther_wins=(fail & (ds[far] < d)).sum(),
                                alt_nearer_wins=(fail & (ds[far] > d)).sum()))
    return exists & found & (gain > 0), exists & found


def cross(cam, x, y, d, s):
    vals = correlate(cam, np.isfinite(s), x, y, dict(original=d, proposal=s))
    return vals['original']-vals['proposal']


def extra(src, out):
    locked = load(R267/'freeze.json')
    records = load(HERE.parents[1]/'records'/'E044'/'predictions.json')
    need(digest(HERE.parents[1]/'records'/'E044'/'predictions.json') == locked['inputs'], 'inputs')
    def get(pair):
        path = src/'inputs'/(pair+'.npz')
        need(digest(path) == records['views'][pair]['input_sha256'], pair)
        with np.load(path) as arc:
            return dict(arc)
    seedfile = out/'B_270_seed.npz'
    need(digest(seedfile) == locked['files'][seedfile.name], 'B_270 seed')
    seed = np.load(seedfile)['seed']
    source, target = get('B_270'), get('B_30')
    geom = verify_pose(source, get('A_270'), seed)
    x, y, d, masks = groups(seed)
    local = masks['high'] | masks['local']
    masks = {k: v[local] for k, v in masks.items() if k != 'other'}
    x, y, d = x[local], y[local], d[local]
    orig = src/'predictions'/'B_30.npz'
    need(digest(orig) == records['views']['B_30']['sgbm_sha256'], 'B30 S')
    s = np.load(orig)['disparity_px'][y, x].astype(float)
    masks.update(high_missing=masks['high'] & ~np.isfinite(s),
                 high_far=masks['high'] & (s < d-32),
                 local_near=masks['local'] & (s > d+32))
    results, counts = [], []
    ds = np.arange(64, 368)
    positive = np.ones(len(d), bool)
    measured = positive.copy()
    for reverse in (False, True):
        u = np.floor(x-d+.5).astype(int) if reverse else x
        a, b = [search(cam, u, y, ds, reverse) for cam in (source, target)]
        won, ok = summarize(masks, a, b, ds, d, reverse, results)
        positive &= won
        measured &= ok
    write(out/'search.csv', results)
    a, b = [cross(cam, x, y, d, s) for cam in (source, target)]
    for key, mask in masks.items():
        use = mask & np.isfinite(a+b)
        counts.append(dict(group=key, n=mask.sum(), joint32_n=(measured & mask).sum(),
                           joint32_wins=(positive & mask).sum(), paired=use.sum(),
                           median_270_gain=median(a[use]), median_30_gain=median(b[use]),
                           orig_both=(use & (a > 0) & (b > 0)).sum(),
                           proposal_both=(use & (a < 0) & (b < 0)).sum(),
                           split=(use & (a*b < 0)).sum(), tie=(use & (a*b == 0)).sum()))
    write(out/'cross.csv', counts)
    files = [out/(base+'.csv') for base in ('coverage', 'matches', 'photo', 'search', 'cross')]
    files += [out/(pair+'_seed.npz') for pair in ('A_270', 'B_270', 'B_30')]
    files += [POSE, HERE/'check.py', HERE/'extra.py', HERE.parent/'R264'/'camera.py']
    geom.update(sha256={p.name: digest(p) for p in files})
    (out/'lock.json').write_text(json.dumps(geom, indent=2, sort_keys=True)+'\n',
                                 encoding='utf8', newline='\n')


if __name__ == '__main__':
    extra(*map(Path, sys.argv[1:]))
