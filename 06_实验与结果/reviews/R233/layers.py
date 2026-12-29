"""Post-hoc layer conflict checks for B, without changing any prediction or reference."""
from audit import (GROUPS, H, HERE, REC, W, argparse, arrays, checked, count, cv,
                   extremum, json, largest, load, nearest, np, Path, require)


def cross_station(polar, k, pose="pooled", unpooled=False):
    """Existing nearest left returns at A, transferred using the frozen photo pose."""
    transform = np.array(load(REC/'E042/poses.json')['B'][pose]['transform'])
    z, = arrays(checked(polar/'eval/A.npz', load(REC/'E042/scores.json')['A']['reference_sha256']),
                'depth_m')
    y, x = np.nonzero(np.isfinite(z))
    rays = np.linalg.solve(k, np.vstack((x, y, np.ones(len(x)))))
    m = transform[:3, :3] @ (rays * z[y, x]) + transform[:3, 3:4]
    proj = k @ m
    x, y = nearest(proj[:2] / m[2])
    ok = (m[2] > 0) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    result = np.full((H, W), np.inf)
    np.minimum.at(result, (y[ok], x[ok]), m[2, ok])
    # cv.erode can convert +infinity to DBL_MAX. Use occupancy separately.
    has = extremum(np.isfinite(result).astype('uint8'), 1, True) > 0
    pooled = np.where(has, extremum(result, 1), np.nan)
    if unpooled:
        return pooled, np.where(np.isfinite(result), result, np.nan)
    return pooled


def contrast(im, x, y):
    dx, dy = np.meshgrid(np.arange(-4, 5), np.arange(-4, 5))
    xp = (x[:, None] + dx.ravel()).astype('float32')
    yp = (y[:, None] + dy.ravel()).astype('float32')
    require(xp.min() >= 0 and xp.max() < W-1 and yp.min() >= 0 and yp.max() < H-1,
            'patch exceeds image')
    a = cv.remap(im, xp, yp, cv.INTER_LINEAR).astype('float64')
    a -= a.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(a, axis=1)
    return a / np.maximum(scale[:, None], 1e-12), scale / 9


def correlations(left, right, y, x, d, scan):
    def gray(dn):
        return np.rint(255 * np.sqrt(dn.astype('float32') / 4095))

    left, right = gray(left), gray(right)
    out = []
    for start in range(0, len(y), 8000):
        s = slice(start, start+8000)
        a, std = contrast(left, x[s], y[s])
        valid = std >= 4
        values, quality = [], []
        for shift in (d[s], scan[s], d[s] - 6, d[s] + 6):
            b, sd = contrast(right, x[s] - shift, y[s])
            values.append(np.einsum('ij,ij->i', a, b))
            quality.append(sd > 0)
        pred, ref, minus, plus = values
        usable = valid & quality[0] & quality[1]
        strong = usable & quality[2] & quality[3] & (pred >= .90) & (pred >= ref + .30)
        strong &= pred >= np.maximum(minus, plus) + .08
        contrary = usable & (ref >= .90) & (ref >= pred + .30)
        out.append(np.column_stack((usable, strong, contrary)))
    return np.vstack(out).T


def in_light(polar, init, key, q, scan_z, scan_d):
    lock = load(REC/'E044/predictions.json')['views'][key]
    name = key + '.npz'
    raw = checked(polar/'run/predictions'/name, lock['sgbm_sha256'])
    photo = checked(init/'predictions'/name, lock['prediction_sha256'])
    cam = checked(polar/'run/inputs'/name, lock['input_sha256'])
    dl, zl = arrays(raw, 'disparity_px', 'depth_m')
    zp, = arrays(photo, 'depth_m')
    left, right, k = arrays(cam, 'left', 'right', 'K')
    y, x = np.nonzero(q)
    a, b, d = zl[q].astype(float), zp[q].astype(float), dl[q].astype(float)
    code = 2 * (abs(a - scan_z) > 1) + (abs(b - scan_z) > 1)
    ok = np.isfinite(a)
    flags = np.zeros((3, len(x)), bool)
    flags[:, ok] = correlations(left, right, y[ok], x[ok], d[ok], scan_d[ok])
    return a, b, d, code, flags, k


def run(polar, init):
    frozen = checked(polar/'eval/B.npz', load(REC/'E042/scores.json')['B']['reference_sha256'])
    z, d, q = arrays(frozen, 'depth_m', 'disparity_px', 'q')
    minimum = float(np.nanmin(z))
    z, d = z[q], d[q]
    views = {key: in_light(polar, init, key, q, z, d) for key in ('B_30', 'B_270')}
    aa, bb = views.values()
    cross = cross_station(polar, aa[-1])[q]
    common = np.isfinite(aa[0]) & np.isfinite(bb[0])
    near = common & (abs(aa[2] - bb[2]) <= 1.5) & (aa[0] < z - 1) & (bb[0] < z - 1)
    under = (aa[0] < minimum - .1) & (bb[0] < minimum - .1)
    both = aa[4] & bb[4]
    supported = near & both[1]
    out = dict(minimum_B_m=minimum, joint_S=count(common),
               near_both=count(near), strong_both=count(supported),
               strong_both_below=count(supported & under))
    for key, (a, b, disp, code, flags, k) in views.items():
        stats = {}
        for idx, name in enumerate(GROUPS):
            group = np.isfinite(a) & (code == idx)
            n = count(group)
            require(n == load(HERE/'summary.json')['B']['views'][key]['groups'][name]['n'],
                    'group mismatch')
            tests = dict(sgbm_below=a < minimum - .1, photo_below=b < minimum - .1,
                         A_hits=np.isfinite(cross), A_nearer=cross < z - 1,
                         A_agrees_sgbm=abs(a - cross) <= .1,
                         A_agrees_photo=abs(b - cross) <= .1,
                         usable=flags[0], strong=flags[1], contrary=flags[2],
                         joint=common, near_both=near, usable_both=both[0],
                         strong_both=supported, strong_both_below=supported & under,
                         contrary_both=both[2])
            row = dict(n=n, **{k: count(group & v) for k, v in tests.items()})
            for label in ('near_both', 'strong_both', 'strong_both_below'):
                row[label+'_largest'] = largest(tests[label] & group, q)
            stats[name] = row
        out[key] = stats
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('polar', type=Path)
    parser.add_argument('init', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = run(args.polar, args.init)
    dest = HERE/'layers.json'
    if args.write:
        with dest.open('x', encoding='utf8', newline='\n') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
    else:
        require(result == load(dest), 'aggregate replay mismatch')
        print('Reproduced all layer checks')
