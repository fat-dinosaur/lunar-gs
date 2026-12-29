"""R267. Image-only computation on fixed disclosed rectangles. No reference path."""
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2] / '05_算法代码' / 'polar_init'
sys.path.insert(0, str(CODE))
import predict as e
from archive import SOURCE, load, signature, write_json

BOXES = HERE.parent/'R261'/'blocks.csv'
INPUTS = SOURCE/'predictions.json'
with BOXES.open(encoding='utf8') as stream:
    BOX = list(csv.DictReader(stream))


def need(test, tag):
    if not test:
        raise ValueError(tag)


def signed(path, sha):
    need(signature(path) == sha, path.name)
    return np.load(path)


def replay(run, pair, out):
    """Use E044 for filtering, verify published digest before independent analysis."""
    name = pair+'.npz'
    info = load(INPUTS)['views'][pair]
    with (signed(run/'inputs'/name, info['input_sha256']) as cam,
          signed(run/'predictions'/name, info['sgbm_sha256']) as original):
        d = original['disparity_px']
        left, right = e.gray8(cam['left']), e.gray8(cam['right'])
        vl, vr = cam['valid_left'], cam['valid_right']
        fb = cam['K'][0, 0]*cam['baseline_m'].item()
    rev = e.sgbm(*map(np.fliplr, [right, left, vr, vl]), fb)[0]
    xr = e.right_col(d)
    lr = abs(np.fliplr(rev)[np.arange(len(d))[:, None], xr.clip(0, d.shape[1]-1)]-d) <= 1.5
    border = np.isfinite(d) & (d.shape[1]-1-xr < 368)
    seed = e.peaks(left, right, vl, vr, d, e.support(d) & (lr | border), border)
    p, radius, guard, back = e.surface(d, seed, vr)
    np.savez(out/name, disparity_px=p, depth_m=fb/p, anchor=np.isfinite(seed),
             radius_px=radius, reverse_border=border, protected=guard, fallback=back)
    need(signature(out/name) == info['prediction_sha256'], pair+' replay')
    np.savez(out/(pair+'_seed.npz'), seed=seed)
    return fb, d, vr, seed, p, radius, guard, back


def batches(seed, x, y, radius):
    """Sort the shared union by disparity, then apply individual square masks."""
    for r in np.unique(radius.astype(int)):
        group = np.flatnonzero(radius == r)
        for start in range(0, len(group), 32):
            ii = group[start:start+32]
            u, v = x[ii], y[ii]
            x0, y0 = max(0, u.min()-r), max(0, v.min()-r)
            ay, ax = np.nonzero(np.isfinite(seed[y0:v.max()+r+1, x0:u.max()+r+1]))
            ax += x0
            ay += y0
            idx = np.argsort(seed[ay, ax], kind='stable')
            ax, ay = ax[idx], ay[idx]
            z = seed[ay, ax].astype(float)
            use = (abs(u[:, None]-ax) <= r) & (abs(v[:, None]-ay) <= r)
            n = use.sum(1)
            need((n >= 8).all() and (r == 972 or (n >= .03*(2*r+1)**2).all()), 'support')
            moments = np.column_stack([ax, ay, ax*ax, ay*ay, ax*ay, z, ax*z, ay*z])
            mx, my, xx, yy, xy, mean, xz, yz = ((use @ moments)/n[:, None]).T
            cov = np.empty((len(ii), 2, 2))
            cov[:, 0, 0], cov[:, 1, 1] = xx-mx*mx, yy-my*my
            cov[:, 0, 1] = cov[:, 1, 0] = xy-mx*my
            lo, hi = np.linalg.eigvalsh(cov).T
            reg = .01*r*r
            rhs = np.column_stack([u-mx, v-my])
            bx, by = np.linalg.solve(cov+reg*np.eye(2), rhs[..., None])[..., 0].T
            alpha = ((1-bx*mx-by*my)[:, None] + bx[:, None]*ax + by[:, None]*ay)
            alpha *= use
            alpha /= n[:, None]
            raw = alpha @ z
            alt = mean + bx*(xz-mx*mean) + by*(yz-my*mean)
            err = abs(raw-alt)
            sumerr = abs(alpha.sum(1)-1)
            need(err.max() < 1e-8 and sumerr.max() < 1e-10, 'kernel')
            features = dict(n=n, mean=mean, lo=lo/r**2, hi=hi/r**2,
                            cond=(hi+reg)/(lo+reg), raw=raw, err=err, sumerr=sumerr,
                            bx=bx, by=by, mx=mx, my=my)
            yield ii, r, ax, ay, z, use, alpha, features


def quantiles(mask, z, n):
    count = mask.cumsum(axis=1, dtype=np.int32)
    for p in (0, .01, .99, 1):
        loc = p*(n-1)
        a, b = np.floor(loc), np.ceil(loc)
        left = z[np.argmax(count > a[:, None], axis=1)]
        right = z[np.argmax(count > b[:, None], axis=1)]
        yield left+(right-left)*(loc-a)


def measure(seed, vr, d, radius, p, x, y):
    result = dict(x=x, y=y, r=radius, s=d[y, x], p=p[y, x])
    for ii, r, ax, ay, z, use, alpha, f in batches(seed, x, y, radius):
        n, raw, mean = f['n'], f['raw'], f['mean']
        neg = np.maximum(-alpha, 0)
        mass = neg.sum(1)
        neg_z = neg @ z
        positive = (raw+neg_z)/(1+mass)
        lower, a, b, upper = quantiles(use, z, n)
        trimmed = np.clip(z, a[:, None], b[:, None])
        winsor = np.einsum('ij,ij->i', alpha, trimmed)
        center = np.einsum('ij,ij->i', use, trimmed)/n
        f.update(neg=mass, neg_z=neg_z, pos_z=positive, dmin=lower, dmax=upper,
                 l1=abs(alpha).sum(1), max_abs=abs(alpha).max(1),
                 ess=1/np.einsum('ij,ij->i', alpha, alpha),
                 outside=(raw < lower) | (raw > upper))
        for key, value, origin in [('replay', raw, mean), ('flat', mean, mean),
                                   ('pos', positive, mean), ('win', winsor, center)]:
            move = value-origin
            candidate = origin+move.clip(-.35*r, .35*r)
            pred = candidate.clip(64, 367).astype('float32')
            xr = np.floor(x[ii].astype('float32')-pred+.5).astype(int)
            ok = (xr >= 0) & (xr < vr.shape[1]) & vr[y[ii], xr.clip(0, vr.shape[1]-1)]
            f[key] = np.where(ok, pred, d[y[ii], x[ii]])
            f[key+'_back'] = ~ok
            f[key+'_limit'] = (abs(move) > .35*r) | (candidate < 64) | (candidate > 367)
        for k, v in f.items():
            if k not in result:
                result[k] = np.empty(len(x), dtype=v.dtype)
            result[k][ii] = v
    need(not result['replay_back'].any(), 'right grid')
    need(abs(result['p']-result['replay']).max() <= 4e-5, 'float32 replay')
    return result


def main(run, out):
    out.mkdir(parents=True, exist_ok=False)
    counts = {}
    for pair in dict.fromkeys(b['pair'] for b in BOX):
        fb, d, vr, seed, p, radius, guard, back = replay(run, pair, out)
        for i, b in enumerate(BOX, 1):
            if b['pair'] != pair:
                continue
            step = 1 if i == 4 else 4
            x0, x1, y0, y1 = map(int, (b['xmin'], b['xmax'], b['ymin'], b['ymax']))
            y, x = np.mgrid[y0:y1+1, x0:x1+1].reshape(2, -1)
            ok = ((x % step == 0) & (y % step == 0) & (radius[y, x] > 0)
                  & ~np.isfinite(seed[y, x]) & ~guard[y, x] & ~back[y, x])
            x, y = x[ok], y[ok]
            data = measure(seed, vr, d, radius[y, x], p, x, y)
            np.savez(out/f'box{i}.npz', fb=fb, **data)
            counts[str(i)] = len(x)
            print(pair, i, len(x), flush=True)
    lock = dict(files={f.name: signature(f) for f in sorted(out.glob('*.npz'))},
                boxes=signature(BOXES), counts=counts, inputs=signature(INPUTS),
                code=signature(HERE/'freeze.py'), numpy=np.__version__, opencv=e.cv.__version__)
    write_json(out/'freeze.json', lock)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
