"""Replay frozen T11 zero and M using only camera metadata and predicted fields."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize

from common import (KEYS, INIT, TOPS, LOCK, PHOTO, ARMS, verify, need, opened, frozen,
                    fit, interior, save, sha)
from render41 import load_graphdeco, Cloud, cameras, cuda
from scene41 import Pair
from order43 import bytes_field


def replay(cl, camera, mask, original):
    """Read unmodified DGR depth and weights. Inspect the forward geometry only."""
    rgb = cl.render(camera, True)
    a, az, ai = rgb.detach().unbind()
    z = (az / a.clamp_min(1.e-8)).cpu().numpy()
    w = a.cpu().numpy()
    harmonic = (a / ai.clamp_min(1.e-8)).cpu().numpy()
    if original is not None:
        for expected, actual in zip(original, (z, w), strict=True):
            need(expected.shape == actual.shape and expected.dtype == actual.dtype and
                 expected.tobytes() == actual.tobytes(), 'original output changed')
    # Same verified buffer layout as order43.inspect. No reverse or backward call.
    geom = rgb.grad_fn.saved_tensors[-3]
    n = len(cl.x)
    xy, conic = bytes_field(geom, [(4*n, None), (3*n, None), (4*n, None),
                                   (8*n, torch.float32), (24*n, None),
                                   (16*n, torch.float32)])
    v, u = np.nonzero(mask)
    dx, dy = (xy.reshape(-1, 2).astype(float).T - (u, v))
    a, b, c, opacity = conic.reshape(-1, 4).astype(float).T
    det = a*c-b*b
    need((a > 0).all() and (det > 0).all() and
         ((opacity >= 0) & (opacity <= 1)).all(), 'conic')
    # alpha >= 1/255 implies Mahalanobis distance^2 <= 2 log(255) < 12.
    cond_bound = (a+c)**2 / det
    need(cond_bound.max() < 100 and np.maximum(abs(dx), abs(dy)).max() < .01, 'chart')
    bound = np.maximum(np.sqrt(12*c/det) + abs(dx), np.sqrt(12*a/det) + abs(dy))
    return z, w, harmonic, float(bound.max()), float(cond_bound.max())


@torch.no_grad()
def contributions(cl, camera, mask, use, radius):
    """Indicator colors separate kernels by lattice residue, using the production renderer."""
    r = int(np.floor(radius))
    side = 2*r + 1
    v, u = np.nonzero(mask)
    phase = torch.as_tensor(u % side + side*(v % side), device='cuda')[:, None]
    opts = dict(means3D=cl.x, means2D=torch.zeros_like(cl.x), opacities=cl.a.sigmoid(),
                scales=cl.s.exp(), rotations=normalize(cl.q, dim=1))
    target = torch.as_tensor(np.flatnonzero(use), device='cuda')

    def paint(rgb):
        im = camera(**opts, colors_precomp=rgb.contiguous())[0]
        return im.reshape(3, -1).index_select(1, target)

    # A deterministic, geometry-independent test color for checking kernel identities.
    token = (((u*3457 + v*2017 + 487*u*v) % 8191)/8192).astype('f')
    color = paint(cuda(token[:, None]).expand(-1, 3))[0].cpu().numpy()
    layers = []
    codes = torch.arange(3, device='cuda')
    for j in range(0, side**2, 3):
        layers.append(paint((phase == j+codes).float()))
    field = torch.cat(layers, dim=0)[:side**2]
    del layers
    p, j = field.nonzero(as_tuple=True)
    weight = field[p, j].cpu().numpy().astype(float)
    p, j = p.cpu().numpy().astype('i'), j.cpu().numpy().astype('i')
    # j indexes a query and i indexes the corresponding contributing kernel.
    y, x = [a.astype('i') for a in np.nonzero(use)]
    dx = (x[j] - p % side + r) % side - r
    dy = (y[j] - p // side + r) % side - r
    col, row = x[j]-dx, y[j]-dy
    need(np.all((row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])),
         'out of bounds')
    lookup = np.full(mask.shape, -1, dtype='i')
    lookup[mask] = np.arange(len(v))
    i = lookup[row, col]
    need((i >= 0).all() and (weight > 0).all(), 'invalid assignment')
    err = abs(np.bincount(j, weight*token[i], len(x)) - color)
    need(err.max() < 3.e-6, 'color reconstruction')
    return i, j, dx, dy, weight, float(err.max())


def safe(d, pred):
    bad = (pred <= 0) | ~np.isfinite(pred)
    return np.where(bad, d, pred), bad


def forecast(cl, camera, mask, fb, original=None, exact_fixture=None):
    depth, weight, harmonic, radius, cond = replay(cl, camera, mask, original)
    use = interior(mask)
    keep = use[mask]
    ctr = cl.x.detach().cpu().numpy()[:, 2].astype(float)
    d = fb / ctr if exact_fixture is None else exact_fixture
    gx, gy, flat, local, sing, invalid = fit(mask, d)
    i, j, dx, dy, wt, color_err = contributions(cl, camera, mask, use, radius)
    n = int(use.sum())

    def total(val):
        return np.bincount(j, val, n)

    def count(test):
        counts = np.bincount(j[test], minlength=n)
        need(counts.max() < 65536, 'count range')
        return counts.astype('u2')

    sw = total(wt)
    covered = weight[use] >= .1
    nz = sw > 0
    need(nz[covered].all() and np.array_equal(nz, weight[use] > 0), 'support')
    den = np.where(nz, sw, 1.)
    mz = total(wt * ctr[i]) / den
    var = total(wt * (ctr[i] - mz[j])**2) / den
    md = total(wt * d[i]) / den
    ext, neg = safe(d[i], d[i] + gx[i]*dx + gy[i]*dy)
    mp = total(wt * ext) / den
    mean_d, bad_d = safe(d[keep], md)
    mean_p, bad_p = safe(d[keep], mp)
    z_old = depth[use].astype(float)
    z_dis = np.where(bad_d, z_old, fb / mean_d)
    z_tan = np.where(bad_p, z_old, fb / mean_p)
    ew = float(abs(sw-weight[use]).max())
    ez = float(abs(mz[covered]/z_old[covered]-1).max())
    ed = float(abs(z_dis[covered]/harmonic[use][covered]-1).max())
    need(ew < 3.e-6 and ez < 3.e-6 and ed < 3.e-6, 'moment reconstruction')
    flags = dict(flat=count(flat[i]), nonpositive=count(neg), local_singular=sing[keep],
                 local_invalid=invalid[keep], mean_bad=bad_d, plane_bad=bad_p)
    prediction = dict(depth=z_old, disparity=z_dis, plane=z_tan, local=fb/local[keep],
                      conflict=var > .25**2, auditable=covered, **flags)
    diag = dict(kernels=len(d), n=n, terms=len(i), flat_kernels=int(flat.sum()),
                weight_error=ew, depth_relative=ez, disparity_relative=ed, color_error=color_err,
                radius=radius, condition_bound=cond, uncovered=int((~covered).sum()),
                **{k: int(v.sum()) for k, v in flags.items()})
    return prediction, diag


def cloud(k, mask, start, raw):
    y, x = np.nonzero(mask)
    xyz = cuda(k.xyz(x, y, k.fx*k.base/start.astype(float)))
    need(np.array_equal(xyz[:, 2].cpu().numpy(), raw), 'raw reconstruction')
    return Cloud(xyz, torch.full_like(xyz[:, 0], .5), xyz[:, 2] / k.fx)


def fixture(gs):
    k = Pair(1936, 96, 2073., 2073., 966.3, 47.5, .302)
    fb = k.fx*k.base
    u, v = k.grid()
    mask = (3*u + 2*v) % 17 != 0
    d = (128 + (u-968)/16 + (v-48)/8)[mask]
    cl = cloud(k, mask, d, (fb/d).astype('f'))
    p, checks = forecast(cl, cameras(k, gs)[0], mask, fb, exact_fixture=d)
    good = interior(mask)[mask]
    for key in ('plane', 'local', 'depth', 'disparity'):
        checks[key + '_max_error_m'] = float(abs(p[key] - fb/d[good]).max())
    need(not checks['flat_kernels'] and not checks['nonpositive'] and
         checks['plane_max_error_m'] < 1e-10 and checks['local_max_error_m'] < 1e-10 and
         not checks['uncovered'], 'affine plane')
    # Exercise the explicit invalid and deficient-rank fallbacks.
    row = np.ones((1, 5), dtype=bool)
    ramp = np.arange(5.) + 1
    ax, ay, flat, pred, bad, _ = fit(row, ramp)
    need(flat.all() and bad.all() and not (ax.any() or ay.any())
         and np.array_equal(pred, ramp), 'rank fallback')
    val, invalid = safe(ramp, np.array([-1., 0., np.inf, np.nan, 7.]))
    need(invalid.sum() == 4 and val.tolist() == [1, 2, 3, 4, 7], 'invalid fallback')
    return checks


def block(src, tag, k, gs):
    with frozen(src, tag, 'init') as init:
        mask = init['mask'].astype(bool)
        cl = cloud(k, mask, init['start'], init['raw'])
        original = (init['zero'], init['weight'])
    camera = cameras(k, gs)[0]
    n = LOCK['blocks'][tag]['kernels']
    need(mask.shape == (96, 1936) and n == len(cl.x), 'block')
    out, summary = {}, {}
    for arm in ARMS:
        if arm == 'M':
            with frozen(src, tag, 'M') as m:
                cl.x = cuda(m['pos']).requires_grad_()
                cl.a, cl.s, cl.q = map(cuda, (m['logit_a'], m['log_s'], m['quat']))
                original = (m['z'], m['weight'])
        values, summary[arm] = forecast(cl, camera, mask, k.fx*k.base, original)
        out.update({arm+'_'+name: x for name, x in values.items()})
    return out, summary


def predict(pairs, src, output, smoke=False):
    digests = verify()
    gs = load_graphdeco()
    tests = fixture(gs)
    print('plane', tests, flush=True)
    if not smoke:
        output.mkdir(parents=True)
    meta = {}
    for key in KEYS:
        with opened(pairs / (key + '.npz'), PHOTO[key]['input_sha256']) as f:
            K = f['K']
            k = Pair(1936, 96, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), 47.5,
                     float(f['baseline_m']))
        for init in INIT:
            for top in TOPS:
                tag = f'{key}_{init}_{top}'
                preds, diag = block(src, tag, k, gs)
                print(tag, diag if smoke else [diag[a]['terms'] for a in ARMS], flush=True)
                if smoke:
                    break
                path = output / (tag + '.npz')
                np.savez(path, **preds)
                meta[tag] = dict(hash=sha(path), bytes=path.stat().st_size, **diag)
        if smoke:
            return
    need(set(meta) == set(LOCK['blocks']), 'incomplete')
    save(output / 'predictions.json', dict(blocks=meta, fixture=tests, source=digests,
         numpy=np.__version__, torch=torch.__version__,
         peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('predict.py E042_INPUTS E049_DIR NEW_FOLDER_OR_smoke')
    predict(*map(Path, sys.argv[1:]), smoke=sys.argv[3] == 'smoke')
