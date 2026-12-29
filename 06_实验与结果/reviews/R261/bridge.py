"""R261. Deterministic post-hoc diagnostics for five disclosed POLAR T11 components."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'R258'), str(HERE.parents[2] / '05_算法代码/polar_init')]
import audit as r
from audit import need, np, ndimage as ndi
import predict as e
from predict import cv
from scipy.spatial import ConvexHull

GEOMETRY = ['inner', 'outer_q', 'outer_scored']


def select(paths, lock):
    result = {}
    totals = np.zeros(5, dtype=int)
    for site in 'ABC':
        ref = r.reference(paths[0], site, lock[0])
        for light in (30, 270):
            pair = f'{site}_{light}'
            a = r.pair_data(pair, paths, lock, ref)
            labels, _ = r.label(a, 'four')
            totals[:2] += [labels.max(), a['gross'].sum()]
            for label, box in enumerate(ndi.find_objects(labels), 1):
                if max(s.stop-s.start for s in box[1:]) <= 100:
                    continue
                b = box[0].start
                rows, cols = np.nonzero(labels[b] == label)
                rescued = int(a['rescued'][b, rows, cols].sum())
                totals[2:] += [1, len(rows), rescued]
                result.setdefault(pair, []).append((
                    r.TOPS[b]+16, rows+r.TOPS[b]+16, cols+r.START, rescued,
                    a['grad'][b, rows, cols], a['low_grad'][b, rows, cols]))
    need(totals.tolist() == [127, 60121, 5, 34650, 33243], totals)
    return result


def replay(pair, paths, lock):
    base, photo, _ = paths
    info = lock[1][pair]
    file = pair + '.npz'
    with (r.archive(base/'run/inputs'/file, info['input_sha256']) as cam,
          r.archive(base/'run/predictions'/file, info['sgbm_sha256']) as src,
          r.archive(photo/file, info['prediction_sha256']) as published):
        d = src['disparity_px']
        l, rt = e.gray8(cam['left']), e.gray8(cam['right'])
        vl, vr = cam['valid_left'], cam['valid_right']
        fb = cam['K'][0, 0] * cam['baseline_m'].item()
        rev = e.sgbm(*map(np.fliplr, (rt, l, vr, vl)), fb)[0]
        xr = e.right_col(d)
        lr = abs(np.fliplr(rev)[np.arange(len(d))[:, None], xr.clip(0, d.shape[1]-1)] - d) <= 1.5
        border = np.isfinite(d) & (d.shape[1]-1-xr < 368)
        good = e.support(d)
        seed = e.peaks(l, rt, vl, vr, d, good & (lr | border), border)
        p, radius, guard, fallback = e.surface(d, seed, vr)
        check = dict(disparity_px=p, depth_m=fb/p, radius_px=radius, protected=guard,
                     fallback=fallback, reverse_border=border, anchor=np.isfinite(seed))
        need(set(check) == set(published.files), 'fields')
        for key, value in check.items():
            need(np.array_equal(value, published[key], equal_nan=True), (pair, key))
    return (l, rt, vl, vr), fb, seed, d, p, radius, guard, fallback, good, lr, border


def patches(images, y, x, disp, border):
    # Independent local implementation of E044 peaks, with intermediate counts.
    l, rt, vl, vr = images
    dl = np.tile(np.arange(-4, 5), 9)
    iy = y[:, None] + np.repeat(np.arange(-4, 5), 9)
    ix = x[:, None] + dl
    valid = vl[iy, ix].all(1)
    a = l[iy, ix].astype('f')
    a -= a.mean(1, keepdims=True)
    norm = np.sqrt(np.einsum('ij,ij->i', a, a))
    enough = norm >= 18
    corr = []
    for delta in (-6, -1, 0, 1, 6):
        cx = x.astype('f') - disp.astype('f') - delta
        u = np.floor(cx).astype(int)[:, None] + dl
        need(u.min() >= 0 and u.max()+1 < rt.shape[1], 'patch bounds')
        valid &= (vr[iy, u] & vr[iy, u+1]).all(1)
        # Match OpenCV bilinear interpolation of float32 using 32 phases.
        t = (np.rint(cx*32)/32 - np.floor(cx))[:, None]
        b = (1-t)*rt[iy, u] + t*rt[iy, u+1]
        b -= b.mean(1, keepdims=True)
        bn = np.sqrt(np.einsum('ij,ij->i', b, b))
        enough &= (bn >= 18) if delta == 0 else (bn > 0)
        if delta == 0:
            right_std = bn/9
        corr.append(np.einsum('ij,ij->i', a, b)/np.maximum(norm*bn, 1.e-10))
    lo, _, mid, _, hi = corr
    texture = valid & enough
    ok = texture & (mid >= np.where(border, .90, .75))
    passed = ok & (mid-np.maximum(lo, hi) >= .08)

    def median(v, m):
        return np.median(v[m]) if m.any() else None

    data = dict(valid=valid.sum(), left_med=median(norm/9, valid), right_med=median(right_std, valid),
                left_ge2=(valid & (norm >= 18)).sum(), right_ge2=(valid & (right_std >= 2)).sum(),
                texture=texture.sum(), mid_med=median(mid, texture), corr=ok.sum(), peak=passed.sum())
    return data, passed


def errors(disp, dref, zref, fb):
    valid = np.isfinite(disp) & (disp > 0)
    de = abs(disp[valid]-dref[valid])
    ze = abs(fb/disp[valid]-zref[valid])
    return dict(n=len(valid), nonpos=(~valid).sum(), mae_px=de.mean() if len(de) else None,
                le1px=(de <= 1).sum(), le2px=(de <= 2).sum(), mae_m=ze.mean() if len(ze) else None,
                le1m=(ze <= 1).sum())


def geometry(out, tag, mask, band, ref, fb, d, p):
    q, z, ds = ref
    core = ndi.binary_erosion(mask)
    rim = mask & ~core
    outer = ndi.binary_dilation(mask) & ~mask & band & q
    y, x = np.nonzero(core)
    need(len(x), 'empty core')
    origin = np.array([x.mean(), y.mean()])
    interior = np.column_stack([x, y])-origin
    for kind, train in zip(GEOMETRY+['sgbm', 'photo'],
                           [rim, outer, outer & np.isfinite(d), None, None], strict=True):
        row = dict(tag, source=kind, support=None, rank=None, outside=None)
        if train is not None:
            j, i = np.nonzero(train)
            points = np.column_stack([i, j])-origin
            coef, _, rank, _ = np.linalg.lstsq(np.column_stack([points, np.ones(len(i))]),
                                               ds[train], rcond=None)
            row.update(support=len(i), rank=rank)
            pred = np.full(len(x), np.nan)
            if rank == 3:
                eq = ConvexHull(points).equations
                row.update(outside=np.any(interior@eq[:, :2].T + eq[:, 2] > 1e-7, axis=1).sum())
                pred = interior@coef[:2] + coef[2]
        else:
            pred = (p if kind == 'photo' else d)[core].astype(float)
        row.update(errors(pred, ds[core], z[core], fb))
        out['planes'].append(row)
    return dict(inner=rim.sum(), cut=(rim & ~ndi.binary_erosion(band)).sum(),
                no_q=(rim & ~ndi.binary_erosion(q)).sum(),
                no_pred=(rim & ndi.binary_dilation(q & ~np.isfinite(d))).sum())


def boxes(a, y, x, rad):
    # Clipped square windows on the entire image, including all unscored locations.
    h, w = a.shape
    s = cv.integral(a.astype(float), sdepth=cv.CV_64F)
    i, j = np.maximum(y-rad, 0), np.maximum(x-rad, 0)
    k, m = np.minimum(y+rad+1, h), np.minimum(x+rad+1, w)
    return s[k, m] - s[i, m] - s[k, j] + s[i, j]


def moments(seed, mask, y, x, rad):
    a = np.isfinite(seed).astype(float)
    ax = np.arange(a.shape[1], dtype=float)[None, :]
    ay = np.arange(a.shape[0], dtype=float)[:, None]
    d = np.nan_to_num(seed).astype(float)
    stats = []
    for v in (a, a*ax, a*ay, a*ax**2, a*ay**2, a*ax*ay, d, d*ax, d*ay):
        full = boxes(v, y, x, rad)
        stats.append([full, full-boxes(v*mask, y, x, rad),
                      full-boxes(v, y, x, np.minimum(rad, 36)),
                      full-boxes(v, y, x, np.minimum(rad, 100))])
    return np.array(stats).transpose(1, 0, 2)


def solve(stats, y, x, rad, seed, old, vr):
    n = stats[0]
    enough = (n >= 8) & ((rad == e.RADII[-1]) | (n >= .03*(2*rad+1)**2))
    mx, my, xx, yy, xy, mean, dx, dy = stats[1:]/np.maximum(n, 1)
    xx += .01*rad**2 - mx**2
    yy += .01*rad**2 - my**2
    xy -= mx*my
    dx -= mx*mean
    dy -= my*mean
    det = xx*yy - xy*xy
    need((det[enough] > 0).all(), 'singular')
    off = ((yy*dx-xy*dy)*(x-mx) + (xx*dy-xy*dx)*(y-my))/np.where(enough, det, 1.)
    est = (mean + off.clip(-.35*rad, .35*rad)).clip(64, 367).astype(old.dtype)
    guard = enough & np.isfinite(seed) & (abs(seed-est) > 1.5)
    est[guard] = seed[guard]
    xr = np.floor(x.astype('f')-est+.5).astype(int)
    legal = (xr >= 0) & (xr < vr.shape[1]) & vr[y, xr.clip(0, vr.shape[1]-1)]
    failed = ~enough | ~legal
    est[failed] = old[failed]
    return est, enough, guard & ~failed, failed


def hull_codes(anchors, y, x, rad):
    # Collinear points between row endpoints cannot enlarge a convex hull.
    h, w = anchors.shape
    u = np.arange(w, dtype='i')
    left = np.minimum.accumulate(np.where(anchors, u, w)[:, ::-1], axis=1)[:, ::-1]
    right = np.maximum.accumulate(np.where(anchors, u, -1), axis=1)
    codes = []
    for t, (i, j, radius) in enumerate(zip(y, x, rad, strict=True)):
        v = np.arange(max(i-radius, 0), min(i+radius+1, h), dtype='i')
        lo, hi = max(j-radius, 0), min(j+radius+1, w)
        a, b = left[v, lo], right[v, hi-1]
        keep = a <= b
        points = np.column_stack((np.r_[a[keep], b[keep]], np.tile(v[keep], 2)))
        code = int(cv.pointPolygonTest(cv.convexHull(points), (int(j), int(i)), False))
        if t % 100 == 0:
            rows, cols = np.nonzero(anchors[v, lo:hi])
            all_points = np.column_stack([cols+lo, rows+v[0]])
            eq = ConvexHull(all_points).equations
            gap = (eq[:, :2] @ [j, i] + eq[:, 2]).max()
            need(code == (-1 if gap > 1.e-7 else 1 if gap < -1.e-7 else 0), 'hull test')
        codes.append(code)
    return np.array(codes)


def slope(out, tag, stats, y, x, rad, seed, pred, scan):
    mx, my, xx, yy, xy, mean, dx, dy = stats[1:]/stats[0]
    cov = np.empty((len(y), 2, 2))
    cov[:, 0, 0] = xx - mx**2 + .01*rad**2
    cov[:, 1, 1] = yy - my**2 + .01*rad**2
    cov[:, 0, 1] = cov[:, 1, 0] = xy - mx*my
    rhs = np.column_stack([dx - mx*mean, dy - my*mean])
    coeff = np.linalg.solve(cov, rhs[..., None])[..., 0]
    terms = coeff * np.column_stack([x-mx, y-my])
    check = range(0, len(y), 100)
    for k in check:
        i, j, r0 = y[k], x[k], rad[k]
        top, left = max(0, i-r0), max(0, j-r0)
        local = seed[top:i+r0+1, left:j+r0+1]
        a, b = np.nonzero(np.isfinite(local))
        coords = np.column_stack([b+left, a+top])
        vals = local[a, b].astype(float)
        centered = coords-coords.mean(0)
        beta = np.linalg.solve(centered.T@centered+np.eye(2)*len(a)*.01*r0**2,
                               centered.T@(vals-vals.mean()))
        need(len(a) == stats[0, k] and abs(vals.mean()-mean[k]) < 1e-7
             and np.allclose(beta, coeff[k], atol=1e-7, rtol=0), 'direct fit')
    off = terms.sum(1)
    fit = mean + off.clip(-.35*rad, .35*rad)
    need(np.allclose(fit.clip(64, 367), pred, atol=.001, rtol=0), 'plane')
    out['slope'].append(dict(tag, n=len(x), checked=len(check), du_avg=(x-mx).mean(),
                             dv_avg=(y-my).mean(), sx_avg=coeff[:, 0].mean(),
                             sy_avg=coeff[:, 1].mean(), uterm_avg=terms[:, 0].mean(),
                             vterm_avg=terms[:, 1].mean(), offset_clip=(abs(off) > .35*rad).sum(),
                             disp_clip=((fit < 64) | (fit > 367)).sum(),
                             mean_d=mean.mean(), pred_d=pred.astype(float).mean(),
                             scan_d=scan.mean(), nearer=(pred > scan).sum()))


def additional(out, tag, mask, anchors, band, rad, moment, pred, images, raw, old, ds, z0, fb):
    y, x = np.nonzero(mask)
    need(not anchors[mask].any() and (rad > 0).all(), 'nonempty window without central anchor')
    code = hull_codes(anchors, y, x, rad)
    cross = boxes(anchors & ~band.any(1)[:, None], y, x, rad)
    lateral = boxes(anchors & band.any(1)[:, None] & ~band, y, x, rad)
    n = moment[0, 0]
    need(np.array_equal(cross+lateral+boxes(anchors & band, y, x, rad), n), 'geometry')
    flat = (moment[0, 6]/n).clip(64., 367.).astype('f')
    xr = np.floor(x.astype('f')-flat+.5).astype(int)
    vr = images[3]
    legal = (xr >= 0) & (xr < vr.shape[1]) & vr[y, xr.clip(0, vr.shape[1]-1)]
    flat[~legal] = raw[~legal]
    for a in np.unique(rad):
        sel = rad == a
        out['hulls'].append(dict(tag, radius=a, n=sel.sum(), outside=(code[sel] < 0).sum(),
                                 edge=(code[sel] == 0).sum(), inside=(code[sel] > 0).sum(),
                                 cross=(cross[sel] > 0).sum(), cross_only=(cross[sel] == n[sel]).sum(),
                                 lateral=(lateral[sel] > 0).sum(), cross_links=int(cross[sel].sum()),
                                 lateral_links=int(lateral[sel].sum()), total_links=int(n[sel].sum()),
                                 far_links=int(moment[3, 0][sel].sum())))
    hit = abs(fb/flat.astype(float)-z0) <= 1
    out['flat'].append(dict(tag, illegal=(~legal).sum(), lost=(old & ~hit).sum(),
                            gained=(~old & hit).sum(), changed=(abs(flat-pred) > .01).sum(),
                            **errors(flat.astype(float), ds[mask], z0, fb)))


def investigate(out, pair, selection, inputs, ref):
    images, fb, seed, d, p, radius, guard, fallback, good, lr, border = inputs
    start, y, x, rescued, grad, low = selection
    tag = dict(pair=pair, first_row=start, xmin=x.min())
    q, z, ds = ref
    idx = y, x
    z0 = z[idx]
    raw = d[idx]
    pred = p[idx]
    old = abs(fb/pred.astype(float)-z0) <= 1
    need(old.sum() == rescued and ((abs(fb/raw.astype(float)-z0) > 1).all()), 'depth class')
    mask = np.zeros_like(q)
    mask[idx] = True
    band = np.zeros_like(q)
    band[start:start+64, r.START:r.END] = True
    edge = geometry(out, tag, mask, band, ref, fb, d, p)
    anchors = np.isfinite(seed)
    has_seed = anchors[idx]
    stage = good[idx] & (lr[idx] | border[idx])
    out['blocks'].append(dict(tag, xmax=x.max(), ymin=y.min(), ymax=y.max(), n=len(x),
                              rescued=rescued, grad_med=np.median(grad), low=low.sum(),
                              zmin_m=z0.min(), zmax_m=z0.max(), dmin_px=ds[idx].min(),
                              dmax_px=ds[idx].max(), good=good[idx].sum(), lr_or_edge=stage.sum(),
                              edge_bypass=(stage & ~lr[idx]).sum(), anchors=has_seed.sum(), **edge))
    for kind, disp in [('sgbm', raw), ('photo', pred), ('scan', ds[idx])]:
        b = d.shape[1]-1-np.floor(x.astype('f')-disp.astype('f')+.5) < 368
        data, passes = patches(images, y, x, disp, b)
        if kind == 'sgbm':
            need(np.array_equal(passes & stage, has_seed), 'raw peaks')
        out['light'].append(dict(tag, method=kind, border=b.sum(), **data,
                                 **errors(disp.astype(float), ds[idx], z0, fb)))
    rad = radius[idx].astype(int)
    moment = moments(seed, mask, y, x, rad)
    slope(out, tag, moment[0], y, x, rad, seed, pred, ds[idx])
    additional(out, tag, mask, anchors, band, rad, moment, pred, images, raw, old, ds, z0, fb)
    all_count = moment[0, 0]
    inside = all_count - moment[1, 0]
    same_band = boxes(anchors & band, y, x, rad) - inside
    other = all_count - inside - same_band
    need((np.minimum.reduce([inside, same_band, other]) >= 0).all(), 'partition')
    nearest = ndi.distance_transform_cdt(~anchors, metric='chessboard')[idx]
    need((nearest[rad > 0] <= rad[rad > 0]).all(), 'nearest')
    for a in np.unique(rad):
        sel = rad == a
        dist = nearest[sel]
        data = dict(tag, radius=int(a), n=sel.sum(), rescued=old[sel].sum(),
                    anchor=has_seed[sel].sum(), protected=guard[idx][sel].sum(),
                    fallback=fallback[idx][sel].sum())
        for name, counts in [('inside', inside), ('band', same_band), ('other', other)]:
            data[name+'_used'] = (counts[sel] > 0).sum()
            data[name+'_links'] = int(counts[sel].sum())
        data.update(dmin=dist.min(), dmed=np.median(dist), dmax=dist.max())
        for t in (4, 12, 36, 100):
            data['near'+str(t)] = (dist <= t).sum()
        out['windows'].append(data)
    for method, stat in zip(['replay', 'no_block', 'gt36', 'gt100'], moment, strict=True):
        here = seed[idx] if method == 'replay' else np.full_like(raw, np.nan)
        val, ok, protect, fail = solve(stat, y, x, rad, here, raw, images[3])
        change = abs(val-pred)
        saved = abs(fb/val.astype(float)-z0) <= 1
        if method == 'replay':
            need(change.max() <= .001 and np.array_equal(saved, old)
                 and np.array_equal(guard[idx], protect) and np.array_equal(fallback[idx], fail),
                 'moment replay')
        out['removal'].append(dict(tag, method=method, n=len(x), low=(~ok).sum(),
                                   illegal=(ok & fail).sum(), protect=protect.sum(),
                                   changed=(change > .01).sum(), changed_fit=((change > .01) & ~fail).sum(),
                                   max_change_px=change.max(), lost=(old & ~saved).sum(),
                                   lost_fit=(old & ~saved & ~fail).sum(), gained=(~old & saved).sum(),
                                   **{k:v for k,v in errors(val.astype(float), ds[idx], z0, fb).items()
                                      if k != 'n'}))


def run(paths):
    lock = r.locks()
    blocks = select(paths, lock)
    out = defaultdict(list)
    for pair, group in blocks.items():
        info = replay(pair, paths, lock)
        ref = r.reference(paths[0], pair[0], lock[0])
        for part in group:
            investigate(out, pair, part, info, ref)
        print('verified', pair, flush=True)
    need(sum(t['low'] for t in out['blocks']) == 31382, 'R258 low')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path, nargs=3, help='E042 base, E044 predictions, E049 run')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    tables = run(args.sources)
    r.HERE = HERE  # reuse R258 CSV serialization after all input reads
    r.save(tables, args.write)
