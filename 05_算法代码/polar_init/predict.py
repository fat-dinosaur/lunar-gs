"""E044 image-only refinement. Neither poses nor a reference path are accepted."""
import argparse
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from archive import SOURCE, load, signature, write_json

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / 'polar'))
from stereo import VIEWS, gray8, predict as sgbm  # Same settings and pixel convention as E042.

RADII = (4, 12, 36, 108, 324, 972)
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
cv.setRNGSeed(42)


def interior(d):
    return (d >= 65) & (d < 367)


def support(d):
    padded = np.pad(d, 2, constant_values=np.nan)
    h, w = d.shape
    count = np.zeros_like(d, dtype=np.uint8)
    for i in range(5):
        for j in range(5):
            count += abs(padded[i:i+h, j:j+w] - d) <= 1.5
    return interior(d) & (count >= 5)


def right_col(d):
    u = np.arange(d.shape[1], dtype=np.float32)
    return np.floor(u - np.nan_to_num(d) + .5).astype(np.int32)


def peaks(left, right, vl, vr, d, candidates, border):
    """Constant-disparity 9x9 patches. Positive delta samples farther left."""
    ok_l = cv.erode(vl.astype('uint8'), np.ones((9, 9), 'uint8'),
                    borderType=cv.BORDER_CONSTANT, borderValue=0)
    # Right window includes x+5 for bilinear support, even at integer disparity.
    ok_r = cv.erode(vr.astype('uint8'), np.ones((9, 10), 'uint8'), anchor=(4, 4),
                    borderType=cv.BORDER_CONSTANT, borderValue=0)
    rows, cols = np.nonzero(candidates & (ok_l > 0))
    l, r = left.astype('float32'), right.astype('float32')
    delta = np.arange(-4, 5, dtype='float32')
    dx, dy = np.tile(delta, 9), np.repeat(delta, 9)
    seeds = np.full_like(d, np.nan)
    # A batch fits cv.remap's signed-short destination size and avoids a cost volume.
    for start in range(0, len(rows), 16000):
        chunk = slice(start, start + 16000)
        v, u = rows[chunk], cols[chunk]
        x = u.astype('float32')[:, None] + dx
        y = v.astype('float32')[:, None] + dy
        a = cv.remap(l, x, y, cv.INTER_NEAREST)
        a -= a.mean(axis=1, keepdims=True)
        an = np.sqrt(np.einsum('ij,ij->i', a, a))
        keep = an >= 18
        base = u.astype('float32') - d[v, u]
        corr = []
        for shift in (-6, -1, 0, 1, 6):
            xc = base - shift
            col = np.floor(xc).astype('int32')
            keep &= (col >= 0) & (col < r.shape[1])
            keep &= ok_r[v, col.clip(0, r.shape[1]-1)] > 0
            b = cv.remap(r, xc[:, None] + dx, y, cv.INTER_LINEAR)
            b -= b.mean(axis=1, keepdims=True)
            bn = np.sqrt(np.einsum('ij,ij->i', b, b))
            keep &= (bn >= 18) if shift == 0 else (bn > 0)
            corr.append(np.einsum('ij,ij->i', a, b) / np.maximum(an * bn, 1e-10))
        lo, minus, mid, plus, hi = corr
        keep &= mid >= np.where(border[v, u], .90, .75)
        keep &= mid - np.maximum(lo, hi) >= .08
        curvature = minus - 2 * mid + plus
        step = np.divide(.5 * (minus - plus), curvature, out=np.zeros_like(mid),
                         where=curvature < 0).clip(-.75, .75)
        seeds[v[keep], u[keep]] = (d[v, u] + step)[keep]
    return seeds


def surface(d, seeds, vr, radii=RADII):
    """Local affine disparity via box sums of moments and a 2x2 centered solve."""
    anchor = np.isfinite(seeds)
    mask = anchor.astype('float64')
    z = np.nan_to_num(seeds).astype('float64')
    h, w = d.shape
    x, y = np.arange(w, dtype='float64'), np.arange(h, dtype='float64')[:, None]
    pred = d.copy()
    radius = np.zeros_like(d, dtype='uint16')
    todo = np.isfinite(d)
    for r in radii:
        def window(a):
            return cv.boxFilter(a, -1, (2*r+1, 2*r+1), normalize=False,
                                borderType=cv.BORDER_CONSTANT)

        count = window(mask)
        ready = todo & (count >= 8)
        if r != radii[-1]:
            ready &= count >= .03 * (2*r+1)**2
        if not ready.any():
            continue
        i, j = np.nonzero(ready)
        n = count[i, j]

        def avg(a):
            return window(a)[i, j] / n

        mx, my, mz = avg(mask*x), avg(mask*y), avg(z)
        xx = avg(mask*(x*x)) - mx*mx + .01*r*r
        yy = avg(mask*(y*y)) - my*my + .01*r*r
        xy = avg(mask*x*y) - mx*my
        xz, yz = avg(z*x) - mx*mz, avg(z*y) - my*mz
        det = xx*yy - xy*xy
        sx = (yy*xz - xy*yz) / det
        sy = (xx*yz - xy*xz) / det
        offset = sx*(j-mx) + sy*(i-my)
        pred[i, j] = (mz + offset.clip(-.35*r, .35*r)).clip(64, 367)
        radius[i, j] = r
        todo[ready] = False
        if not todo.any():
            break
    guard = anchor & (radius > 0) & (abs(seeds - pred) > 1.5)
    pred[guard] = seeds[guard]
    xr = right_col(pred)
    legal = (xr >= 0) & (xr < w) & vr[np.arange(h)[:, None], xr.clip(0, w-1)]
    fallback = np.isfinite(d) & ((radius == 0) | ~legal)
    pred[fallback] = d[fallback]
    radius[fallback] = 0
    return pred, radius, guard & ~fallback, fallback


def refine(cam, d):
    left, right = gray8(cam['left']), gray8(cam['right'])
    vl, vr = cam['valid_left'], cam['valid_right']
    fb = cam['K'][0, 0] * cam['baseline_m'].item()
    rev = sgbm(np.fliplr(right), np.fliplr(left), np.fliplr(vr), np.fliplr(vl), fb)[0]
    xr = right_col(d)
    row = np.arange(d.shape[0])[:, None]
    lr = abs(np.fliplr(rev)[row, xr.clip(0, d.shape[1]-1)] - d) <= 1.5
    border = np.isfinite(d) & (d.shape[1]-1-xr < 64+304)
    good = support(d)
    plane = surface(d, np.where(good, d, np.nan), vr)[0]
    edge = np.where(interior(d), d, plane)
    seeds = peaks(left, right, vl, vr, d, good & (lr | border), border)
    photo, radius, guard, fallback = surface(d, seeds, vr)
    for result in (plane, edge, photo):
        if not np.array_equal(np.isfinite(result), np.isfinite(d)):
            raise ValueError('Changed support')
    main = dict(disparity_px=photo, depth_m=fb/photo, anchor=np.isfinite(seeds),
                radius_px=radius, reverse_border=border, protected=guard, fallback=fallback)
    return main, dict(plane_px=plane, edge_px=edge)


def run(src, out):
    frozen = load(SOURCE.parent / 'E042/predictions.json')['views']
    dest, ctrl = out / 'predictions', out / 'controls'
    out.mkdir(parents=True, exist_ok=False)
    dest.mkdir()
    ctrl.mkdir()
    views = {}
    for key in VIEWS:
        name = key + '.npz'
        inputs, baseline = src / 'inputs' / name, src / 'predictions' / name
        for path, label in [(inputs, 'input'), (baseline, 'prediction')]:
            if signature(path) != frozen[key][label + '_sha256']:
                raise ValueError(f'{key}: E042 {label} mismatch')
        with np.load(inputs) as cam, np.load(baseline) as base:
            d = base['disparity_px']
            roi = cam['roi'] & np.isfinite(d)
            main, controls = refine(cam, d)
        np.savez(dest / name, **main)
        np.savez(ctrl / name, **controls)
        masks = {k: int((roi & v).sum()) for k, v in main.items() if v.dtype == np.bool_}
        radii = {str(r): int((roi & (main['radius_px'] == r)).sum()) for r in (0, *RADII)}
        views[key] = dict(input_sha256=signature(inputs), sgbm_sha256=signature(baseline),
                          prediction_sha256=signature(dest / name),
                          controls_sha256=signature(ctrl / name), predicted_roi=int(roi.sum()),
                          radii_roi=radii, **masks)
        print(key, views[key]['predicted_roi'], masks, flush=True)
    write_json(out / 'predictions.json', dict(id='E044', views=views,
               opencv=cv.__version__, numpy=np.__version__))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('e042_run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.e042_run, args.out)
