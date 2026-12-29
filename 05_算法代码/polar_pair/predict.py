"""Frozen four-image traditional controls. No access to evaluation files."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from registration import acquire, gray, setup
from shared import BASE, digest, store


def joint(a, b, valid_left, valid_right):
    channel = np.full_like(a[0], 127)
    left, right = [cv.merge((x, y, channel)) for x, y in zip(a, b)]
    model = cv.StereoSGBM_create(
        minDisparity=64, numDisparities=304, blockSize=5, P1=400, P2=1600,
        disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
    d = model.compute(left, right).astype(np.float32) / 16
    w = d.shape[1]
    u = np.floor(np.arange(w) - d + .5).astype(np.int32)
    support = np.take_along_axis(valid_right, np.clip(u, 0, w-1), axis=1)
    d[~(valid_left & support & (d >= 64) & (u >= 0) & (u < w))] = np.nan
    return d


def windows(mask):
    return cv.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8),
                    borderType=cv.BORDER_CONSTANT, borderValue=0).astype(bool)


def select(a, b, l, r, valid_left, valid_right):
    """Return mask preferring r when both estimates exist but disagree by >1 px."""
    row, col = np.where((np.abs(l-r) > 1) & windows(valid_left))
    vr = windows(valid_right)
    which = np.ones(len(row), dtype=bool)
    for d in (l, r):
        x = col - d[row, col]
        for u in (np.floor(x).astype(int), np.ceil(x).astype(int)):
            which &= (u >= 0) & (u < vr.shape[1]) & vr[row, np.clip(u, 0, vr.shape[1]-1)]
    row, col = row[which], col[which]
    prefer = np.zeros(l.shape, dtype=bool)
    offsets = np.arange(-4, 5)
    for start in range(0, len(row), 8192):
        chunk = slice(start, start+8192)
        v, u = row[chunk], col[chunk]
        y = v[:, None, None] + offsets[:, None]
        x = u[:, None, None] + offsets
        scores = np.zeros((2, len(v)))
        for left, right in (a, b):
            t = left[y, x].astype(np.float64)
            t -= t.mean(axis=(1, 2), keepdims=True)
            var = (t*t).mean(axis=(1, 2))
            for i, d in enumerate((l, r)):
                q = u - d[v, u]
                low = np.floor(q).astype(int)
                w = (q-low)[:, None, None]
                z = low[:, None, None] + offsets
                p = (1-w)*right[y, z] + w*right[y, np.minimum(z+1, right.shape[1]-1)]
                p -= p.mean(axis=(1, 2), keepdims=True)
                scores[i] += 2*(t*p).mean(axis=(1, 2)) / (var + (p*p).mean(axis=(1, 2)) + 32)
        prefer[v, u] = scores[1] > scores[0]
    return prefer, len(row)


def fill(x, y):
    return np.where(np.isfinite(x), x, y)


def reconstruct(cam, alt, l, r):
    a, b = [(gray(c["left"]), gray(c["right"])) for c in (cam, alt)]
    masks = cam["valid_left"], cam["valid_right"]
    j = joint(a, b, *masks)
    prefer, checked = select(a, b, l, r, *masks)
    close = np.abs(l-r) <= 1
    p, s = fill(l, r), fill(r, l)
    f = np.where(close, (l+r)/2, np.where(prefer, r, p))
    counts = dict(averaged=int(close.sum()), disputed=int((np.abs(l-r) > 1).sum()),
                  checked=checked, prefer_270=int(prefer.sum()))
    return dict(P=p, S=s, F=f, J=j, H=fill(j, f)), counts


def generate(run, out):
    setup()
    out.mkdir(parents=True)
    lock = dict(base_sha256=digest(BASE / "predictions.json"), opencv=cv.__version__,
                numpy=np.__version__, stations={})
    for site in "ABC":
        cam, alt, l, r = acquire(run, site)
        fb = cam["K"][0, 0] * cam["baseline_m"]
        maps, counts = reconstruct(cam, alt, l, r)
        signatures = {}
        for method, d in maps.items():
            path = out / f"{site}_{method}.npz"
            np.savez(path, disparity_px=d, depth_m=fb/d)
            signatures[method] = dict(sha256=digest(path),
                                      predicted_roi=int((cam["roi"] & np.isfinite(d)).sum()))
        lock["stations"][site] = dict(full_image=counts, predictions=signatures)
        print(site, counts, signatures["H"], flush=True)
    store(out / "predictions.json", lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    generate(args.run, args.out)
