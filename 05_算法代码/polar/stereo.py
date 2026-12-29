"""Image-only rectification, feature check and fixed SGBM. Never load scan files."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from fetch import INDEX, digest
from geometry import SIZE, VIEWS, rig_from_file, roi


def rectify(rig, side, path):
    raw = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if raw is None or raw.shape != SIZE[::-1] or raw.dtype != np.uint16 or raw.max() > 4095:
        raise ValueError(path)
    mx, my = cv.initUndistortRectifyMap(
        rig.intrinsics[side], rig.distortion[side], rig.rectify[side], rig.K,
        SIZE, cv.CV_32FC1)
    valid = (mx >= 0) & (my >= 0) & (mx < SIZE[0] - 1) & (my < SIZE[1] - 1)
    gray = cv.remap(raw, mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
    return gray, valid


def gray8(image):
    return np.rint(255 * np.sqrt(image.astype(np.float32) / 4095)).astype(np.uint8)


def feature_check(left, right):
    descriptor = cv.SIFT_create(nfeatures=4000, contrastThreshold=0.01)
    kl, dl = descriptor.detectAndCompute(left, None)
    kr, dr = descriptor.detectAndCompute(right, None)
    if dl is None or dr is None or len(dr) < 2:
        return {'n': 0}
    matched = cv.BFMatcher().knnMatch(dl, dr, k=2)
    pairs = [(kl[m.queryIdx].pt, kr[m.trainIdx].pt) for m, n in matched
             if m.distance < 0.7 * n.distance]
    if not pairs:
        return {'n': 0}
    p = np.array(pairs)
    dx, dy = (p[:, 0] - p[:, 1]).T
    return dict(n=len(dy), median_dy_px=float(np.median(dy)),
                median_abs_dy_px=float(np.median(abs(dy))),
                p90_abs_dy_px=float(np.percentile(abs(dy), 90)),
                positive_disparity=float(np.mean(dx > 0)))


def predict(left, right, valid_left, valid_right, fb):
    engine = cv.StereoSGBM_create(
        minDisparity=64, numDisparities=304, blockSize=5, P1=8*25, P2=32*25,
        disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
    d = engine.compute(left, right).astype(np.float32) / 16
    row, col = np.indices(d.shape, dtype=np.int32)
    xr = np.floor(col - d + 0.5).astype(np.int32)
    good = ((d >= 64) & valid_left & (xr >= 0) & (xr < SIZE[0])
            & valid_right[row, np.clip(xr, 0, SIZE[0] - 1)])
    d[~good] = np.nan
    return d, fb / d


def run(raw, out):
    items = {e['name']: e['sha256'] for e in json.loads(INDEX.read_text(encoding='utf8'))
             if not e['name'].endswith('.xyz')}
    for name, expected in items.items():
        if digest(raw / name) != expected:
            raise ValueError(f'Input hash mismatch for {name}')
    inputs, preds = out / 'inputs', out / 'predictions'
    inputs.mkdir(parents=True)
    preds.mkdir()
    rig = rig_from_file(raw / 'stereo.calibration')
    fb = rig.K[0, 0] * rig.baseline_m
    results = dict(K=rig.K.tolist(), baseline_m=rig.baseline_m, opencv=cv.__version__,
                   numpy=np.__version__, views={})
    for key in VIEWS:
        l, vl = rectify(rig, 0, raw / f'{key}_L.png')
        r, vr = rectify(rig, 1, raw / f'{key}_R.png')
        name = key + '.npz'
        np.savez(inputs / name, left=l, right=r, K=rig.K, baseline_m=rig.baseline_m,
                 valid_left=vl, valid_right=vr, roi=roi())
        l8, r8 = gray8(l), gray8(r)
        d, z = predict(l8, r8, vl, vr, fb)
        np.savez(preds / name, disparity_px=d, depth_m=z)
        ok = roi() & np.isfinite(d)
        result = dict(input_sha256=digest(inputs / name), prediction_sha256=digest(preds / name),
                      valid_left=int(vl.sum()), valid_right=int(vr.sum()),
                      roi=int(roi().sum()), predicted_roi=int(ok.sum()),
                      median_disparity_roi_px=float(np.median(d[ok])) if ok.any() else None,
                      feature_check=feature_check(l8, r8))
        results['views'][key] = result
        print(key, result, flush=True)
    (out / 'predictions.json').write_text(json.dumps(results, indent=2, allow_nan=False)
                                          + '\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    run(args.raw, args.out)
