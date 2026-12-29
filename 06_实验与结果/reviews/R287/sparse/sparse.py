"""R287: one thread, no reference input. See PLAN.md."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['OPENCV_OPENCL_RUNTIME'] = 'disabled'
import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
cv.setRNGSeed(287)


def features(gray, mask):
    # Tiling bounds memory consumed by SIFT's internal scale space.
    h, w = gray.shape
    sift = cv.SIFT_create(contrastThreshold=.02)
    point, desc = [], []
    for y in range(0, h, 320):
        for x in range(0, w, 400):
            x0, y0 = max(0, x-64), max(0, y-64)
            crop = np.s_[y0:y+384, x0:x+464]
            ks, ds = sift.detectAndCompute(gray[crop], mask[crop])
            keep = []
            for i, k in enumerate(ks):
                u, v = k.pt[0]+x0, k.pt[1]+y0
                if x <= u < x+400 and y <= v < y+320 and 24 <= u < w-24 and 24 <= v < h-24:
                    keep.append((-k.response, i, u, v))
            for _, i, u, v in sorted(keep)[:400]:
                point.append((u, v))
                desc.append(ds[i].copy())
    z = np.asarray(desc, np.float32).reshape(-1, 128)
    return np.array(point).reshape(-1, 2), np.sqrt(z/np.maximum(1, z.sum(axis=1, keepdims=True)))


def pairs(a, b):
    x, z = a
    y, q = b
    bf = cv.BFMatcher(cv.NORM_L2)

    def good(d, e):
        if min(len(d), len(e)) < 2:
            return {}
        return {i.queryIdx: (i.trainIdx, i.distance/j.distance)
                for i, j in bf.knnMatch(d, e, k=2) if i.distance < .80*j.distance}

    ab, ba = good(z, q), good(q, z)
    common = sorted((max(r, ba[j][1]), i, j) for i, (j, r) in ab.items()
                    if j in ba and ba[j][0] == i)
    src, dst = [], []
    used, seen = set(), set()
    for _, i, j in common:
        u, v = tuple(np.rint(x[i])), tuple(np.rint(y[j]))
        if u not in used and v not in seen:
            src.append(i)
            dst.append(j)
            used.add(u)
            seen.add(v)
    return x[src], y[dst], dict(features=[len(x), len(y)], ratio=[len(ab), len(ba)],
                                both=len(common), unique=len(src))


def length(d):
    return np.linalg.norm(d, axis=-1)


def centre(d):
    return np.median(d, axis=0)


def subset(x, rect):
    lo, hi = np.reshape(rect, (2, 2))
    return ((x >= lo) & (x < hi)).all(axis=1)


def cells(x, rect):
    lo, hi = np.reshape(rect, (2, 2))
    u, v = ((x-lo)*[4, 3]/(hi-lo)).astype(int).T
    return v*4+u


def quantile(d):
    return np.quantile(d, [.1, .5, .9]).tolist()


def stats(x, y, raw, rect):
    keep = subset(x, rect)
    d = (y-x)[keep]
    c = cells(x[keep], rect)
    def bins(ids):
        return np.bincount(ids, minlength=12).tolist()

    ans = dict(n=len(d), decision='unknown', all_cells=bins(c),
               opportunity_cells=bins(cells(raw[subset(raw, rect)], rect)))
    if not len(d):
        return ans
    # Evaluate each candidate displacement as a seed, including distant ones.
    votes = [int((length(d-u) <= 1).sum()) for u in d]
    seed = d[np.argmax(votes)]
    mode = centre(d[length(d-seed) <= 1])
    close = length(d-mode) <= 1
    f, s = d[close], c[close]
    estimate = centre(f)
    ans.update(median=centre(d).tolist(), norm_q=quantile(length(d)), support=len(f),
               min_norm=float(np.min(length(d))), within1=int((length(d) <= 1).sum()),
               seed_votes=max(votes),
               estimate=estimate.tolist(), estimate_norm=float(length(estimate)),
               residual_q=quantile(length(f-estimate)), support_cells=bins(s),
               cell_vectors={str(i): centre(f[s == i]).tolist() for i in range(12) if (s == i).sum() >= 2})
    if len(f) >= 12 and 2*len(f) > len(d) and len(set(s)) >= 6:
        ans['decision'] = 'over1' if length(estimate) > 1 else 'within1'
    else:
        # Ties among singleton displacements carry no meaning as a transform.
        for field in ('estimate', 'estimate_norm', 'residual_q', 'support_cells', 'cell_vectors'):
            ans.pop(field)
    return ans


def measure(a, b, w, h, real=False):
    x, y, result = pairs(a, b)
    result['full'] = stats(x, y, a[0], [0, 0, w, h])
    if real:
        result['T'] = stats(x, y, a[0], [400, 32, 1904, 1184])
    return result


def synthetic():
    h, w = 544, 768
    rand = np.random.default_rng(287)

    def pattern(sd):
        a = cv.GaussianBlur(rand.standard_normal((h, w)).astype('f'), (0, 0), sd)
        return a/a.std()

    def warp(a, vector):
        u, v = vector
        return cv.warpAffine(a, np.float32([[1, 0, u], [0, 1, v]]), (w, h),
                             flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101)

    def detect(a):
        return features(np.clip(np.rint(a), 0, 255).astype('uint8'), np.ones((h, w), np.uint8))

    texture = 22*pattern(1.4)+18*pattern(4.5)+12*pattern(12)
    relief = 13*pattern(2.2)
    field = pattern(30)
    shadow = np.where(field < -.45, .16, 1.)
    left = 120+texture+relief
    altered = (110+.8*texture-relief)*shadow
    src = detect(left)
    zero = (0, 0)
    big = (2.375, -1.25)
    rows = {}

    def trial(key, ref, target, truth):
        row = measure(ref, detect(target), w, h)
        m = row['full']
        row['truth'] = truth
        if m['decision'] != 'unknown':
            row['error'] = float(length(np.array(m['estimate'])-truth))
        rows[key] = row
        print(key, m['n'], m.get('support'), m['decision'], m.get('estimate'), row.get('error'))

    for i, vector in enumerate([zero, (.375, -.625), big]):
        trial('same'+str(i), src, warp(left, vector), vector)
        trial('light'+str(i), src, warp(altered, vector), vector)
        trial('mild'+str(i), src, warp(.87*left+.13*altered, vector), vector)
    trial('flat', detect(left*0+128), left*0+128, zero)
    # Pattern transported optically over a textureless static surface.
    trial('moving_light', src, warp(left, big), zero)
    # A real displacement of the entire plane; only projected texture visible.
    trial('hidden_motion', src, left, big)
    for i in range(3):
        row = rows['same'+str(i)]
        assert row['error'] <= .25 and row['full']['decision'] == ('over1' if i == 2 else 'within1')
    assert rows['flat']['full']['decision'] == 'unknown'
    return rows


def real_data(folder):
    rows = {}
    gray = np.rint(255*np.sqrt(np.arange(4096)/4095)).astype('uint8')
    for station in 'ABC':
        for eye in ['left', 'right']:
            ab, ids = [], []
            for angle in ['30', '270']:
                path = folder/f'{station}_{angle}.npz'
                with path.open('rb') as f:
                    ids.append(hashlib.file_digest(f, 'sha256').hexdigest())
                with np.load(path, allow_pickle=False) as data:
                    im = data[eye]
                    assert im.shape == (1216, 1936) and im.min() >= 0 and im.max() <= 4095
                    valid = data['valid_'+eye].astype('uint8')
                    mask = cv.erode(valid, np.ones((49, 49), np.uint8))
                    ab.append(features(gray[im], mask))
            row = measure(*ab, 1936, 1216, True)
            row['input_sha256'] = ids
            rows[station+'_'+eye] = row
            for name in ('full', 'T'):
                m = row[name]
                print(station, eye, name, m['n'], m.get('support'), m['decision'],
                      m.get('estimate'), m.get('norm_q'), m.get('support_cells'), flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--inputs', type=Path)
    args = parser.parse_args()
    results = dict(numpy=np.__version__, opencv=cv.__version__, synthetic=synthetic())
    if args.inputs:
        results['observed'] = real_data(args.inputs)
    args.output.write_text(json.dumps(results, allow_nan=False, separators=(',', ':'))+'\n', encoding='utf-8')
