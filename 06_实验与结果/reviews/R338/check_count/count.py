"""R338 独立计数。只从 T11 A_30 取 SGBM、参考、左右原图和 E062 左轴深。"""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]
CROP = np.s_[408:793, 326:1607]
ARMS = ('fixed', 'photo', 'axis', 'adaptive')
INPUT = 'c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55'
SG = '6cbf15cf850f94c0dd8b312e923432a24bc25e60e5e42fdde1756a1c308f1bd4'
REF = 'eb8ebcfa3c08da04a98b17029c35c4296840921068ca8d5674a2c63021cd8861'


def check(path, sha):
    with path.open('rb') as buf:
        if hashlib.file_digest(buf, 'sha256').hexdigest() != sha:
            raise ValueError(path)


def read(path, sha, keys, cut=CROP):
    check(path, sha)
    with np.load(path, allow_pickle=False) as pack:
        return [pack[k][cut].copy() for k in keys.split()]


def corr(images, y, x, disp):
    # 一次只算原粗点。显式取每个样点，整数横坐标只查单列。
    l, r, vl, vr = images
    scores = np.full((2, len(x)), np.nan)
    v, u = np.indices((7, 7)).reshape(2, -1) - 3
    for start in range(0, len(x), 512):
        idx = slice(start, start + 512)
        yr = y[idx, None] + v
        xl = x[idx, None] + u
        xr = xl - disp[idx, None]
        ok = ((xr >= 0) & (xr <= r.shape[1]-1)).all(axis=1)
        xr[~ok] = 0
        a, b = np.floor(xr).astype(int), np.ceil(xr).astype(int)
        ok &= (vl[yr, xl] & vr[yr, a] & vr[yr, b]).all(axis=1)
        for k in range(2):
            left = l[yr, xl].astype(float)
            ra = r[yr, a].astype(float)
            rb = r[yr, b].astype(float)
            if k:
                left, ra, rb = (np.sqrt(t / 4095.) for t in (left, ra, rb))
            right = ra + (xr - a) * (rb - ra)
            keep = ok & (np.ptp(left, axis=1) > 0) & (np.ptp(right, axis=1) > 0)
            left -= left.mean(axis=1, keepdims=True)
            right -= right.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
            np.divide((left * right).sum(axis=1), norm, out=scores[k, idx], where=keep)
    return scores


def table(name, rows):
    with io.StringIO() as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        if (HERE / name).read_bytes().replace(b'\r\n', b'\n') != out.getvalue().encode('utf8'):
            raise ValueError(name)


def run(polar, e62):
    check(REV.parent / 'records/E062/predictions.json', '4f6e3f68e89a042b814905e0b8abb7e2e82e590f409ff316545496d4ff1ab791')
    seal = json.loads((REV.parent / 'records/E062/predictions.json').read_text('utf8'))
    files = seal['files']
    for arm in ARMS:
        for tag in ('init', 'final'):
            path = f'{arm}/{tag}_view.npz'
            check(e62 / path, files[path])
        assert files[f'{arm}/init_view.npz'] == files['fixed/init_view.npz']
    sys.path.insert(0, str(REV / 'R278'))
    import terrain278
    tt = terrain278.masks('A')['lower'][CROP].copy()
    images = read(polar / 'run/inputs/A_30.npz', INPUT, 'left right valid_left valid_right')
    old = read(polar / 'run/predictions/A_30.npz', SG, 'disparity_px')[0].astype(float)
    q, truth, refd = read(polar / 'eval/A.npz', REF, 'q depth_m disparity_px')
    fb = seal['config']['camera']['fx'] * seal['config']['camera']['base']
    band = np.zeros_like(q)
    for start in (480, 672):
        band[start-408:start-408+64, 800-326:1575-326] = True
    y, x = np.where(band & q & tt & np.isfinite(old) & (old > 0))
    target = truth[y, x].astype(float)
    raw = old[y, x]
    coarse = abs(fb/raw-target) > 1
    fine = ~coarse & (abs(raw-refd[y, x]) <= 1)
    assert fine.sum() == 50703
    c = {}
    ncc = {'sgbm': corr(images, y[coarse], x[coarse], raw[coarse])}
    geo = []
    for arm in ('init', *ARMS):
        path = 'fixed/init_view.npz' if arm == 'init' else f'{arm}/final_view.npz'
        z, a = read(e62 / path, files[path], 'z alpha', (y, x))
        z = z.astype(float)
        d = np.divide(fb, z, where=z > 0, out=np.full_like(z, np.nan))
        ok = np.isfinite(d) & (d > 0) & (a > 0) & (a <= 1)
        back = ok & (abs(z-target) <= 1)
        c[arm] = back[coarse]
        for label, m in [('main', fine | ~fine), ('fine', fine), ('coarse', coarse),
                         ('middle', ~(fine | coarse))]:
            geo.append(dict(arm=arm, layer=label, n=m.sum(), answered=ok[m].sum(),
                            in_metre=back[m].sum(), missing=(~ok[m]).sum()))
        d[~ok] = np.nan
        ncc[arm] = corr(images, y[coarse], x[coarse], d[coarse])
    table('geometry.csv', geo)
    common = np.logical_and.reduce([c[m] for m in ARMS])
    out = []
    for name, both in c.items():
        for subset, mask in [('rescued', both), ('in_init', both & c['init']),
                             ('new', both & ~c['init']), ('lost', ~both & c['init']),
                             ('all_four', common), ('unrescued', ~both)]:
            for k, scale in enumerate(('DN', 'sqrt')):
                for base in ('sgbm', 'init'):
                    f = ncc[name][k]
                    diff = f - ncc[base][k]
                    out.append(dict(arm=name, subset=subset, scale=scale, baseline=base,
                                    n=mask.sum(), comparable=np.isfinite(diff[mask]).sum(),
                                    passed=(mask & (f >= .7) & (diff > .15)).sum(),
                                    no_gain=(mask & (diff <= 0)).sum()))
    table('photo.csv', out)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
