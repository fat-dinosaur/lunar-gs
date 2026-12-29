"""R247: paired residuals at identical rectified left pixels in POLAR T11."""
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1] / 'records'
TOPS = tuple(range(80, 1041, 192))
ROWS = np.concatenate([np.arange(y+16, y+80) for y in TOPS])


def load(path):
    return json.loads((REC / path).read_text(encoding='utf-8'))


def opened(path, digest):
    with path.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != digest:
            raise ValueError(f'hash mismatch for {path.name}')
    return np.load(path, allow_pickle=False)


def save(name, records):
    with (HERE / (name+'.csv')).open('w', newline='', encoding='utf-8') as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def check(ok, tag):
    if not ok:
        raise ValueError(tag)


def one_light(key, polar, lab, ref, replay):
    meta = load('E044/predictions.json')['views'][key]
    h49 = load('E049/predictions.json')['blocks']
    h51 = load('E051/predictions.json')['records']
    with opened(polar/'run'/'inputs'/(key+'.npz'), meta['input_sha256']) as data:
        valid = data['valid_left'].astype(bool)
        fb = float(data['K'][0, 0])*float(data['baseline_m'])
    with opened(polar/'run'/'predictions'/(key+'.npz'), meta['sgbm_sha256']) as data:
        d = data['disparity_px'].astype(float)
        z = data['depth_m'].astype(float)
    raw, pc = (np.full_like(d, np.nan) for _ in range(2))
    for top in TOPS:
        tag = f'{key}_sgbm_{top}'
        sl = slice(top, top+96)
        with opened(lab/'e49/run'/tag/'init.npz', h49[tag]['files']['init.npz']) as data:
            mask = data['mask'].astype(bool)
            check(np.array_equal(mask, valid[sl] & np.isfinite(d[sl])), 'support')
            check(np.array_equal(data['start'], d[sl][mask].astype('f4')), 'seed')
            raw[sl][mask] = data['raw']
        mask[:16] = mask[80:] = False
        with opened(lab/'e51/run'/tag/'PC.npz', h51[tag]['files']['PC.npz']) as data:
            new = data['d']
            delta = new - d[sl][mask]
            check((abs(delta) < .800000001).all() and
                  ((delta == 0) | (data['code'] % 4 == 0)).all(), 'step')
            pc[sl][mask] = np.where(delta == 0, raw[sl][mask], fb/new)
    q, truth, dref = ref
    all_ok = q & valid[ROWS] & np.isfinite(d[ROWS])
    fine = all_ok & (abs(z[ROWS]-truth) <= 1) & (abs(d[ROWS]-dref) <= 1)
    result = dict(all=all_ok, fine=fine, fb=fb, raw=raw[ROWS], PC=pc[ROWS])
    for arm, trial in (('raw', 'E049'), ('PC', 'E051')):
        with (REC/trial/'trials.csv').open(encoding='utf-8') as f:
            rows = {r['layer']: r for r in csv.DictReader(f)
                    if r['pair'] == key and r['init'] == 'sgbm' and r['mode'] == arm
                    and r.get('view', 'center') == 'center'}
        for layer in ('all', 'fine'):
            m = result[layer]
            mae = abs(result[arm][m]-truth[m]).mean()
            t = rows[layer]
            check(m.sum() == int(t['n']) and abs(mae-float(t['mae'])) < 1e-12, 'replay')
            replay.append(dict(pair=key, arm=arm, layer=layer, n=m.sum(), mae_m=mae))
    return result


def corr(x, y):
    if not x.size or x.min() == x.max() or y.min() == y.max():
        return None
    return float(np.corrcoef(x, y)[0, 1])


def rms(x):
    return np.sqrt(np.mean(x*x))


def signs(x, y):
    nz = (x != 0) & (y != 0)
    a, b = x[nz] > 0, y[nz] > 0
    pp, pn, np_, nn = [(u & v).sum() for u in (a, ~a) for v in (b, ~b)]
    base = a.mean()*b.mean() + (~a).mean()*(~b).mean() if nz.any() else None
    return dict(zero_either=(~nz).sum(), pp=pp, pn=pn, np=np_, nn=nn,
                same=(a == b).mean() if nz.any() else None, independent=base, phi=corr(a, b))


def local_center(x, tile):
    sums = np.bincount(tile, weights=x)
    counts = np.bincount(tile)
    return x - sums[tile]/counts[tile]


def stats(z1, z2, z, d, fb):
    x, y = (z1-z)*1000, (z2-z)*1000
    u, v = (x+y)/2, (x-y)/2
    total = ((x*x+y*y)/2).mean()
    check(np.isclose(total, rms(u)**2+rms(v)**2, rtol=1e-12, atol=1e-12), 'energy')
    check(np.allclose(x-y, (z1-z2)*1000, atol=1e-10, rtol=0), 'difference')
    # Post-plan arithmetic check via second moments.
    r = corr(x, y)
    if r is not None:
        alt = (np.mean(u*u)-np.mean(v*v)-x.mean()*y.mean())/(x.std()*y.std())
        check(abs(r-alt) < 1e-10, 'second moments')
    return dict(n=len(x), r=r, r_px=corr(d-fb/z1, d-fb/z2), **signs(x, y),
                mean30_mm=x.mean(), mean270_mm=y.mean(), sd30_mm=x.std(), sd270_mm=y.std(),
                mae30_mm=abs(x).mean(), mae270_mm=abs(y).mean(),
                common_rms_mm=rms(u), half_diff_rms_mm=rms(v),
                common_fraction=rms(u)**2/total if total else None,
                diff_rms_mm=rms(x-y), diff_mae_mm=abs(x-y).mean())

def main(polar, lab):
    replay, coverage, summary, bands = [], [], [], []
    for site in 'ABC':
        ref_hash = load('E042/scores.json')[site]['reference_sha256']
        with opened(polar/'eval'/(site+'.npz'), ref_hash) as data:
            ref = (data['q'][ROWS].astype(bool), data['depth_m'][ROWS].astype(float),
                   data['disparity_px'][ROWS].astype(float))
        a, b = [one_light(site+'_'+lamp, polar, lab, ref, replay) for lamp in ('30', '270')]
        fb = a['fb']
        check(fb == b['fb'] and fb > 0, 'same scale')
        all_ok = a['all'] & b['all']
        fine = a['fine'] & b['fine']
        z = ref[1][fine]
        scales = {}
        for field, vec in [('depth_m', z), ('mm_per_px', z*z*1000/fb)]:
            for p in (5, 50, 95):
                scales[f'{field}_p{p}'] = np.percentile(vec, p)
        coverage.append(dict(site=site, n_all=all_ok.sum(), both=fine.sum(),
                             only30=(all_ok & a['fine'] & ~b['fine']).sum(),
                             only270=(all_ok & b['fine'] & ~a['fine']).sum(),
                             neither=(all_ok & ~a['fine'] & ~b['fine']).sum(),
                             fb_px_m=fb, **scales))
        i, j = np.nonzero(fine)
        block = i//64
        tile = block*((fine.shape[1]+63)//64) + j//64
        for arm in ('raw', 'PC'):
            x, y = a[arm][fine]-z, b[arm][fine]-z
            for k, top in enumerate(TOPS):
                use = block == k
                bands.append(dict(site=site, arm=arm, top=top, n=use.sum(),
                                  r=corr(x[use], y[use]), without_r=corr(x[~use], y[~use])))
            for layer, use in (('fine', fine), ('all', all_ok)):
                local = (corr(local_center(x, tile), local_center(y, tile))
                         if layer == 'fine' else None)
                summary.append(dict(site=site, arm=arm, layer=layer, within_tile_r=local,
                                    **stats(a[arm][use], b[arm][use], ref[1][use], ref[2][use], fb)))
    check(sum(r['n'] for r in replay if r['arm'] == 'PC' and
              r['layer'] == 'all') == 1420202, 'total')
    for name, data in [('replay', replay), ('coverage', coverage),
                       ('summary', summary), ('bands', bands)]:
        save(name, data)
    print('R247 OK', np.__version__, 'paired fine', sum(r['both'] for r in coverage))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
