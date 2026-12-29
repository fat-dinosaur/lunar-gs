"""R355 reads only sealed depth products, the original disparity and A reference."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORDS = HERE.parents[1]/'records'
sys.path.insert(0, str(HERE.parent/'R333'))
from score333 import fields, terrain, sha, START, REFERENCE
from geometry333 import CROP, Y0, X0, SHAPE, bands, disparity, validity, require, summary, edges4

METHODS = ('SGBM', 'G', 'hard', 'full')
SOURCES = {'G': (69, 'G'), 'hard': (71, 'hard/adaptive'), 'full': (71, 'full/adaptive')}


def published(n, name):
    with (RECORDS/f'E0{n}/trials.csv').open(encoding='utf-8-sig') as f:
        return {r['band'][3:]: r for r in csv.DictReader(f)
                if r['method'] == name and r['support'] == ('original' if name == 'SGBM' else 'positive')}


def products(base):
    models = {}
    for name, (n, prefix) in SOURCES.items():
        files = json.loads((RECORDS/f'E0{n}/predictions.json').read_text(encoding='utf8'))['files']
        folder = base/f'e{n}/run'
        field, view = prefix+'/final.npz', prefix+'/final_view.npz'
        require(sha(folder/field) == files[field], 'field SHA-256')
        data = fields(folder/view, files[view], ('z', 'alpha'))
        z, a = (data[k].astype(float) for k in ('z', 'alpha'))
        require(z.shape == a.shape == SHAPE, 'shape')
        models[name] = (z, validity(z, a)[1]['positive'])
    return models


def binned(data, mask):
    def strip(top):
        box = np.s_[top-Y0:top-Y0+64, 800-X0:1575-X0]
        m = mask[box]
        def total(a):
            return a.reshape(8, 8, 31, 25).sum(axis=(1, 3))
        size = total(m)
        return np.divide(total(np.where(m, data[box], 0.)), size,
                         where=size >= 20, out=np.full(size.shape, np.nan))
    return np.stack([strip(t) for t in (480, 672)])


def profile(z, mask):
    block = np.s_[504-Y0:520-Y0, 800-X0:1575-X0]
    bins = np.where(mask[block], z[block], np.nan).reshape(16, 31, 25)
    good = np.isfinite(bins).sum(axis=(0, 2)) >= 20
    x = np.arange(31)
    v = np.full(31, np.nan)
    v[good] = np.nanmedian(bins[:, good, :], axis=(0, 2))
    return (v-np.polyval(np.polyfit(x[good], v[good], 1), x))*1000


def collect(base, polar):
    models = products(base)
    prior = fields(polar/'run/predictions/A_30.npz', START, ('disparity_px',))['disparity_px'][CROP].astype(float)
    reference = fields(polar/'eval/A.npz', REFERENCE, ('q', 'depth_m', 'disparity_px'))
    z0 = reference['depth_m'][CROP].astype(float)
    d0 = reference['disparity_px'][CROP].astype(float)
    q = reference['q'][CROP]
    require(np.allclose(disparity(z0)[q], d0[q], atol=1e-9, rtol=0), 'Q closure')
    orig = disparity(prior)
    main = q & terrain()[CROP] & bands()['pooled'] & (prior > 0) & np.isfinite(prior)
    fine = main & (abs(orig-z0) <= 1) & (abs(prior-d0) <= 1)
    models['SGBM'] = (orig, np.isfinite(orig))
    out, maps, curves = {}, {}, {'ref': profile(z0, main)}
    for name in METHODS:
        z, valid = models[name]
        require(valid[main].all(), 'missing prediction on main domain')
        err = np.abs(z-z0)
        method = name+'_final' if name in ('hard', 'full') else name
        tables = [published(n, method) for n in ((69, 71) if name == 'SGBM' else [SOURCES[name][0]])]
        stats = {}
        for key, window in bands().items():
            scores = dict(main=summary(err, valid, main & window),
                          fine=summary(err, valid, fine & window),
                          x4f=edges4(z, z0, valid, fine & window))
            for table in tables:
                for layer, s in scores.items():
                    for metric in ('n', 'answered', 'missing', 'fail', 'capped_mm'):
                        label = layer+'_'+metric
                        require(abs(s[metric]-float(table[key][label])) < 1e-8, (name, key, label))
            stats[key] = {k: s['fail'] for k, s in scores.items() if k in ('main', 'fine')}
            if key == 'pooled':
                stats.update({k+'_mm': round(s['capped_mm'], 6) for k, s in scores.items()})
        curves[name] = profile(z, main)
        maps[name] = (binned(100.*(err > 1), main), binned(1000*np.minimum(err, 1), fine))
        out[name] = stats
    counts = dict(main=int(main.sum()), fine=int(fine.sum()),
                  fine_edges=int((fine[:, :-4] & fine[:, 4:]).sum()))
    require(list(counts.values()) == [75660, 50703, 47778], 'denominators')
    require(out['hard']['480']['fine'] == out['hard']['pooled']['main'] == 802 and
            out['SGBM']['672']['main'] == out['SGBM']['pooled']['main'] == 7785, 'band annotation')
    require(np.argmin(curves['hard']) == 24 and curves['hard'][24] < 0, 'trough label')
    for name, y in curves.items():
        require(np.isfinite(y).all(), 'incomplete profile')
        out.setdefault(name, {})['profile_rms_mm'] = round(float(np.sqrt(np.mean(y*y))), 3)
    return maps, curves, dict(counts=counts, methods=out)
