"""R379. Prediction-only allowlist. Never load evaluation masks or reference data."""
from pathlib import Path
import io
import json
import sys
from hashlib import sha256

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/'R335'))
from field import validate, require, rotate, FLOATS, INTS

SEAL = '4eb2b8025d7311399e59fa8e934b167389b05387454c4903c7a5c68cd6285e4e'
ARMS = ('keep', 'volume', 'image', 'repeat')
KEYS = (*FLOATS, *INTS)
STATES = ('base', *(a+t for t in ('0', '30') for a in ARMS))


def sealed(path, signature):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == signature, 'seal mismatch: '+path.name)
    return data


def arrays(path, signature, names):
    with np.load(io.BytesIO(sealed(path, signature)), allow_pickle=False) as f:
        require(all(f.files.count(n) == 1 for n in names), 'keys')
        return {k: f[k] for k in names}


def centres(x, cam, eye=0):
    offset = [eye*cam['base'], 0]
    return (x[..., :2]-offset)/x[..., 2:]*[cam['fx'], cam['fy']]+[cam['cx'], cam['cy']]


def axes(s, i):
    return rotate(s['quat'][i])*s['scale'][i].astype(float)


def same(a, b):
    return all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


def bounds(uv, cam):
    return np.clip(np.rint(uv).astype(int)-[48, 36], 0, [cam['width']-96, cam['height']-72])


def read(run, zer, photo):
    records = HERE.parents[1]/'records'
    seal = json.loads(sealed(records/'E076/predictions.json', SEAL))
    sealed(run/'predictions.json', SEAL)
    cfg, files = seal['config'], seal['files']
    cam = cfg['camera']
    require(cfg['variant']=='raw' and cfg['steps']==30, 'protocol')
    sig = cfg['code']['06_实验与结果/records/E073/predictions.json']
    original = json.loads(sealed(records/'E073/predictions.json', sig))['files']
    require(files['base.npz']==original['zer/adaptive/final.npz']==cfg['source']['base.npz'], 'seed')
    sealed(zer/'adaptive/final.npz', files['base.npz'])
    def get(key, names):
        return arrays(run/(key+'.npz'), files[key+'.npz'], names)
    base = get('base', KEYS)
    raw = {'base': base}
    for arm in ARMS:
        for t, stage in [('0', 'init'), ('30', 'final')]:
            f = get(arm+'/'+stage, KEYS)
            require(all(np.array_equal(f[k], base[k]) for k in INTS), 'ID, parent, born')
            raw[arm+t] = f
    for a in ('image0', 'repeat0'):
        require(same(raw[a], raw['volume0']), 'different initial fields')
    d, p = [get('cpu/'+a+'/decision', ('reason', 'delta', 'proposed')) for a in ('volume', 'image')]
    require(all(np.array_equal(d[k], p[k]) for k in d), 'different decisions')
    delta, prop, reason = d['delta'], d['proposed'], d['reason']
    moved = delta != 0
    returned = reason == 'post_occluded'
    passed = moved | returned
    require(np.array_equal(moved, reason=='move') and np.all(prop[passed]!=0)
            and np.all(delta[moved]==prop[moved]), 'reason')
    ids = base['id']
    require((len(ids), moved.sum(), returned.sum()) == (13580, 105, 385), 'decision counts')
    for k in KEYS:
        require(np.array_equal(raw['keep0'][k][~moved], raw['volume0'][k][~moved]), k)
    states = {k: validate(f) for k, f in raw.items()}
    x = {name: f['xyz'].astype(float) for name, f in states.items()}
    require(all(np.all(y[:, 2] > 0) for y in x.values()), 'forward centre')
    z = x['base'][:, 2]
    disp = cam['fx']*cam['base']/z
    ratio = disp/(disp+delta)
    ideal = x['base']*ratio[:, None]
    step = np.linalg.norm(ideal-x['base'], axis=1)
    moving = np.flatnonzero(moved)
    i = int(moving[np.lexsort((ids[moving], step[moving]))[(len(moving)-1)//2]])
    distances = np.linalg.norm(x['base']-x['base'][i], axis=1)
    order = np.lexsort((ids, distances))
    near = order[:27]
    undo, still = [int(order[mask[order]][0]) for mask in (returned, ~passed)]
    other = [int(j) for j in near if j!=i and moved[j]]
    require(len(other)==1 and still in near and undo not in near, 'layout assumptions')
    chosen = [i, other[0], still, undo]

    def gap(a, b):
        return 1000*np.linalg.norm(x[a]-x[b], axis=1)
    diff = {t: {a:gap('volume'+t, a+t) for a in ('keep','image','repeat')} for t in ('0','30')}
    require(np.array_equal(diff['0']['keep']>0, moved), 'active set')
    uv = {a: np.stack([centres(y, cam, e) for e in (0, 1)]) for a, y in x.items()}
    err = uv['volume0']-uv['base']
    err[1,:,0] += delta
    require(np.abs(err).max()<.001, 'screen direction')
    cov_err = []
    for j in moving:
        r = ratio[j]
        H = r*(np.eye(3)+(r-1)*np.outer(x['base'][j]/z[j], [0,0,1]))
        L = H@axes(base, j)
        V = axes(states['volume0'], j)
        cov_err.append(np.linalg.norm(L@L.T-V@V.T)/np.linalg.norm(L@L.T))
    require(max(cov_err)<1e-5, 'covariance propagation')
    views = {}
    for suffix in ('view', 'right'):
        for t, stage in [('0','init'), ('30','final')]:
            batch = {a:get(a+'/'+stage+'_'+suffix, ('image','z','alpha')) for a in ARMS}
            for f in batch.values():
                for v in f.values():
                    require(v.shape==(cam['height'], cam['width']) and np.isfinite(v).all(), 'readout')
            if t=='0':
                require(all(same(batch[a], batch['volume']) for a in ('image','repeat')), 'readout match')
            v = batch['volume']
            for a in ('keep','image','repeat'):
                w = batch[a]
                ok = (w['alpha']>0)&(v['alpha']>0)&(w['z']>0)&(v['z']>0)
                dz = np.abs(v['z'].astype(float)-w['z'])*1000
                views[suffix+'_'+t+'_'+a] = [int(ok.sum()), int((dz[ok]>.1).sum())]
    require(views['view_0_keep']==[458836,44120], 'R374 left effective readout')
    pair = arrays(photo, cfg['photo'], ('K', 'baseline_m', 'left', 'right', 'valid_left','valid_right'))
    require(float(pair['baseline_m'])==cam['base'] and np.allclose(pair['K'],
            [[cam['fx'],0,cam['cx']+326],[0,cam['fy'],cam['cy']+408],[0,0,1]], atol=1e-9,rtol=0), 'K')
    windows = []
    for eye, name in enumerate(('left','right')):
        u,v = bounds(uv['base'][eye,i], cam)+[326,408]
        roi = np.s_[v:v+72,u:u+96]
        pixels = pair[name][roi]
        require(pair['valid_'+name][roi].all() and pixels.shape==(72,96)
                and pixels.min()>=0 and pixels.max()<=4095, 'photo window')
        windows.append((int(u), int(v), np.sqrt(pixels.astype(float)/4095.)))
    details = []
    for j in chosen:
        details.append(dict(id=int(ids[j]), reason=str(reason[j]), proposal_px=float(prop[j]),
                            accepted_px=float(delta[j]), in_group=bool(j in near),
                            distance_from_anchor_mm=round(float(distances[j]*1000),6),
                            centre_gap_mm={t:{a:round(float(v[j]),7) for a,v in vs.items()}
                                           for t,vs in diff.items()}))
    anchor = dict(rank=1+int((step[moved]<step[i]).sum()),
                  right_shift_px=float(uv['volume0'][1,i,0]-uv['keep0'][1,i,0]),
                  left_shift_px=float(uv['volume0'][0,i,0]-uv['keep0'][0,i,0]),
                  depth_shift_mm=float(1000*(x['volume0'][i,2]-x['keep0'][i,2])),
                  original_disp_px=float(disp[i]))
    require(anchor['rank']==53 and anchor['right_shift_px']>0 and anchor['depth_shift_mm']>0,
            'label direction')
    audit = dict(lock=SEAL, anchor=anchor, full=len(ids), no_photo_pass=int((~passed).sum()), returned=int(returned.sum()),
                 moved=int(moved.sum()), near_ids=list(map(int,ids[near])), examples=details,
                 pre_to_keep_max_mm=float(gap('base','keep0').max()),
                 max_screen_residual_px=float(np.abs(err).max()), max_cov_relative=float(max(cov_err)),
                 readout_common_and_gt_0_1mm=views,
                 n_centres_different={t:{a:int((v>0).sum()) for a,v in vs.items()} for t,vs in diff.items()})
    return states, near, chosen, uv, windows, audit
