"""R254 after the first tables. Scored-mask-only source checks and lamp comparison."""
import sys
from pathlib import Path

from diagnose import (HERE, PAIRS, TOPS, digest, fingerprint, lamps, load, need, np, num,
                      read, records, rounded, signed, write_json)
from audit import classify


def small(y, x, seed, mask, ref, z, fb, reverse, other):
    def neighbors(a, b):
        j, i = np.mgrid[-4:5, -4:5]
        rows = a[:, None]+j.ravel()
        cols = b[:, None]+i.ravel()
        h, w = mask.shape
        inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        return rows.clip(0, h-1), cols.clip(0, w-1), inside

    rows, cols, valid = neighbors(y, x)
    win, ix = np.nonzero(valid & np.isfinite(seed[rows, cols]))
    v, u = rows[win, ix], cols[win, ix]
    supported = mask[v, u]
    own = np.where(supported, ref[v, u], np.nan)
    dz = (fb/seed[v, u]).astype('float32').astype(float)-z[v, u]
    bad = supported & (dz < -1)
    n = np.bincount(win)
    delta = seed[v, u]-ref[y, x][win]

    def mean(a):
        return np.bincount(win, weights=a)/n

    total = mean(delta)
    local = np.nan_to_num(seed[v, u]-own)
    near = mean(np.where(bad, local, 0))
    other_error = mean(np.where(~bad, local, 0))
    absent = mean(np.where(~supported, delta, 0))
    need(rounded((near+other_error).mean()) == load(HERE/'small.json')['window_px']
         ['local_error']['mean'], 'local split')
    out = dict(gross_near_px=rounded(near.mean()), rest_px=rounded(other_error.mean()),
               gross_near_gt_half=num(near > total/2),
               local_and_absent_gt_half=num((near+other_error > total/2) & (absent > total/2)),
               neither_gt_half=num((near+other_error <= total/2) & (absent <= total/2)))
    a, b = v[bad], u[bad]
    _, ii = np.unique(a*mask.shape[1]+b, return_index=True)
    for name, use in [('uses', np.arange(len(a))), ('unique', ii)]:
        i, j = a[use], b[use]
        d, source = seed[i, j], ref[i, j]
        lamp = other[i, j]
        right = reverse[i, np.floor(j-d+.5).astype(int)]
        r, c, legal = neighbors(i, j)
        nearby = (legal & mask[r, c] & (abs(ref[r, c]-d[:, None]) <= 1.5)).any(axis=1)
        ok = abs(right-d) <= 1.5
        out[name] = dict(lamp=lamps(lamp, source, d), right_support=num(ok),
                         right_conflict=num(abs(right-d) > 1.5), right_hole=num(~np.isfinite(right)),
                         nearby=num(nearby), lamp_and_right=num(ok & (abs(lamp-d) <= 1.5)))
    return out


def main(base, corrected, frozen, dest):
    lock = load(HERE/'freeze.json')
    need(not dest.exists() and lock == load(frozen/'freeze.json') and
         fingerprint() == lock['code_and_inputs'], 'lock')
    for key in PAIRS:
        need(digest(frozen/(key+'.npz')) == lock['views'][key], 'frozen')
    count = {}
    focus = {}
    for k in PAIRS:
        name = k+'.npz'
        p = read('E044/predictions.json')['views'][k]
        with signed(base/'run/inputs'/name, p['input_sha256']) as a:
            fb = float(a['K'][0, 0])*float(a['baseline_m'])
            vl = a['valid_left']
        with signed(base/'run/predictions'/name, p['sgbm_sha256']) as a:
            s = a['disparity_px'].astype(float)
            zs = a['depth_m'].astype(float)
        with signed(corrected/name, p['prediction_sha256']) as a:
            photo = a['disparity_px'].astype(float)
            radius = a['radius_px'].astype(int)
        with signed(frozen/name, lock['views'][k]) as a:
            seed = a['seed'].astype(float)
            rev = a['reverse'].astype(float)
        with signed(base/'eval'/(k[0]+'.npz'), read('E042/scores.json')[k[0]]['reference_sha256']) as a:
            ref, z, q = a['disparity_px'].astype(float), a['depth_m'].astype(float), a['q']
        strip = np.zeros_like(vl)
        for t in TOPS:
            strip[t+16:t+80] = True
        mask = q & vl & strip & np.isfinite(s)
        if k == 'B_30':
            y, x = np.nonzero(mask & (abs(zs-z) <= 1) & (abs(s-ref) <= 1) & (radius == 4)
                              & (abs((fb/photo).astype('float32').astype(float)-z) > 1))
            pick = classify(np.isfinite(seed), y, x, radius[y, x]) == 3
            need(num(pick) == 370, 'B30 domain')
            focus = dict(y=y[pick], x=x[pick], seed=seed, mask=mask, ref=ref, z=z, fb=fb,
                         reverse=rev)
        if k == 'B_270':
            focus['other'] = np.where(mask, s, np.nan)
        # Independently recover nearest source by taking the rightmost left column.
        # At a fixed rounded right column, larger left column implies larger disparity.
        owner = np.full(mask.shape, -1, dtype='int32')
        y, x = np.nonzero(np.isfinite(seed))
        np.maximum.at(owner, (y, np.floor(x-seed[y, x]+.5).astype(int)), x)
        y, x = np.nonzero(mask)
        for tag, d in [('S', s[mask]), ('P', photo[mask])]:
            u = owner[y, np.floor(x-d+.5).astype(int)]
            known = (u >= 0) & mask[y, u]
            gap = d-seed[y, u]
            a = abs((fb/d).astype('float32').astype(float)-z[mask])
            precise = (a <= 1) & (abs(d-ref[mask]) <= 1)
            for sign, selected in [('near', gap > 1.5), ('far', gap < -1.5)]:
                event = (u >= 0) & selected
                v, c = y[event & known], u[event & known]
                src = seed[v, c]
                e = abs((fb/src).astype('float32').astype(float)-z[v, c])
                good = (e <= 1) & (abs(src-ref[v, c]) <= 1)
                counter = count.setdefault(tag+'_'+sign, {})
                for field, value in dict(n=num(event), target_accurate=num(event & precise),
                                         source_known=len(c), source_accurate=num(good),
                                         source_gross=num(e > 1),
                                         both_accurate=num(good & precise[event & known]),
                                         target_gross_source_accurate=num(good & (a[event & known] > 1))
                                         ).items():
                    counter[field] = counter.get(field, 0)+value
    for row in records('../reviews/R254/right.csv'):
        if row['pair'] == 'pooled' and row['anchors'] == 'projected' and row['group'] == 'all':
            for sign in ('near', 'far'):
                c = count[row['candidate']+'_'+sign]
                need(c['n'] == int(row[sign]) and c['target_accurate'] == int(row[sign+'_accurate']),
                     'independent projection')
    write_json(dest, dict(small=small(**focus), projected=count, script_sha256=digest(Path(__file__))))


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit('E042_LOCAL E044_PREDICTIONS FROZEN NEW_JSON')
    main(*map(Path, sys.argv[1:]))
