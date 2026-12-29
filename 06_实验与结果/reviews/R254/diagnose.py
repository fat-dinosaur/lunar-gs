"""R254. Descriptive comparisons on the fixed E049/E053 T11 evaluation subset."""
from pathlib import Path
import sys
from freeze import HERE, PAIRS, REC, digest, e, fingerprint, need, np, read, signed, write_json
from audit import classify, counts as num, effects, records, rect_count, rounded, save
from archive import load

TOPS = tuple(range(80, 1100, 192))


def query(y, x, disparity, valid, field, owner, count):
    # Use float64 for the actual saved disparities and an exact integer left column.
    u = np.floor(x-disparity+.5).astype(int)
    border = valid.shape[1]-1-u < 368
    fit = (u >= 0) & (u < valid.shape[1])
    u = u.clip(0, valid.shape[1]-1)
    legal = fit & valid[y, u]
    delta = disparity-field[y, u]
    found = legal & np.isfinite(delta)
    state = np.select([~fit, ~legal, ~found, delta > 1.5, delta < -1.5],
                      [3, 4, 2, 1, -1], 0).astype('int8')
    self_hit = found & (owner[y, u] == x) if owner is not None else np.zeros_like(found)
    collision = found & (count[y, u] > 1) if count is not None else np.zeros_like(found)
    return state, self_hit, collision, border


def conflicts(k, d, source, g, bad, precise, state, same, multi, border):
    for target, group in g.items():
        t = state[group]
        row = dict(pair=k, candidate=d, anchors=source, group=target, n=len(t),
                   outside=num(t == 3), invalid=num(t == 4), hole=num(t == 2),
                   covered=num(abs(t) <= 1), same=num(same & group), multi=num(multi & group),
                   border=num(border & group), border_covered=num(border & group & (abs(state) <= 1)))
        for label, code in [('near', 1), ('far', -1), ('agree', 0), ('missing', 2)]:
            m = group & (state == code)
            row[label] = num(m)
            row[label+'_gross'] = num(m & bad)
            row[label+'_accurate'] = num(m & precise)
            row[label+'_self'] = num(m & same)
        need(row['covered'] == row['near']+row['far']+row['agree'], 'directions')
        yield row


def summary(key, group, mask, err, illegal, moved):
    s, p, f = (a[mask] for a in err)
    row = dict(pair=key, group=group, n=len(s), illegal=num(illegal[mask]),
               changed=num(moved[mask]), f_better_p=num(f < p), f_worse_p=num(f > p),
               f_better_s=num(f < s), f_worse_s=num(f > s),
               f_fix_p=num((p > 1) & (f <= 1)), f_break_p=num((p <= 1) & (f > 1)))
    for tag, a in [('s', s), ('p', p), ('f', f), ('legal', np.where(illegal[mask], s, f))]:
        row[tag+'_mm'] = rounded(1000*a.mean())
        row[tag+'_gross'] = num(a > 1)
        row[tag+'_rescue'] = num((a <= 1) & (s > 1))
        row[tag+'_new'] = num((a > 1) & (s <= 1))
        row[tag+'_20'] = num(a <= .02)
    return row


def raw(key, ds, dp, valid, mask, fb, init, run):
    tags = read('E049/predictions.json')['blocks']
    lookup = read('E053/predictions.json')['blocks']
    out = [[], []]
    for top in TOPS:
        sl = slice(top, top+96)
        shape = np.isfinite(ds[sl]) & valid[sl]
        live = shape.copy()
        live[:16] = live[80:] = False
        tag = f'{key}_{top}'
        with signed(run/(tag+'.npz'), lookup[tag]['sha256']) as evidence:
            for i, (name, d) in enumerate((('sgbm', ds), ('photo', dp))):
                block = f'{key}_{name}_{top}'
                need(np.array_equal(evidence[f'd{i}'], d[sl][live]), 'E053 candidate')
                with signed(init/block/'init.npz', tags[block]['files']['init.npz']) as rec:
                    need(np.array_equal(rec['mask'], shape) and
                         np.array_equal(rec['start'], d[sl][shape]), 'E049 support')
                    z = rec['raw'].astype(float)
                    need(np.array_equal(z, (fb/d[sl][shape]).astype('float32')), 'raw')
                    out[i].append(z[mask[sl][shape]])
    return [np.concatenate(z) for z in out]


def assess(key, base, photo, init, run, frozen, lock, detail):
    info = read('E044/predictions.json')['views'][key]
    name = key+'.npz'
    with signed(base/'run/inputs'/name, info['input_sha256']) as im:
        fb = float(im['K'][0, 0])*float(im['baseline_m'])
        vl, vr = im['valid_left'], im['valid_right']
    with signed(base/'run/predictions'/name, info['sgbm_sha256']) as a:
        ds = a['disparity_px'].astype(float)
        zs = a['depth_m'].astype(float)
    with signed(photo/name, info['prediction_sha256']) as a:
        dp = a['disparity_px'].astype(float)
        r, anchor = a['radius_px'].astype(int), a['anchor']
        guard, fallback = a['protected'], a['fallback']
    with signed(frozen/name, lock['views'][key]) as a:
        df, seed, illegal = a['flat'].astype(float), a['seed'].astype(float), a['illegal']
        right = [(a['projected'], a['owner'], a['multiplicity']), (a['reverse'], None, None)]
    truth_sha = read('E042/scores.json')[key[0]]['reference_sha256']
    with signed(base/'eval'/(key[0]+'.npz'), truth_sha) as a:
        q, z, ref = a['q'].astype(bool), a['depth_m'].astype(float), a['disparity_px'].astype(float)
    strip = np.zeros_like(q)
    for start in TOPS:
        strip[start+16:start+80] = True
    mask = strip & q & vl & np.isfinite(ds)
    y, x = np.nonzero(mask)
    need(np.array_equal(anchor, np.isfinite(seed)), 'seeds')
    need(np.array_equal(df[guard | fallback], dp[guard | fallback]), 'fixed masks')
    # Independent arithmetic check on every scored fit including clipped windows.
    fit = ~(guard | fallback)[mask]
    yy, xx, rr = y[fit], x[fit], r[mask][fit]
    n = rect_count(anchor, yy, xx, rr)
    avg = rect_count(np.nan_to_num(seed), yy, xx, rr)/n
    need(np.array_equal(df[yy, xx], avg.clip(64, 367).astype('float32')), 'box mean')
    z0, z1 = raw(key, ds, dp, vl, mask, fb, init, run)
    z2 = (fb/df[mask]).astype('float32').astype(float)
    err = tuple(abs(a-z[mask]) for a in (z0, z1, z2))
    s, p, f = err
    fine = (abs(zs[mask]-z[mask]) <= 1) & (abs(ds[mask]-ref[mask]) <= 1)
    groups = dict(all=np.ones(len(y), bool), fine=fine, gross=s > 1,
                  rescued=(s > 1) & (p <= 1), new=(s <= 1) & (p > 1),
                  both=(s > 1) & (p > 1), fine_new=fine & (p > 1))
    for row in records('../reviews/R251/metrics.csv'):
        if row['pair'] == key and row['layer'] in ('all', 'fine', 'gross'):
            m = groups[row['layer']]
            for name, value in effects(s[m], p[m]).items():
                need(value == float(row[name]), 'R251 '+key+' '+name)
    if key.startswith('B'):
        cut, size = (4, 370) if key == 'B_30' else (108, 4931)
        keep = fine & (r[mask] == cut)
        if cut == 4:
            keep &= p > 1
        ids = np.flatnonzero(keep)
        hull = classify(anchor, y[ids], x[ids], r[mask][ids])
        keep[ids] = hull == 3
        need(num(keep) == size and fit[keep].all(), 'R251 ring')
        groups['ring'+str(cut)] = keep
        if cut == 4:
            detail.update(y=y[keep], x=x[keep], mask=mask, strip=strip, q=q, ref=ref, z=z,
                          ds=ds, dp=dp, seed=seed, df=df, fb=fb)
        else:
            detail.update(other=np.where(mask, ds, np.nan))
    slope = [summary(key, k, m, err, illegal[mask], df[mask] != dp[mask])
             for k, m in groups.items() if m.any()]
    rows = []
    for tag, d, a in [('S', ds[mask], s), ('P', dp[mask], p)]:
        precise = (a <= 1) & (abs(d-ref[mask]) <= 1)
        if tag == 'S':
            need(np.array_equal(precise, fine), 'S accuracy')
        strata = groups | dict(own_gross=a > 1, own_accurate=precise)
        for src, bundle in zip(('projected', 'reverse'), right):
            flags = query(y, x, d, vr, *bundle)
            rows.extend(conflicts(key, tag, src, strata, a > 1, precise, *flags))
    print('verified', key, flush=True)
    return slope, rows


def lamps(d, s, p):
    hit = np.isfinite(d)
    a, b = abs(d-s) <= 1.5, abs(d-p) <= 1.5
    return dict(n=len(d), absent=num(~hit), only_s=num(a & ~b), only_p=num(~a & b),
                both=num(a & b), neither=num(hit & ~a & ~b))


def neighborhood(y, x, mask, strip, q, ref, z, ds, dp, seed, df, fb, other):
    # Only anchor positions within this light's evaluation mask receive scoring labels.
    # A 9 x 9 fan indexes all anchor occurrences in the 370 realized windows.
    i, j = np.mgrid[-4:5, -4:5]
    ay, ax = y[:, None]+i.ravel(), x[:, None]+j.ravel()
    h, w = mask.shape
    inside = (ay >= 0) & (ay < h) & (ax >= 0) & (ax < w)
    ay, ax = ay.clip(0, h-1), ax.clip(0, w-1)
    fan, offset = np.nonzero(inside & np.isfinite(seed[ay, ax]))
    v, u = ay[fan, offset], ax[fan, offset]
    _, idx, times = np.unique(v*w+u, return_index=True, return_counts=True)
    need((np.bincount(fan) >= 8).all() and ((v != y[fan]) | (u != x[fan])).all(), 'fan')
    info = {}
    for mode, select in [('uses', np.arange(len(v))), ('unique', idx)]:
        a, b = v[select], u[select]
        covered = mask[a, b]
        r = dict(total=len(a), scored=num(covered), outside_strip=num(~strip[a, b]),
                 no_q_inside_strip=num(strip[a, b] & ~q[a, b]))
        need(r['total'] == r['scored']+r['outside_strip']+r['no_q_inside_strip'], 'fan q')
        a, b = a[covered], b[covered]
        for name, disparity in [('sgbm', ds[a, b]), ('subpixel', seed[a, b])]:
            dz = (fb/disparity).astype('float32').astype(float)-z[a, b]
            dd = disparity-ref[a, b]
            fine = (abs(dd) <= 1) & (abs(dz) <= 1)
            r[name] = dict(fine=num(fine), mid=num(~fine & (abs(dz) <= 1)),
                           gross_near=num(dz < -1), gross_far=num(dz > 1),
                           positive_px=num(dd > 1.5), negative_px=num(dd < -1.5))
        r['lamp'] = lamps(other[a, b], ref[a, b], seed[a, b])
        info[mode] = r
    info['reuse'] = dict(multiple=num(times > 1), maximum=int(times.max()))
    other_d = other[y, x]
    info['centers_lamp'] = lamps(other_d, ds[y, x], dp[y, x])
    binary = np.zeros_like(mask, dtype='uint8')
    binary[y, x] = 1
    n_cc, _, stats, _ = e.cv.connectedComponentsWithStats(binary, connectivity=8)
    info['spatial'] = dict(components=n_cc-1, largest=int(stats[1:, e.cv.CC_STAT_AREA].max()))
    anchor_d = seed[v, u]
    truth = ref[y, x][fan]
    visible = mask[v, u]
    own = np.where(visible, ref[v, u], np.nan)
    delta = anchor_d-truth
    diff = own-truth
    obs = anchor_d-own
    n = np.bincount(fan)

    def total(vals):
        return np.bincount(fan, weights=vals, minlength=len(n))

    covered = total(visible)
    gross_near = visible & (fb/anchor_d < z[v, u]-1)
    fine = visible & (abs(obs) <= 1) & (abs(fb/anchor_d-z[v, u]) <= 1)
    info['covered_windows'] = dict(empty=num(covered == 0), all=num(covered == n),
                                   half_or_more=num(covered*2 >= n),
                                   any_gross_near=num(total(gross_near) > 0),
                                   majority_gross_near_all=num(total(gross_near)*2 > n),
                                   majority_gross_near_scored=num(total(gross_near)*2 > covered),
                                   majority_fine_scored=num(total(fine)*2 > covered))
    info['reference_structure_uses'] = dict(near=num(diff > 1.5), far=num(diff < -1.5),
                                            similar=num(abs(diff) <= 1.5),
                                            fine_near=num(fine & (diff > 1.5)),
                                            fine_far=num(fine & (diff < -1.5)),
                                            fine_similar=num(fine & (abs(diff) <= 1.5)))
    overall = total(delta)/n
    need((overall > 0).all() and
         np.array_equal((total(anchor_d)/n).astype('float32'), df[y, x]), 'decomposition')
    parts = dict(local_error=total(np.nan_to_num(obs))/n, structure=total(np.nan_to_num(diff))/n,
                 absent=total(np.where(visible, 0., delta))/n)
    need(np.max(abs(sum(parts.values())-overall)) < 1e-9, 'budget')
    info['window_px'] = {
        name: dict(mean=rounded(a.mean()), median=rounded(np.median(a)), gt_half=num(a > overall/2))
        for name, a in (parts | dict(overall=overall)).items()}
    return info


def pool(rows, keys):
    groups = {}
    for r in rows:
        if r['group'].startswith('ring'):
            continue
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    for group, values in groups.items():
        row = dict(pair='pooled', **dict(zip(keys, group)))
        n = sum(v['n'] for v in values)
        for k in values[0]:
            if k in row:
                continue
            if k.endswith('_mm'):
                row[k] = rounded(sum(v[k]*v['n'] for v in values)/n)
            else:
                row[k] = sum(v[k] for v in values)
        yield row


def main(base, photo, init, run, frozen, out):
    need(not out.exists(), 'fresh destination')
    lock = load(HERE/'freeze.json')
    need(lock == load(frozen/'freeze.json') and lock['code_and_inputs'] == fingerprint(),
         'frozen file mismatch')
    for key in PAIRS:
        need(lock['views'][key] == digest(frozen/(key+'.npz')), 'frozen array')
    table, checks, detail = [], [], {}
    for key in PAIRS:
        a, b = assess(key, base, photo, init, run, frozen, lock, detail)
        table.extend(a)
        checks.extend(b)
    table += list(pool(table, ('group',)))
    checks += list(pool(checks, ('candidate', 'anchors', 'group')))
    need(sum(r['n'] for r in table if r['group'] == 'all' and r['pair'] == 'pooled')
         == 1420202, 'domain')
    stats = neighborhood(**detail)
    out.mkdir(parents=True)
    save(out/'slope.csv', table)
    save(out/'right.csv', checks)
    write_json(out/'small.json', stats)
    files = [REC/'E042/scores.json', REC/'E049/predictions.json', REC/'E053/predictions.json',
             HERE.parent/'R251/metrics.csv', HERE/'freeze.json', HERE/'diagnose.py']
    hashes = {p.relative_to(REC.parents[1]).as_posix(): digest(p) for p in files}
    hashes.update({p.name: digest(p) for p in out.iterdir()})
    write_json(out/'lock.json', hashes)


if __name__ == '__main__':
    if len(sys.argv) != 7:
        raise SystemExit('E042_LOCAL E044_PREDICTIONS E049_RUN E053_RUN FROZEN FRESH_OUT')
    main(*map(Path, sys.argv[1:]))
