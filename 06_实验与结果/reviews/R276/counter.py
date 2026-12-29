"""R276. Run without arguments for the public summary checks (standard library)."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path, lf=True):
    b = path.read_bytes()
    return sha256(b.replace(b'\r\n', b'\n') if lf else b).hexdigest()


def table(name):
    with (HERE/name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def base():
    main = read(HERE/'lock.json')
    for name, expected in main['sha256'].items():
        need(digest(HERE/name) == expected, name)
    pred = ROOT/'05_算法代码'/'polar_init'/'predict.py'
    need(digest(pred) == main['peaks_sha256'], 'E044')
    manifest = HERE.parents[1]/'records'/'E044'/'predictions.json'
    need(digest(manifest) == main['manifest'], 'image inputs')
    seed = read(HERE.parent/'R267'/'freeze.json')['files']['B_270_seed.npz']
    need(seed == main['seed'], 'source seed')
    return main, read(manifest)['views']


def rects(u, v, d):
    # Membership via intervals instead of shifting right coordinates.
    parts = [(r['name'], *map(int, list(r.values())[1:])) for r in table('parts.csv')]
    result = []
    for w in [0, 4, 8]:
        hist = [0]*368
        counts = {k: 0 for k in ['left', 'right', 'both', 'paired', 'far', 'exclusive',
                                 'minus32', 'plus32']}
        blocks, hitblocks, exblocks = set(), set(), set()
        for x, y, disp in zip(u.tolist(), v.tolist(), d.tolist()):
            intervals = []
            right = False
            allowed = set()
            for _, row0, row1, a, b, lo, hi in parts:
                if not row0-w <= y <= row1+w:
                    continue
                l, r = x-hi-w, x-lo+w
                right |= l <= disp <= r
                if a-w <= x <= b+w:
                    intervals.append((l, r))
                    allowed.update(range(max(64, l), min(367, r)+1))
            for z in allowed:
                hist[z] += 1
            far = bool(allowed) and min(allowed) <= 192
            left = bool(intervals)
            pair, minus, plus = [any(l <= test <= r for l, r in intervals)
                                 for test in (disp, disp-32, disp+32)]
            ex = pair and not far
            block = (x//16, y//16)
            blocks.add(block)
            if pair:
                hitblocks.add(block)
            if ex:
                exblocks.add(block)
            for field, ok in zip(counts, (left, right, left and right, pair, far, ex, minus, plus)):
                counts[field] += int(ok)
        counts.update(blocks=len(blocks), paired_blocks=len(hitblocks), exclusive_blocks=len(exblocks))
        ref = next(t for t in table('pairs.csv') if t['group'] == 'high' and int(t['margin']) == w)
        need(all(counts[k] == int(ref[k]) for k in counts), 'interval replay')
        row = dict(margin=w, paired=counts['paired'], exclusive=counts['exclusive'])
        for kind, lo, hi in [('all', 64, 367), ('low', 64, 192), ('high', 256, 367)]:
            t = max(range(lo, hi+1), key=hist.__getitem__)
            row[kind] = [t, hist[t]]
        result.append(row)
    return result


def lines(cam, u, v, d):
    # Walk rows and both eye profiles independently, before inspecting candidate disparities.
    refs = [t for t in table('line.csv') if t['shift'] == '0']
    records, pooled = {}, []
    for edge, ref in zip(table('edges.csv'), refs, strict=True):
        name = edge['name']
        need(name == ref['name'], 'edge order')
        if edge['group'] != 'device':
            continue
        a, b, xl, yl, xr, yr, sign = map(int, list(edge.values())[2:])
        obs, tied = [], []
        hits = 0
        for y in range(a, b+1):
            step = (y-a)/(b-a)

            def search(eye, p, q):
                mid = int(p+(q-p)*step+.5)
                row = cam[eye][y]
                scores = [sign*(int(row[j+2])-int(row[j-2])) for j in range(mid-5, mid+6)]
                return max(scores), mid-5+scores.index(max(scores))

            sl, l = search('left', xl, yl)
            sr, r = search('right', xr, yr)
            if min(sl, sr) < 10:
                continue
            obs.append(l-r)
            mask = (v == y) & (abs(u-l) <= 4)
            hits += int(mask.sum())
            if mask.any():
                tied.append((l-r, median(d[mask].tolist())))
        need(len(obs) == int(ref['valid']) and median(obs) == float(ref['median_d']), name)
        records[name] = dict(detected=len(obs), links=hits, rows=len(tied))
        pooled.extend(tied)
        records[name]['data'] = tied
    constant = median(i for i, _ in pooled)
    records['pooled'] = dict(rows=len(pooled), data=pooled, constant=constant)
    for row in records.values():
        tied = row.pop('data')
        if not tied:
            continue
        delta = [j-i for i, j in tied]
        row.update(med_line=median(i for i, j in tied), med_seed=round(median(j for i, j in tied), 6),
                   bias_median=round(median(delta), 6), median_abs=round(median(map(abs, delta)), 6),
                   inside4=sum(abs(a) <= 4 for a in delta), sum_abs=round(sum(map(abs, delta)), 6),
                   constant_abs=sum(abs(i-constant) for i, _ in tied))
    return records


def cross(src, info, source, u, v, d):
    # Sufficient statistics over raw integers, then float64 only for the normalized ratio.
    import numpy as np
    rows = []
    for dest in ('A', 'C'):
        target = camera(src, info, dest+'_270')
        masks = []
        row = dict(dest=dest)
        for eye, x in [('left', u), ('right', np.floor(u+.5-d).astype(int))]:
            i = v[:, None, None]+np.arange(-8, 9)[None, :, None]
            j = x[:, None, None]+np.arange(-8, 9)[None, None, :]

            def value(cam, a, b):
                need(cam['valid_'+eye][i+a, j+b].all(), 'valid')
                p = cam[eye][i+a, j+b].reshape(len(x), -1).astype(np.int64)
                total = p.sum(1)
                energy = 289*(p*p).sum(1)-total**2
                need(np.all(energy > 0), 'energy')
                return p, total, energy

            a, sa, ea = value(source, 0, 0)
            mask = np.zeros(len(x), bool)
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    b, sb, eb = value(target, dr, dc)
                    num = 289*(a*b).sum(1)-sa*sb
                    mask |= num >= .75*np.sqrt(ea.astype(float)*eb)
            masks.append(mask)
            row[eye] = int(mask.sum())
        row['both'] = int((masks[0] & masks[1]).sum())
        rows.append(row)
    return rows


def camera(src, info, key):
    import numpy as np
    path = src/'inputs'/(key+'.npz')
    need(digest(path, lf=False) == info[key]['input_sha256'], key)
    with np.load(path, allow_pickle=False) as p:
        return {k: p[k] for k in ('left', 'right', 'valid_left', 'valid_right')}


def compute(src, out):
    import numpy as np
    main, info = base()
    path = out/'B_270_seed.npz'
    need(digest(path, lf=False) == main['seed'], 'seed')
    with np.load(path, allow_pickle=False) as f:
        crop = f['seed'][307:563, 430:684]
    y, x = np.where(crop >= 256)
    d = crop[y, x].astype(float)
    x += 430
    y += 307
    need(len(d) == 1983, 'support')
    report = dict(script=digest(HERE/'counter.py'), plan=digest(HERE/'STRESS.md'),
                  main=digest(HERE/'lock.json'), constants=rects(x, y, d),
                  lines=lines(camera(src, info, 'B_30'), x, y, d),
                  relaxed=cross(src, info, camera(src, info, 'B_270'), x, y, d))
    verify(report)
    with (out/'stress.json').open('x', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+'\n')


def verify(report):
    main, _ = base()
    for k, name in [('script', 'counter.py'), ('plan', 'STRESS.md'), ('main', 'lock.json')]:
        need(report[k] == digest(HERE/name), name)
    for joint in table('joint.csv'):
        rows = [r for r in table('fixed.csv') if r['sun'] == joint['sun']]
        need(len(rows) == 11 and int(joint['valid_both']) == 1983, 'joint coverage')
        for r in rows:
            n, valid, strict, loose = map(int, [r[k] for k in ('n', 'both_valid', 'exact', 'loose')])
            need(0 <= strict <= loose <= valid == n == 1983, 'known windows')
            if r['dest'] == 'self':
                need(loose == n, 'positive')
            elif r['dx'] == r['dy'] == '0':
                need(strict == loose == 0, 'detected')
                if r['sun'] == '270':
                    control = next(t for t in report['relaxed'] if t['dest'] == r['dest'])
                    need((control['left'], control['right'], control['both']) ==
                         (int(r['loose_L']), int(r['loose_R']), loose), 'sum replay')
        need(int(joint['possible']) == 0, 'possible support')
    for row in report['constants']:
        ref = next(t for t in table('pairs.csv') if t['group'] == 'high'
                   and int(t['margin']) == row['margin'])
        n, p, low, unique = map(int, [ref[k] for k in ('n', 'paired', 'far', 'exclusive')])
        need(p == row['paired'] and unique == row['exclusive'], 'paired')
        need(0 <= p-low <= unique <= p <= n and unique+low <= n, 'overlap')
        need(row['low'][1] <= low and max(row['low'][1], row['high'][1]) <= row['all'][1] <= n,
             'constant')
    for r in table('line.csv'):
        n, keep = int(r['n']), int(r['valid'])
        need(0 <= keep <= n and (2*keep >= n) == bool(int(r['readable'])), r['name'])
        if keep:
            need(abs(main['fb_px_m']/float(r['median_d'])-float(r['z_m'])) <= .00000051, 'depth')
    parts = [v for k, v in report['lines'].items() if k != 'pooled']
    pooled = report['lines']['pooled']
    for field in ('rows', 'inside4', 'sum_abs', 'constant_abs'):
        need(abs(sum(p.get(field, 0) for p in parts)-pooled[field]) < 1.e-5, field)
    print('R276 public checks OK', pooled)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        verify(read(HERE/'stress.json'))
    else:
        compute(*map(Path, sys.argv[1:]))
