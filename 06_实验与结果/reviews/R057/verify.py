"""R057: only the deposited receipts, relative values, horizontal tables and protocol."""
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction as Q
from math import isfinite, lcm, fsum
import csv
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / '06_实验与结果/replication/E014'
HORIZ = ROOT / '04_月球数据/next_region'
PROTOCOL = ROOT / '06_实验与结果/protocols/E014.json'
WRITE = sys.argv[1:] == ['--write']


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encoded(x):
    return (json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def export(name, data):
    if name.endswith('.csv'):
        import io
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
        payload = stream.getvalue().encode()
    else:
        payload = encoded(data)
    path = HERE / name
    if WRITE:
        path.write_bytes(payload)
    else:
        require(path.read_bytes() == payload, name + ' is not reproduced')
    print(name, len(data), sha(payload))


def read_all():
    digests = {}

    def data(p):
        b = p.read_bytes()
        digests[p.relative_to(ROOT).as_posix()] = sha(b)
        return b.decode('utf-8-sig')

    def table(name):
        return list(csv.DictReader(data(HORIZ / (name + '.csv')).splitlines()))

    cfg = json.loads(data(PROTOCOL))
    methods = cfg['methods']
    require(methods == 'plane stereo prior gs inverse joint traditional p_direct p_gs p_inverse'.split(),
            'method order')
    require((cfg['gain_gt_m'], cfg['minimum_coverage'], cfg['required_orbits'],
             cfg['nominal_disk_m'], cfg['leave_one_gt_m']) == (.01, .5, 16, 5, 0), 'protocol')
    refs = json.loads(data(SOURCE / 'references.json'))
    c = refs['continuation']
    require((refs['analysis'], refs['id'], c['id'], c['consumed']) ==
            ('E014-C', 'E014', 'E014-C', True), 'receipt status')
    require(refs['signed_at'] == 'dcc03488368a4b15d0b49a590751d392071d3fdd'
            and c['continued_at'] == '8d6fa5d537bce076cd37bfedca6e13a6dc8c1072'
            and refs['original_process'] == 'inventory_failed_before_packet_read', 'ancestry tags')
    require(sha(encoded(c)) == refs['continuation_sha256'] and
            refs['claim_sha256'] == c['original_claim_sha256'] ==
            '7b14a1ad3856e79ebb153d712f15354e2057f957ddd34d8e81b361e2da747164', 'claim')
    centers, points, edges = map(table, ['centers', 'spots', 'edges'])
    require(len(centers) == cfg['sites'] == 436, 'sites')
    require(len(points) == len(refs['references']) == refs['n'] == cfg['beams'] == 3148, 'spots')
    require(len(set(p['clock_key'] for p in points)) == len(points), 'clock')
    declared = Counter((e['kind'], e['window']) for e in edges)
    windows, spots, state, same = {}, {}, Counter(), []
    offset = 0
    frame_set, days = set(), set()
    for i, row in enumerate(centers, 1):
        key = f'{i:03}'
        r = json.loads(data(SOURCE / 'sealed' / (key + '.json')))
        b = r['binding']
        site, o = row['window'], int(row['orbit'])
        p = b['position']
        require(sha(encoded(b)) == r['signature'], key + ' binding digest')
        require(b['methods'] == methods and b['masks'] == ['common', 'fixed', 'common6']
                and b['job_sha256'] == '67c021d9295e1c1d00b8abecfd1489b54a3b475763988ccad436b836f6562b0b'
                and b['pids'] == cfg['roles']['evaluation'][:2] and b['shape'] == cfg['grid']
                and b['role'] == 'evaluation' and b['schema'] == 'E014.image-only.1'
                and b['height_unit'] == 'm' and b['axes'] == cfg['axes']
                and b['step_m'] == cfg['step_m'] and b['frame'] == cfg['frame']
                and b['reference_radius_m'] == cfg['radius_m'] and b['diameter_m'] == 5
                and b['kernel'] == 'P1-uniform-disc', key + ' binding')
        require(site not in windows and (p['site'], p['key'], p['orbit'], p['frames']) ==
                (site, key, o, int(row['frames'])), 'site')
        require((p['lat_N'], p['lon_E']) == (float(row['lat_n']), float(row['lon_e'])), 'center')
        require(p['point_keys'] == [s['key'] for s in r['spots']], 'point order')
        require(p['same_edges'] == len(r['same_edges']) == int(row['same'])
                == declared['same', site] and int(row['cross']) == declared['cross', site], 'edge counts')
        same.extend(r['same_edges'])
        status = r['result']['status']
        state[status] += 1
        windows[site] = dict(orbit=o, status=status, chosen=r['result']['chosen'],
                             east=float(row['east_m']), north=float(row['north_m']))
        valid = []
        seqs = set()
        for s in r['spots']:
            point, ref = points[offset], refs['references'][offset]
            offset += 1
            k = s['key']
            require(k not in spots and k == point['local_id'] == ref['local_id'] ==
                    f"{o}/{s['record']}/{s['spot']}" and site == ref['window'] == point['window'],
                    'key ' + k)
            require((s['lon_E'], s['lat_N']) == (float(point['lon_e']), float(point['lat_n'])), 'xy')
            seqs.add(s['record'])
            frame_set.add((o, s['record']))
            days.add(point['utc'][:10])
            for t in ('point', 'disc'):
                f = t + '_full'
                v = t + '_m'
                for mask in b['masks']:
                    z = s[mask]
                    require(len(z[v]) == (6 if mask == 'common6' else 10)
                            and all((isinstance(x, (float, int)) and isfinite(x))
                                    if z[f] else x is None for x in z[v]), 'measure ' + k)
                for small, big in [('common', 'common6'), ('common6', 'fixed'), ('common', 'fixed')]:
                    if s[small][f]:
                        require(s[big][f] and s[small][v][:6] == s[big][v][:6], 'nested ' + k)
                if s['common'][f]:
                    require(s['common'][v] == s['fixed'][v], 'same values')
            mm = ref['relative_mm']
            if s['fixed']['point_full']:
                require(type(mm) is int and ref['reason'] == '', 'relative mm')
                valid.append(mm)
            else:
                require(mm is None and ref['reason'] == 'prediction_missing', 'missing')
            s.update(mm=mm, site=site)
            spots[k] = s
        require(not valid or valid[0] == 0, 'window origin ' + site)
        require(len(seqs) == p['frames'] and min(seqs) == int(row['first_seq']), 'frame order')
        windows[site]['valid'] = len(valid)
    require(offset == len(points) and len(frame_set) == cfg['frames'] == 1015, 'inventory')
    require(Counter(x['reason'] or 'valid' for x in refs['references']) == refs['reasons'], 'reasons')
    sums, ids, err, pos = Counter(), set(), 0., 0
    for e in edges:
        a, b, site, kind = (e[k] for k in ('a', 'b', 'window', 'kind'))
        u, v = spots[a], spots[b]
        d = int(e['weight_denominator'])
        require(d > 0 and a != b and frozenset((a, b)) not in ids
                and site == u['site'] == v['site'], 'edge identity')
        ids.add(frozenset((a, b)))
        require((kind == 'same') == (u['record'] == v['record']), 'frame class')
        o = windows[site]['orbit']
        sums[kind, o] += Q(1, d)
        if kind == 'same':
            tag = same[pos]
            pos += 1
            require((tag['key_a'], tag['key_b'], tag['inv_weight'], tag['bin15']) ==
                    (a, b, d, int(e['bin15'])), 'edge order or weight')
            err = max(err, abs(tag['baseline_m'] - float(e['distance_m'])))
        e.update(o=o, d=d, frame=a.rsplit('/', 1)[0])
    require(pos == len(same) == cfg['same'] == 4202 and len(edges) - pos == cfg['cross'] == 6547,
            'edge counts')
    require(sums == {(t, o): Q(1, 16) for o in cfg['orbits'] for t in ('same', 'cross')}, 'weights')
    info = dict(receipts=len(windows), frames=len(frame_set), days=len(days), spots=len(spots),
                edges=len(edges), same=pos, statuses=state, valid_windows=sum(w['valid'] > 0
                for w in windows.values()), reasons=refs['reasons'], max_baseline_gap_m=err,
                support={m: {t: sum(s[m][t+'_full'] for s in spots.values())
                            for t in ('disc', 'point')} for m in ('fixed', 'common6', 'common')},
                reference_sha256=sha((SOURCE / 'references.json').read_bytes()),
                input_count=len(digests), input_manifest_sha256=sha(encoded(digests)),
                binding_note='signature equals hash of binding only')
    return cfg, spots, edges, windows, info


def compare(data):
    cfg, spots, edges, _, info = data
    # The unit of every integer cost is 1/H metre. No floating subtraction
    # is used in this path. A separate ordinary double calculation follows.
    H = lcm(1000, max(float(x).as_integer_ratio()[1] for s in spots.values()
                      for x in s['fixed']['disc_m'] if x is not None))
    require(H % 1000 == 0, 'unit')
    def tick(x):
        a, b = float(x).as_integer_ratio()
        require(H % b == 0, 'endpoint scale')
        return a * (H // b)

    same = [e for e in edges if e['kind'] == 'same']
    W = lcm(*(e['d'] for e in same))
    orbits = cfg['orbits']
    methods = cfg['methods']
    masks = {m: [] for m in ['common6', 'common']}
    for mask in masks:
        for e in same:
            a, b = spots[e['a']], spots[e['b']]
            if not (a[mask]['disc_full'] and b[mask]['disc_full']):
                continue
            require(a['mm'] is not None and b['mm'] is not None, 'unsupported reference')
            mm = b['mm'] - a['mm']
            av, bv = a[mask]['disc_m'], b[mask]['disc_m']
            cost = [min(5*H, abs(tick(y)-tick(x)-mm*(H//1000)))
                    for x, y in zip(av, bv, strict=True)]
            fp = [min(5., abs((y-x)-mm/1000.)) for x, y in zip(av, bv, strict=True)]
            masks[mask].append((e, cost, fp))
    checks = cfg['contrasts'] + [dict(mask='common', candidate=x, comparator=y) for x, y in
                                [('gs','prior'), ('traditional','gs'), ('traditional','prior'),
                                 ('traditional','stereo'), ('prior','stereo')]]
    results, orbit_rows, scores = {}, [], []
    for j, check in enumerate(checks):
        m, x, y = (check[k] for k in ('mask','candidate','comparator'))
        ix, iy = methods.index(x), methods.index(y)
        ident = f'{m}:{x}-{y}'
        ag = {o: Counter() for o in orbits}
        floating = {o: [] for o in orbits}
        for e, cost, fp in masks[m]:
            den, orbit = e['d'], e['o']
            wt = W // den
            cx, cy = cost[ix], cost[iy]
            ag[orbit].update(n=1, w=wt, x=wt*cx, y=wt*cy, pos=wt*max(0, cy-cx),
                             neg=wt*max(0, cx-cy))
            floating[orbit].append((fp[iy]-fp[ix])/den)
        total = sum(ag.values(), Counter())
        # Counter addition preserves nonnegative components.
        def net(row):
            return Q(row['pos']-row['neg'], H*W)
        def cost0(k):
            return Q(total[k]+5*H*(W-total['w']), H*W)
        gain = net(total)
        require(cost0('y')-cost0('x') == gain, 'integer identity')
        cov = Q(total['w'], W)
        oo = {o: (gain-net(row))*Q(16,15) for o, row in ag.items()}
        fp_gain = fsum(fsum(z) for z in floating.values())
        fp_min = min(fsum(fsum(z) for p, z in floating.items() if p != o)*16/15 for o in orbits)
        ok = cov >= Q(1,2) and all(row['n'] for row in ag.values())
        loo = min(oo.values())
        passed = ok and gain > Q(1,100) and loo > 0
        reverse = ok and gain < -Q(1,100) and max(oo.values()) < 0
        item = dict(index=j+1, pair=ident, registered=j<7, count=total['n'], coverage=float(cov),
                    covered_orbits=sum(row['n']>0 for row in ag.values()), candidate_R_m=float(cost0('x')),
                    comparator_R_m=float(cost0('y')), gain_mm=float(gain*1000),
                    gross_plus_mm=1000*total['pos']/(H*W), gross_minus_mm=1000*total['neg']/(H*W),
                    loo_min_mm=float(1000*loo), loo_max_mm=float(1000*max(oo.values())),
                    worst_drop=min(oo, key=oo.get), positive_orbits=sum(net(t)>0 for t in ag.values()),
                    negative_orbits=sum(net(t)<0 for t in ag.values()),
                    gain_gt_10mm=gain>Q(1,100), all_loo_positive=loo>0,
                    numeric_pass=passed, reverse_pass=reverse,
                    double_mm=fp_gain*1000, double_loo_min_mm=fp_min*1000,
                    double_pass=ok and fp_gain>.01 and fp_min>0)
        scores.append(item)
        results[ident] = dict(coverage=str(cov), gain_m=str(gain), excess_m=str(gain-Q(1,100)),
                              loo_min_m=str(loo), loo_m={o:str(q) for o,q in oo.items()})
        for o, row in ag.items():
            orbit_rows.append(dict(pair=ident, orbit=o, n=row['n'], coverage=16*row['w']/W,
                                   within_mm=float(net(row)*16000), contribution_mm=float(net(row)*1000),
                                   plus_mm=1000*row['pos']/(H*W), minus_mm=1000*row['neg']/(H*W),
                                   loo_mm=float(1000*oo[o])))
    info.update(unit_per_m=H, weight_lcm=W, numeric_secondary=all(r['numeric_pass'] for r in scores[1:7]),
                exact=results)
    export('strict.json', info)
    export('pairs.csv', scores)
    export('orbits.csv', orbit_rows)
    for row in scores:
        print(row['pair'], row['count'], *(round(row[k], 6) for k in
              ['coverage','gain_mm','loo_min_mm','loo_max_mm']), row['positive_orbits'],row['numeric_pass'])
    return scores


if __name__ == '__main__':
    require(sys.argv[1:] in ([], ['--write']), 'usage: verify.py [--write]')
    compare(read_all())
