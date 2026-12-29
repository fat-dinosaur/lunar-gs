"""旧 S 缺测评估。按同一地址划分准确、其余米内、超米、仍空。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from inputs import (TMP, RAW, FACT, PAIRS, MODES, FB, W, SIZE, coordinate, need, save)
from votes import supply
from reference import AT, ROI, output, verify, reference


def cast(v):
    return int(np.count_nonzero(v))


def pack(mask):
    return {k: cast(v) for k, v in mask.items()}


def add(out, key, row):
    values = out.setdefault(key, {})
    for k, v in row.items():
        values[k] = values.get(k, 0)+v


def offer(pop, err, disp):
    valid = pop & np.isfinite(err)
    e, d = err[valid], disp[valid]
    hit = cast(e < .05)
    bad = cast(e > 1)
    return dict(holes=cast(pop), provided=len(e), hit50=hit, other_le1=len(e)-hit-bad,
                over1=bad, empty=cast(pop)-len(e), onepx=cast(d <= 1),
                sum_m=float(e.sum()), sum_px=float(d.sum()))


def report(table, name, columns):
    rows = [dict(zip(columns, key), **values) for key, values in sorted(table.items())]
    output(name+'.csv', rows)


def example(pair, addr, mode, d, close, count, winner):
    x, y = coordinate(addr)
    return dict(pair=pair, mode=mode, x=int(x), y=int(y), count=int(count[addr]),
                winning_O_xy=[int(winner[addr] % W), int(winner[addr] // W)],
                front_px=float(d[addr]), nearest_radius_px=float(close[addr]))


def main():
    verify()
    pop, risks, conflicts, tails, witnesses = {}, {}, {}, {}, {}
    repeat, previous = [], {}
    for pair in PAIRS:
        q, z, dr, old, _, regions = reference(pair)
        hole = ~np.isfinite(old)
        frame = q & hole
        with np.load(RAW/f'{pair}.npz') as raw:
            proposals = {m: raw[m] for m in MODES}
        with np.load(FACT/f'{pair}.npz') as f:
            filt = supply(proposals['N'], f['CN'], f['DN'])
        core = filt['N']
        any6 = np.logical_or.reduce([np.isfinite(j) for j in proposals.values()])
        all6 = np.logical_and.reduce([np.isfinite(j) for j in proposals.values()])
        need(np.array_equal(core, np.isfinite(proposals['G'])) and
             np.array_equal(core, np.isfinite(proposals['U'])), 'N/G/U support')
        # 记录同站、两灯相同左格重复的规模。无按答案合并操作。
        if pair.endswith('_30'):
            previous = dict(hole=frame, fill=frame & core, lower=regions['lower'])
        else:
            need(np.array_equal(previous['lower'], regions['lower']), 'station masks')
            for k, label in regions.items():
                a = label & frame & previous['hole']
                repeat.append(dict(station=pair[0], zone=k, both_missing_q=cast(a),
                                   both_N=cast(a & core & previous['fill']),
                                   only30_N=cast(a & ~core & previous['fill']),
                                   only270_N=cast(a & core & ~previous['fill'])))
        for zone, loc in regions.items():
            m = loc & hole
            sizes = pack(dict(full=loc, holes=m, hole_roi=m & ROI,
                              hole_q=m & q, old_q=loc & q & ~hole, N_full=m & core,
                              N_outside=m & core & ~ROI, N_noq=m & core & ROI & ~q,
                              N_q=m & core & q, any6=m & q & any6, all6=m & q & all6,
                              P_only=m & q & ~core & np.isfinite(proposals['P']),
                              N_notP=m & q & core & ~np.isfinite(proposals['P'])))
            for p in (pair, 'sum'):
                add(pop, (p, zone), sizes)
        for name in (*MODES, 'B', 'K', 'BK'):
            d = proposals[name] if name in MODES else np.where(filt[name], proposals['N'], np.nan)
            err, px = abs(FB/d-z), abs(d-dr)
            for zone, loc in regions.items():
                selector = loc & frame
                row = offer(selector, err, px)
                for p in (pair, 'sum'):
                    add(risks, (p, zone, name, 'own'), row)
                if name in MODES:
                    add(risks, ('sum', zone, name, 'six'), offer(selector & all6, err, px))
                if name == 'N':
                    e = err[selector & core]
                    tails[pair+'/'+zone] = ([float(v) for v in np.quantile(e, [.5, .95, 1.])]
                                            if e.size else None)
        with np.load(RAW/f'{pair}.npz') as raw:
            for mode in 'NPWZ':
                d, count = proposals[mode], raw['count'+mode]
                hit = count > 0
                multi = count > 1
                for group, domain in [('all', np.ones(SIZE, bool)), ('hole', hole),
                                      ('scored', q & ~hole), ('hole_q', frame),
                                      ('ground_hole_q', frame & regions['lower']),
                                      ('non_hole_q', frame & regions['other'])]:
                    j = domain & hit
                    val = dict(rows=cast(domain), supplied=cast(j), events=int(count[j].sum()),
                               multi=cast(j & multi))
                    if mode in 'NP':
                        near, close = raw['near'+mode], raw['closest'+mode]
                        delta = abs(d-close)
                        val.update(dict(front_events=int(near[j].sum()), multiple_front=cast((near > 1) & j),
                                        different=cast((delta > 1e-8) & j),
                                        beyond1px=cast((delta > 1) & j)))
                        if group in ('all', 'hole_q'):
                            key = mode+'/'+group
                            if key not in witnesses and np.any(j & (delta > 1)):
                                i = np.flatnonzero(j & (delta > 1))[0]
                                witnesses[key] = example(pair, i, mode, d, close, count, raw['winner'+mode])
                        if group == 'hole_q':
                            for zone in ('full', 'lower', 'other'):
                                alt = offer(frame & regions[zone], abs(FB/close-z), abs(close-dr))
                                add(risks, ('sum', zone, mode+'_radial', 'same'), alt)
                    else:
                        val.update(dict.fromkeys(('front_events','multiple_front','different','beyond1px'), 0))
                    for p in (pair, 'sum'):
                        add(conflicts, (p, group, mode), val)
    for (_, _, mode), r in conflicts.items():
        if mode in 'WZ':
            for field in ('front_events','multiple_front','different','beyond1px'):
                r[field] = ''
    report(pop, 'population', ('pair','zone'))
    report(risks, 'fill', ('pair','zone','method','domain'))
    report(conflicts, 'conflicts', ('pair','domain','method'))
    output('repeat.csv', repeat)
    save(AT/'details.json', dict(quantile_m=tails, conflicts=witnesses))
    for zone in ('full', 'lower', 'band', 'other', 'unresolved'):
        print(zone, risks['sum', zone, 'N', 'own'])


if __name__ == '__main__':
    main()
