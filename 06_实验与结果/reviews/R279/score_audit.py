"""从独立票及两种输入构造全表；逐键比较 144 行，不运行作者评分器。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from collections import Counter
import numpy as np
from locked import LAB, RUN, TMP, require, load, save
from account import tally, aggregate, primary
from compare import MODES, STATES, after_gate, get_matched


def frozen(key, pool, n):
    with np.load(RUN / (key+'.npz')) as f:
        evidence = f['evidence'][:, 'tp'.index(pool)]
        require(len(evidence) == n, 'evidence length')
        return {m: evidence[:, :, i] for i, m in enumerate(MODES)}


def fresh(key, pool, n):
    return get_matched(key, pool, n)[1]


class Table:
    def __init__(self):
        self.rows = {}

    def accept(self, b, pair, start, pool, scores, info):
        groups, sup, actions, margin, errors = info
        e, en, d, dn = errors
        q = b['score']
        name = f'{pair}_{start}'
        with np.load(TMP / 'matched' / f'{name}_{pool}.npz') as a:
            left, right = a['g0'], a['g1']
        require(np.array_equal(sup['geo'], (left >= 7) & (right >= 7)), 'eligibility')
        has, same = sup['has'], sup['common']
        picture = {m: np.isfinite(md) for m, md in margin.items()}
        rescued = abs(b['photo']-b['zr']) <= 1
        tags = {tag: groups[local] for tag, local in {
            'all': 'all', 'fine': 'fine', 'mid': 'mid', 'gross': 'big', 'big': 'wide',
            'good_raw': 'good', 'rescue': 'fix', 'bad': 'bad', 'other': 'rest',
            'harm': 'hurt', 'possible': 'recover'}.items()}
        tags.update(rescued=groups['big'] & rescued, both=groups['big'] & ~rescued,
                    eligible=sup['geo'], common=same, alt=has,
                    photo_common=picture['D'] & picture['F'])
        for number in range(1, int(b['block'].max())+1):
            mask = b['block'] == number
            tags['blob_%d_%d' % (b['y'][mask].min(), b['x'][mask].min())] = mask
        # 评分文件的 unrated 仅限横向 ROI 内。
        off = (400 <= b['x']) & (b['x'] < 1904) & ~q
        extra = dict(unrated=int(off.sum()), unrated_h=int((off & actions['H']).sum()),
                     unrated_alt=int((off & has).sum()), unrated_g=int((off & actions['G']).sum()))
        # 按条带先求和，之后按键合并，与全对拼接后求和顺序不同。
        diag = dict(available=has, eligible=sup['geo'], common=same, best_one=np.minimum(d, dn) <= 1)
        totals = dict(best_px=np.minimum(d, dn))
        for prefix, code in (('base_', left), ('alt_', right), ('s_', np.minimum(left, right))):
            for i, token in enumerate(STATES):
                diag[prefix+token] = code == i
        for mode in MODES:
            diag['image_'+mode] = picture[mode]
            diag['support_'+mode] = sup['ok'+mode]
            if mode != 'X':
                diag['ahead_'+mode] = same & (margin[mode] > 0)
                diag['gain_'+mode] = same & (margin[mode] > margin['D'])
                diag['flip_'+mode] = diag['ahead_'+mode] & (margin['D'] <= 0)
        selected = {m: actions[m] for m in ['G', 'H', 'HF', 'HD', *MODES]}
        selected.update(raw=actions['S'], T0=actions['T0D'], alt=has, oracle=actions['oracleZ'])
        for m, flag in selected.items():
            z, px = np.where(flag, en, e), np.where(flag, dn, d)
            if m not in ('oracle', 'alt'):
                diag['common_'+m] = flag & same
            for attr, test in dict(choose=flag, gross=z > 1, one=px <= 1,
                                   rescued=(e > 1) & (z <= 1), added=(e <= 1) & (z > 1),
                                   near=z < .05, better=z < e).items():
                diag[attr+'_'+m] = test
            totals['error_'+m], totals['pixel_'+m] = z, px
        for group, tag in tags.items():
            idx = np.flatnonzero(q & tag)
            row = {k: v if group == 'all' else 0 for k, v in extra.items()}
            row['n'] = len(idx)
            row.update({k: int(np.count_nonzero(v[idx])) for k, v in diag.items()})
            row.update({k: float(np.sum(v[idx])) for k, v in totals.items()})
            aggregate(self.rows, (pair, pool.upper(), group), row)

    def diff(self):
        original = load(LAB / 'e57/scores.json')['rows']
        fields, counts = set(), Counter()
        misses = []
        max_err = {'depth_m': 0., 'px': 0.}
        for row in original:
            key = tuple(row.pop(field) for field in ('pair', 'pool', 'layer'))
            require(key not in fields and key in self.rows, 'bad or repeated row '+str(key))
            fields.add(key)
            mine = self.rows[key]
            require(mine.keys() == row.keys(), 'column structure')
            for k, a in mine.items():
                b = row[k]
                if type(a) is int:
                    counts['integer'] += 1
                    ok = type(b) is int and a == b
                else:
                    unit = 'depth_m' if k.startswith('error_') else 'px'
                    counts[unit] += 1
                    max_err[unit] = max(max_err[unit], abs(a-b))
                    ok = abs(a-b) <= 1.e-8  # 每行是误差总和
                if not ok:
                    misses.append([*key, k, a, b])
        require(fields == set(self.rows), 'extra rows')
        return dict(rows=len(fields), fields=dict(counts), max_abs=max_err, mismatches=misses)


if __name__ == '__main__':
    after_gate()
    report = {}
    for name, provider in (('archive', frozen), ('recalculated', fresh)):
        table = Table()
        ledger = tally(provider, table.accept)
        save(TMP / (name+'.json'), ledger)
        report[name] = table.diff()
        report[name]['primary'] = primary(ledger)
        print(name, report[name]['fields'], report[name]['max_abs'],
              len(report[name]['mismatches']), report[name]['mismatches'][:5], flush=True)
    save(TMP / 'audit.json', report)
