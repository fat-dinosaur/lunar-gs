"""Reproduce the R242 test and conditional decompositions from small tables only."""
from pathlib import Path
from itertools import product
from math import fsum, isclose
import csv
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
E49 = HERE.parents[1] / 'records/E049'
PAIRS = tuple(f'{k}_{a}' for k in 'ABC' for a in (30, 270))
ARMS = ('zero', 'M')
TARGET = {'sgbm': 'fine', 'photo': 'all'}
METHODS = ('center', 'depth', 'disparity', 'plane', 'local')
FAMILY = ('fine', 'mid', 'gross')
EDGE = ('jump', 'smooth', 'unknown')
COUNTS = ('n', 'orig20', 'lt20', 'keep20', 'new20', 'orig_gross',
          'gross', 'remain_gross', 'new_gross')


def require(test, message):
    if not test:
        raise ValueError(message)


def close(x, y):
    require(isclose(x, y, rel_tol=1e-11, abs_tol=1e-9), (x, y))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checked_table(path, fields):
    index = {}
    with path.open(encoding='utf8', newline='') as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in fields)
            require(key not in index, 'duplicate '+str(key))
            index[key] = row
    return index


def emit(path, rows):
    with path.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read_checked():
    receipt = read(HERE / 'receipt.json')
    predictions = read(HERE / 'predictions.json')
    for group in (receipt['source'], receipt['tables'], predictions['source']):
        for name, expected in group.items():
            require(sha(HERE / name) == expected, name)
    require(sha(E49 / 'manifest.json') == receipt['original_manifest'], 'E049 manifest')
    require(sha(E49 / 'trials.csv') == read(E49 / 'manifest.json')['outputs']['trials.csv'],
            'E049 trials')
    keys = ('pair', 'init', 'state')
    trials = checked_table(HERE / 'trials.csv', (*keys, 'layer', 'method'))
    strata = checked_table(HERE / 'strata.csv', (*keys, 'layer', 'edge', 'high'))
    cov = checked_table(HERE / 'coverage.csv', keys)
    old = checked_table(E49 / 'trials.csv', ('pair', 'init', 'view', 'mode', 'layer'))
    require((len(trials), len(strata), len(cov)) == (840, 432, 24), 'inventory')
    for ident in product(PAIRS, TARGET, ARMS):
        key, init, arm = ident
        fixed = int(cov[ident]['fixed'])
        require(fixed == int(cov[ident]['covered']), 'unsupported')
        cells = [strata[(*ident, *cell)] for cell in product(FAMILY, EDGE, '01')]
        require(sum(int(r['n']) for r in cells if r['high'] == '1') ==
                int(cov[ident]['high']), 'high')
        for r in cells:
            for other in ('center', 'depth'):
                close(float(r['plane_'+other+'_mm']),
                      (float(r['plane_sum_mm']) - float(r[other+'_sum_mm'])) / fixed)
        for layer in ('all', *FAMILY, *EDGE):
            part = [r for r in cells if layer in ('all', r['layer'], r['edge'])]
            n = sum(int(r['n']) for r in part)
            if layer == 'all':
                require(n == fixed, 'fixed')
            for method in METHODS:
                r = trials[(*ident, layer, method)]
                require(int(r['n']) == n, 'n')
                require(int(r['keep20']) + int(r['new20']) == int(r['lt20']), '20 mm')
                require(int(r['remain_gross']) + int(r['new_gross']) == int(r['gross']), '1 m')
                close(n * float(r['mae_mm'] or 0), fsum(float(v[method+'_sum_mm']) for v in part))
                if layer == 'all':
                    for field in COUNTS:
                        for split in (FAMILY, EDGE):
                            require(sum(int(trials[(*ident, s, method)][field]) for s in split) ==
                                    int(r[field]), 'count partition')
                if method in ('center', 'depth'):
                    view = 'center' if method == 'center' else 'read'
                    mode = 'raw' if (arm, method) == ('zero', 'center') else arm
                    src = old[(key, init, view, mode, layer)]
                    require(int(src['n']) == n, 'old count')
                    if n:
                        close(float(r['mae_mm']), 1000*float(src['mae']))
                        require(all(r[k] == src[k] for k in COUNTS if k != 'new20'), 'old tails')
    return trials, strata, cov, predictions


def contrasts(t, init, state, layer):
    ans = []
    for unit in (*PAIRS, 'equal', 'pooled'):
        keys = PAIRS if unit not in PAIRS else (unit,)
        metrics = {}
        for method in METHODS:
            rows = [t[k, init, state, layer, method] for k in keys]
            n = sum(int(r['n']) for r in rows)
            weights = [int(r['n']) if unit == 'pooled' else 1 for r in rows]
            metrics[method+'_mm'] = fsum(w*float(r['mae_mm']) for w, r in zip(weights, rows))/sum(weights)
        diff = metrics['depth_mm'] - metrics['center_mm']
        gain = metrics['depth_mm'] - metrics['plane_mm']
        ans.append(dict(init=init, state=state, layer=layer, unit=unit, n=n, **metrics,
                        excess_mm=diff, removed_mm=gain, fraction=gain/diff if diff > 0 else None))
    return ans


def b30(part, init, state, region):
    rows = [r for r in part.values() if (r['pair'], r['init'], r['state']) == ('B_30', init, state)
            and region in ('all', r['layer'])]
    n = sum(int(r['n']) for r in rows)
    for field, values in (('edge', EDGE), ('high', '01')):
        for val in values:
            sub = [r for r in rows if r[field] == val]
            sums = {k: fsum(float(r[k+'_sum_mm']) for r in sub)/n for k in METHODS}
            yield dict(init=init, state=state, region=region, partition=field, group=val,
                       n=sum(int(r['n']) for r in sub), denominator=n,
                       depth_center_mm=sums['depth']-sums['center'],
                       plane_center_mm=sums['plane']-sums['center'],
                       plane_depth_mm=sums['plane']-sums['depth'],
                       disparity_depth_mm=sums['disparity']-sums['depth'],
                       plane_disparity_mm=sums['plane']-sums['disparity'])


def build(output):
    t, strata, cov, pred = read_checked()
    output.mkdir(parents=True)
    diagnostics = [block[a] for block in pred['blocks'].values() for a in ARMS]
    require(len(diagnostics) == 144, 'incomplete replay')
    maxes = ('radius', 'condition_bound', 'weight_error', 'color_error',
             'depth_relative', 'disparity_relative')
    totals = ('kernels', 'terms', 'flat_kernels', 'n', 'uncovered', 'flat', 'nonpositive',
              'local_singular', 'local_invalid', 'mean_bad', 'plane_bad')
    summary = dict(replay_max={k: max(r[k] for r in diagnostics) for k in maxes},
                   replay_sum={k: sum(r[k] for r in diagnostics) for k in totals},
                   primary={}, scored={})
    compare, partitions = [], []
    for init, arm in product(TARGET, ARMS):
        for layer in ('all', *FAMILY):
            result = contrasts(t, init, arm, layer)
            compare.extend(result)
            if layer in ('fine', 'all'):
                partitions.extend(b30(strata, init, arm, layer))
            if layer == TARGET[init] and arm == 'zero':
                row = result[-2]
                rate = row['fraction']
                limit = row['depth_mm'] - .6*row['excess_mm']
                summary['primary'][init] = dict(**row, limit_mm=limit,
                                                passed=rate is not None and rate >= .60)
        by_state = summary['scored'][init+'_'+arm] = {}
        for k in ('q', 'fixed', 'covered', 'high', *totals[5:]):
            by_state[k] = sum(int(cov[key, init, arm][k]) for key in PAIRS)
        for m in METHODS:
            by_state[m] = {k: sum(int(t[key, init, arm, 'all', m][k]) for key in PAIRS)
                           for k in COUNTS}
    summary['joint_pass'] = all(r['passed'] for r in summary['primary'].values())
    emit(output / 'contrast.csv', compare)
    emit(output / 'B30.csv', partitions)
    (output / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True,
                                       allow_nan=False)+'\n', encoding='utf8', newline='\n')
    print(summary['primary'])


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('archive.py NEW_FOLDER')
    build(Path(sys.argv[1]))
