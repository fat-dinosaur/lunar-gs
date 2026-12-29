"""R294 验锁。预测包逐字节核对，元数据逐字段核对。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from inputs import (ROOT, REC, HERE, TMP, LAB, POL, PAIRS, START, ROWS, MODES, SIZE, W,
                    RAW, FACT, gate42, other, check, load, need)
from votes import OLD

PUBLISHED = REC/'E058'
RUN = LAB/'e58/run'
PIN = '0989a52d1f8d6fb979fe259d72bb6cb83b3b804f993eeb9bd14477fc11640d55'
FROZEN = 'd7a61827989c9fb7b8b5be8618208cc952fd1ce6f5c773397392179d621bc8da'
ORDER = 'WNPZGU'


def gate():
    gate42()
    check(HERE/'frozen.json', FROZEN)
    first = load(HERE/'frozen.json')
    for f, sha in first['hashes'].items():
        check(TMP/f, sha)
    for folder in (RUN, PUBLISHED):
        check(folder/'predictions.json', PIN)
    check(REC/'E057/predictions.json', OLD)
    old = load(REC/'E057/predictions.json')['blocks']
    obj = load(PUBLISHED/'predictions.json')
    cfg, rows = obj['settings'], obj['blocks']
    need(load(RUN/'settings.json') == cfg, 'settings')
    need(cfg['proposals'] == list(ORDER) and cfg['fields'] == ['local','other','shift'], 'roles')
    for rel, sha in cfg['code'].items():
        check(ROOT/rel, sha)
    need(set(rows) == set(PAIRS) | {f'{p}_{k}' for p in PAIRS for k in START}, 'roster')
    for pair in PAIRS:
        m = rows[pair]
        need(load(RUN/(pair+'.json')) == m, 'pair receipt')
        need((m['key'], m['donor'], m['pose_B']) ==
             (pair, other(pair), '270' if pair.endswith('_30') else '30'), 'direction')
        for k in START:
            tag = f'{pair}_{k}'
            r = rows[tag]
            need(load(RUN/(tag+'.json')) == r, 'block receipt')
            need((r['key'], r['top'], r['n']) == (pair, k, old[tag]['n']), 'band')
            check(RUN/(tag+'.npz'), r['sha256'])
            check(LAB/f'e57/run/{tag}.npz', old[tag]['sha256'])
    return rows


def check_missing(rows):
    table = {}
    support = {m: 0 for m in MODES}
    missing = 0
    for pair in PAIRS:
        with np.load(POL/f'run/inputs/{pair}.npz') as z:
            ok = z['valid_left'][ROWS].ravel()
        with np.load(FACT/f'{pair}.npz') as z:
            empty = ~np.isfinite(z['S'])
        need(np.all(ok[empty]), 'invalid source at hole')
        with np.load(RAW/f'{pair}.npz') as f:
            flags = {m: np.isfinite(f[m]) for m in MODES}
        for j, top in enumerate(START):
            tag = f'{pair}_{top}'
            cut = slice(j*64*W, (j+1)*64*W)
            take = empty[cut] & ok[cut]
            require = rows[tag]
            n = int(take.sum())
            hits = {m: int((ind[cut] & take).sum()) for m, ind in flags.items()}
            table[tag] = dict(n=n, **hits)
            need(n == require['missing'] and n+require['n'] == 64*W, 'missing '+tag)
            need(hits == require['on_missing'], 'on_missing '+tag)
            missing += n
            for key, v in hits.items():
                support[key] += v
    need(dict(n=missing, coverage=support) == load(PUBLISHED/'summary.json')['missing'], 'summary')
    return table


if __name__ == '__main__':
    data = check_missing(gate())
    print('OK', len(data), 'receipts', {k: sum(row[k] for row in data.values()) for k in data['A_30_80']})
