"""只查投送的复用与空间集中；不按扫描或标签改变胜者。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from inputs import (PAIRS, TMP, RAW, FB, ROWS, W, need)
from reference import verify, reference, output


def main():
    verify()
    rows = []
    for pair in PAIRS:
        q, ref, _, s, _, regions = reference(pair)
        with np.load(RAW/f'{pair}.npz') as first, np.load(TMP/f'ray/{pair}.npz') as second:
            for m in 'NWP':
                d = first[m]
                v = second['winner'+m].ravel()
                chosen = q & ~np.isfinite(s) & np.isfinite(d)
                good = abs(FB/d-ref) < .05
                for zone in ('lower', 'band', 'other', 'full'):
                    for group, mask in [('filled', chosen), ('hit', chosen & good)]:
                        use = mask & regions[zone]
                        a, freq = np.unique(v[use], return_counts=True)
                        need(not (a < 0).any(), 'source id')
                        band = np.bincount(np.flatnonzero(use)//(W*64), minlength=6)
                        rows.append(dict(pair=pair, zone=zone, method=m, subset=group,
                                         n=int(use.sum()), distinct=len(a),
                                         max_uses=int(freq.max(initial=0)),
                                         **{f'band{k}': int(n) for k, n in enumerate(band)}))
    output('reuse.csv', rows)


if __name__ == '__main__':
    main()
