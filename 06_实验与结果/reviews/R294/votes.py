"""按原位的条件排序和缺测处的无旧值诊断分离，不读扫描。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from inputs import W, SIZE, START, RAW, FACT, LAB, REC, TMP, PAIRS, MODES, need, check, load, save

OLD = 'b58294f0ae42729e678c618f8d50b0b960f1f8dc932a7e72b8dd284df83f3ef9'


def conflict(pair, old):
    check(REC/'E057/predictions.json', OLD)
    blocks = load(REC/'E057/predictions.json')['blocks']
    answer = np.zeros(SIZE, bool)
    for j, top in enumerate(START):
        tag = f'{pair}_{top}'
        f = LAB/f'e57/run/{tag}.npz'
        check(f, blocks[tag]['sha256'])
        with np.load(f) as z:
            a = z['ids']+(j*64-16)*W
            need(np.array_equal(old[a], z['d'][:, 0]), 'E057 identity')
            answer[a] = z['state'][:, 0] == 8
    return answer


def moves(s, d, c0, c1, corr, flag, shift=None):
    """C0 不能算时，差值条件自然失败。B、K 不要求旧相关。"""
    jump = abs(s-d) > 2
    better = (c1-c0) > .05
    e = jump & better
    b = jump & (c1 >= .8)
    k = jump & (corr >= .6)
    both = e & b & k
    near = both & (d > s)
    far = both & (d < s) & ((c1-c0) >= .15) & flag
    out = dict(M=jump, H=near | far)
    if shift is not None:
        out.update(E=e, J=e & b, B=b, K=k, D=both, X=e & b & (shift >= .6), Y=near)
    for mask in out.values():
        need(not np.any(mask & (~np.isfinite(s) | ~np.isfinite(d))), 'absent switch')
    return out


def supply(d, c1, corr):
    available = np.isfinite(d)
    b, k = c1 >= .8, corr >= .6
    return dict(N=available, B=available & b, K=available & k, BK=available & b & k)


def main():
    tab = {}
    for pair in PAIRS:
        tab[pair] = {}
        with np.load(RAW/f'{pair}.npz') as r, np.load(FACT/f'{pair}.npz') as q:
            old = q['S']
            conf = conflict(pair, old)
            for name in MODES:
                act = moves(old, r[name], q['CS'], q['C'+name], q['D'+name],
                            conf, q['XN'] if name == 'N' else None)
                tab[pair][name] = {code: int(mask.sum()) for code, mask in act.items()}
    a = load(TMP/'initial.json')
    a['switch'] = tab
    save(TMP/'frozen.json', a)


if __name__ == '__main__':
    main()
