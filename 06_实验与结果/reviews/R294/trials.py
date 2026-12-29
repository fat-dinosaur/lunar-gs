"""在原 S 已有值的正式分母上按 4×7×6×7 个表键独立核对全部数值列。"""
import sys
import csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from collections import Counter
import numpy as np

from inputs import (LAB, START, PAIRS, MODES, W, RAW, FACT, FB, SIZE, coordinate,
                    view, project_from, stereo, other, need, save, check)
from reference import AT, verify, initial, reference
from evidence import cross
from lock import PUBLISHED
from votes import moves

TRIAL = '34225ec7ccbfacfb0dcb38d70034efe4afc38ef5c23bf3a80a980ea1946e8a23'
STATES = 'absent behind outside invalid missing rough occluded agree conflict'.split()


def old_t(pair, s, at):
    # 旧对照 T 按 E057 已锁视差与状态重新采样，绝不引入新面片。
    state = np.zeros((SIZE, 2), 'u1')
    t = np.full(SIZE, np.nan)
    for j, top in enumerate(START):
        with np.load(LAB/f'e57/run/{pair}_{top}.npz') as f:
            idx = f['ids'] + (64*j-16)*W
            need(np.array_equal(s[idx], f['d'][:, 0]), 'E057 centre')
            state[idx] = f['state'][:, :2]
            t[idx] = f['d'][:, 1]
    t = np.where(t[at] > 0, t[at], np.nan)
    left, right, _ = view(pair)
    ext = view(other(pair))[0]
    x, y = coordinate(at)
    c = stereo(left, right, x, y, t)
    m = project_from(pair)
    at2 = np.flatnonzero(np.isfinite(t))
    corr = np.full(len(at), np.nan)
    for lo in range(0, len(at2), 4096):
        i = at2[lo:lo+4096]
        corr[i] = cross(left, ext, m, x[i], y[i], t[i], False)[0]
    return state[at].T, t, c, corr


def score(pair):
    q, gt, dr, origin, rawdepth, regions = reference(pair)
    at = np.flatnonzero(q & np.isfinite(origin))
    base = initial(pair, origin)[at]
    state, old, local, across = old_t(pair, origin, at)
    z, d, s = gt[at], dr[at], origin[at]
    e0 = abs(base-z)
    gross = e0 > 1
    need(np.array_equal(gross, abs(rawdepth[at]-z) > 1), 'gross identity')
    precise_px = abs(s-d) <= 1
    with np.load(RAW/f'{pair}.npz') as raw, np.load(FACT/f'{pair}.npz') as facts:
        c0 = facts['CS'][at]
        visible = {m: raw[m][at] for m in MODES}
        all_six = np.logical_and.reduce([np.isfinite(v) for v in visible.values()])
        for m in 'T'+MODES:
            if m == 'T':
                disp, c1, corr = old, local, across
            else:
                disp, c1, corr = visible[m], facts['C'+m][at], facts['D'+m][at]
            shift = facts['XN'][at] if m == 'N' else None
            decision = moves(s, disp, c0, c1, corr, state[0] == 8, shift)
            decision['E'] = decision['M'] & ((c1-c0) > .05)
            offer = np.isfinite(disp)
            jump = decision['M']
            bias = FB/disp-z
            en, ep = abs(bias), abs(disp-d)
            risk = jump & (e0 < .05) & (en > .05)
            fix = jump & gross & (en < .05)
            near, far = jump & (disp > s), jump & (disp < s)
            groups = dict(all=np.ones(len(at), bool), fine=~gross & precise_px, gross=gross,
                          common=all_six, same=np.isfinite(visible['N']), rescue=fix, risk=risk)
            tests = dict(has=offer, near=near, far=far, local=jump & np.isfinite(c0+c1),
                         cross=jump & np.isfinite(corr), precise=jump & (en < .05),
                         deep=(base-z) > 1, shallow=(base-z) < -1, jump=jump, raw_gross=gross,
                         raw_one=precise_px, pro_one=ep <= 1, pro_50=en < .05, pro_meter=en <= 1,
                         rescue=fix, risk=risk, rescued_possible=gross & jump & (en <= 1))
            totals = dict(raw_error=e0, prop_error=np.where(offer, en, 0.),
                          prop_pixel=np.where(offer, ep, 0.), prop_bias=np.where(offer, bias, 0.))
            for sig, mask in decision.items():
                after = np.where(mask, en, e0)
                totals[sig+'_error'] = after
                for col, hit in dict(move=mask, fixed=gross & (after <= 1),
                                     new=~gross & (after > 1), gross=after > 1, hit=mask & fix,
                                     harm=mask & risk, moved_far=mask & far).items():
                    tests[sig+'_'+col] = hit
            if m == 'T':
                for i, label in enumerate(STATES):
                    tests['base_'+label] = state[0] == i
                    tests['base_deep_'+label] = (state[0] == i) & (base-z > 1)
                    tests['alt_'+label] = state[1] == i
            for name, whole in regions.items():
                if name == 'not_other':
                    continue
                scope = whole[at]
                for group, mask in groups.items():
                    take = np.flatnonzero(mask & scope)
                    r = dict(n=len(take))
                    r.update({col: int(np.count_nonzero(v[take])) for col, v in tests.items()})
                    r.update({col: float(v[take].sum()) for col, v in totals.items()})
                    yield (pair, name, m, group), r


def main():
    verify()
    file = PUBLISHED/'trials.csv'
    check(file, TRIAL)
    expected = {}
    with file.open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            key = tuple(row.pop(k) for k in ('pair','area','pool','layer'))
            need(key not in expected, 'duplicate')
            expected[key] = {k: v for k, v in row.items() if v != ''}
    counts, maxima, errors = Counter(), Counter(), []
    for pair in PAIRS:
        for key, rec in score(pair):
            row = expected.pop(key)
            need(rec.keys() == row.keys(), 'fields '+str((key, rec.keys() ^ row.keys())))
            counts['rows'] += 1
            for field, value in rec.items():
                if isinstance(value, int):
                    counts['integer'] += 1
                    ok = value == int(row[field])
                else:
                    metric = 'px' if field == 'prop_pixel' else 'm'
                    counts[metric] += 1
                    delta = abs(value-float(row[field]))
                    maxima[metric] = max(maxima[metric], delta)
                    ok = delta <= 1e-7
                if not ok:
                    errors.append([*key, field, value, row[field]])
        print(pair, counts['rows'], len(errors), errors[:2], flush=True)
    need(not expected, 'remaining table')
    save(AT/'trial_check.json', dict(sha256=TRIAL, fields=counts, max_sum_diff=maxima,
                                    mismatch_n=len(errors), differences=errors[:10]))
    print(counts, maxima)
    need(not errors, 'different result')


if __name__ == '__main__':
    main()
