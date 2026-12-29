"""Original-image support and 1 m transitions on fixed R333 domains."""
from source338 import np, Bag, ARMS, require, visibility


def zncc(s, v, y, x):
    """Translate both 7x7 patches by the centre disparity. Drop no rows."""
    h, w = s.left.shape
    cols = x-v.d[y, x]
    ok = (v.ok[y, x] & (y >= 3) & (y <= h-4) & (x >= 3) & (x <= w-4) &
          (cols >= 3) & (cols <= w-4))
    result = np.full((2, len(y)), np.nan)
    idx = np.flatnonzero(ok)
    for start in range(0, len(idx), 1024):
        t = idx[start:start+1024]
        u = cols[t]
        a = np.floor(u).astype(int)
        b = np.ceil(u).astype(int)
        f = (u-a)[:, None, None]
        step = np.arange(-3, 4)
        r = y[t, None, None]+step[None, :, None]
        l, lo, hi = [c[:, None, None]+step for c in (x[t], a, b)]
        good = (s.vl[r, l] & s.vr[r, lo] & s.vr[r, hi]).all(axis=(1, 2))
        l0, lo0, hi0 = s.left[r, l], s.right[r, lo], s.right[r, hi]
        for j in range(2):
            def transform(z):
                return np.sqrt(z/4095.) if j else z
            left = transform(l0)
            low = transform(lo0)
            right = low+f*(transform(hi0)-low)
            left, right = left.reshape(len(t), 49), right.reshape(len(t), 49)
            keep = good & (np.ptp(left, axis=1) > 0) & (np.ptp(right, axis=1) > 0)
            left = left-left.mean(axis=1, keepdims=True)
            right = right-right.mean(axis=1, keepdims=True)
            def dot(p, q):
                return np.einsum("ij,ij->i", p, q)
            result[j, t[keep]] = (dot(left, right)[keep] /
                                  np.sqrt(dot(left, left)[keep]*dot(right, right)[keep]))
    return result


def geometry(s, views):
    rows = []
    for arm, v in views.items():
        err = abs(v.z-s.z)
        for tag, mask in (("main", s.main), ("fine", s.fine), ("coarse", s.coarse),
                          ("middle", s.main & ~(s.fine | s.coarse))):
            live = mask & v.ok
            back = live & (err <= 1.)
            rows.append(dict(arm=arm, layer=tag, n=mask.sum(), answered=live.sum(), in_metre=back.sum(),
                             missing=(mask & ~v.ok).sum(), within_px=(back & (abs(v.d-s.dq) <= 1)).sum(),
                             mae_mm=err[live].mean()*1000 if live.any() else None,
                             half=(live & (v.alpha >= .5)).sum() if v.alpha is not None else None))
    return rows


def compare(score, start):
    ok = np.isfinite(score) & np.isfinite(start)
    high = ok & (score >= .70)
    gain = score-start
    return Bag(ok=ok, high=high, passed=high & (gain > .15), down=ok & (gain <= 0))


def count(take, cond):
    return int((take & cond).sum())


def audit(s, views):
    y, x = np.nonzero(s.coarse)
    score, state, back, fine = {}, {}, {}, {}
    for arm, v in views.items():
        score[arm] = zncc(s, v, y, x)
        state[arm] = visibility(v)[y, x]
        back[arm] = v.ok[y, x] & (abs(v.z[y, x]-s.z[y, x]) <= 1.)
        fine[arm] = back[arm] & (abs(v.d[y, x]-s.dq[y, x]) <= 1.)
    common = np.logical_and.reduce([back[a] for a in ARMS])
    rows = []
    for arm in ("init", *ARMS):
        b, r = back[arm], state[arm]
        subsets = dict(rescued=b, in_init=b & back["init"], new=b & ~back["init"],
                       lost=~b & back["init"], unrescued=~b, all_four=common,
                       outside_common=b & ~common, not_fixed=b & ~back["fixed"],
                       to_px=fine[arm], not_px=b & ~fine[arm])
        for channel, transform in enumerate(("DN", "sqrt")):
            for base in ("sgbm", "init"):
                p = compare(score[arm][channel], score[base][channel])
                front = r == 4
                both = front & (state[base] == 4)
                for name, selected in subsets.items():
                    n = int(selected.sum())
                    k = count(selected, p.passed)
                    row = dict(arm=arm, subset=name, scale=transform, baseline=base, n=n,
                               comparable=count(selected, p.ok), invalid=count(selected, ~p.ok),
                               high=count(selected, p.high), passed=k, rate=k/n if n else None,
                               no_gain=count(selected, p.down), within_px=count(selected, fine[arm]),
                               pass_px=count(selected, p.passed & fine[arm]),
                               both_front=count(selected, both),
                               pass_both_front=count(selected, p.passed & both))
                    for i, tag in enumerate(("missing", "outside", "hidden", "partial", "front")):
                        row[tag] = count(selected, r == i)
                        row["pass_"+tag] = count(selected, (r == i) & p.passed)
                    rows.append(row)
    # First matching address in the same row-major order. Release bins, no positions or image values.
    f = "adaptive"
    final, prior = score[f][0], score["sgbm"][0]
    e = abs(views[f].z[y, x]-s.z[y, x])
    pe = abs(views["sgbm"].z[y, x]-s.z[y, x])
    cases = []
    cmp = compare(final, prior)
    for label, mask in (("returned_no_gain", back[f] & cmp.down),
                        ("still_gross_passed", ~back[f] & cmp.passed)):
        row = dict(case=label, count=int(mask.sum()))
        if mask.any():
            i = np.flatnonzero(mask)[0]
            row.update(base_m_0p1=np.floor(10*pe[i])/10, final_m_0p1=np.floor(10*e[i])/10,
                       base_zncc_0p1=np.floor(10*prior[i])/10, final_zncc_0p1=np.floor(10*final[i])/10,
                       from_state=int(state["sgbm"][i]), to_state=int(state[f][i]))
        cases.append(row)
    return rows, cases
