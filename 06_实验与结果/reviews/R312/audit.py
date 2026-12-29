"""After scoring, verify the sealed image-side T by a second computation. No Q or terrain."""
from pathlib import Path
import sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage
from forecast import ROWS, VIEWS, read, verified, need, check, write


def reference_energy(run, code, d):
    table = read(VIEWS)["views"][code]
    with verified(run/"inputs"/(code+".npz"), table["input_sha256"]) as f:
        left, right = [np.sqrt(f[name].astype(np.float32)/4095.) for name in ("left", "right")]
        vl, vr = (f[name].astype(bool) for name in ("valid_left", "valid_right"))
    left = sliding_window_view(left, (9, 9))
    right = sliding_window_view(right, (9, 10))
    vl = sliding_window_view(vl, (9, 9))
    vr = sliding_window_view(vr, (9, 10))
    out = np.zeros_like(d, dtype=float)
    ok = np.zeros_like(d, dtype=bool)
    iy, ix = np.nonzero(np.isfinite(d))
    for start in range(0, ix.size, 2048):
        i, j = [x[start:start+2048] for x in (iy, ix)]
        y, x = ROWS[i]-4, j-4
        s = x-d[i, j]
        use = (x >= 0) & (x < left.shape[1]) & (s >= 0) & (s < right.shape[1])
        i, j, y, x, s = (x0[use] for x0 in (i, j, y, x, s))
        r = s.astype(int)
        support = np.all(vl[y, x], axis=(1, 2)) & np.all(vr[y, r], axis=(1, 2))
        ok[i, j] = support
        one = left[y, x].astype(float)
        win = right[y, r].astype(float)
        frac = (s-r)[:, None, None]
        two = win[:, :, :-1]+(win[:, :, 1:]-win[:, :, :-1])*frac
        def variance(a):
            v = a.reshape(-1, 81)
            return np.where(v.max(axis=1) == v.min(axis=1), 0., v.var(axis=1))
        out[i, j] = np.where(support, np.minimum(variance(one), variance(two)), 0.)
    return out, ok


def distance(seeds, allowed):
    # Independent reachability for each label, no shared visited set.
    alive = seeds.copy()
    d = np.full(seeds.shape, 5, np.uint8)
    for i in range(1, 5):
        alive = ndimage.maximum_filter(alive, size=3, mode="constant", cval=0) & allowed
        d[alive & (d == 5)] = i
    return d


def station(run, pred, s):
    with np.load(pred/(s+".npz"), allow_pickle=False) as f:
        packet = {k: f[k].reshape(len(ROWS), -1) for k in f.files}
    disparities = []
    powers = []
    for i, lamp in enumerate(("30", "270")):
        key = s+"_"+lamp
        with verified(run/"predictions"/(key+".npz"), read(VIEWS)["views"][key]["sgbm_sha256"]) as f:
            disparities.append(f["disparity_px"].astype(float))
        d = disparities[i][ROWS]
        need(np.array_equal(d, packet[f"d{i}"], equal_nan=True), "band source")
        p, ok = reference_energy(run, key, d)
        need(np.array_equal(ok, packet[f"win{i}"]), "window support")
        need(np.allclose(p, packet[f"e{i}"], atol=1e-14, rtol=0), "energy")
        powers.append(p)
    a, b = disparities
    high = abs(a-b) > 4
    low = abs(a-b) <= 4
    lab, n = ndimage.label(high, structure=np.ones((3, 3), int))
    ids = lab[high]
    larger = a[high] > b[high]
    pc, nc = (np.bincount(ids[z], minlength=n+1) for z in (larger, ~larger))
    choose = pc > nc
    for label in np.flatnonzero((pc == nc) & (pc > 0)):
        gap = (a[high]-b[high])[ids == label]
        choose[label] = max(gap[gap < 0])+min(gap[gap > 0]) >= 0
    sel = choose[lab]
    need(np.array_equal(sel[ROWS], packet["selected"]), "vote")
    need(np.array_equal(((pc > 0) & (nc > 0))[lab[ROWS]], packet["mixed"]), "mixed")
    d0, d1 = (distance(seed, low)[ROWS] for seed in (high & sel, high & ~sel))
    dist = np.where(d0 < d1, 1, np.where(d1 < d0, -1, 0))*np.minimum(d0, d1)
    need(np.array_equal(packet["tied"], (d0 == d1) & (d0 < 5)), "ties")
    need(np.array_equal(packet["dist"], dist), "nearest")
    median = np.zeros_like(packet["d0"])
    for ty in np.unique(ROWS//64):
        for tx in range((a.shape[1]+63)//64):
            x = slice(tx*64, (tx+1)*64)
            y = slice(ty*64, (ty+1)*64)
            vals = np.sort((a[y, x]-b[y, x])[low[y, x]])
            if len(vals):
                median[ROWS//64 == ty, x] = (vals[(len(vals)-1)//2]+vals[len(vals)//2])/2
    need(np.array_equal(median, packet["delta"]), "offset")
    a, b = a[ROWS], b[ROWS]
    p, q = powers
    x, y = a-median/2, b+median/2
    mean = np.divide(p*x+q*y, p+q, out=(a+b)/2, where=p+q > 0)
    w = np.where(dist == 0, 0., (5-abs(dist))*.2)
    smooth = w*np.where(dist > 0, a, b)+(1-w)*mean
    high, low = high[ROWS], low[ROWS]
    t = np.where(high, np.where(sel[ROWS], a, b), np.where(low, smooth, np.fmax(a, b)))
    need(np.allclose(t, packet["T"], equal_nan=True, atol=1e-10, rtol=0), "T")
    return dict(n=int(np.isfinite(t).sum()), components=int(n), high=int(high.sum()),
                low=int(low.sum()), max_abs_px=float(np.nanmax(abs(t-packet["T"]))),
                energy_max_abs=max(float(np.max(abs(z-packet[f"e{i}"]))) for i, z in enumerate(powers)),
                ties=int(packet["tied"].sum()), taper=int((dist != 0).sum()))


if __name__ == "__main__":
    source, files, dest = map(Path, sys.argv[1:])
    check(files)
    report = {}
    for key in "ABC":
        report[key] = station(source, files, key)
        print(key, report[key], flush=True)
    write(dest, report)
