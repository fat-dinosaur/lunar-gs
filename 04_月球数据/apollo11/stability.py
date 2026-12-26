"""Local alignment is a sensitivity test only. Never fit on the comparison square."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import correlate

from grids import DX, four_valid

SIDE = 256       # 1024 m, sample window
PAD = 128        # 2048 m outer window
GAP = 32         # 128 m excluded on each side of sample
SEARCH = 16      # ±64 m in each direction


def highpass(z, ok):
    # Do not use any samples outside the control ring, even for the local mean.
    smooth = gaussian_filter(np.where(ok, z, 0.), sigma=5)
    weight = gaussian_filter(ok.astype(float), sigma=5)
    return np.where(ok, np.clip(z - smooth / np.maximum(weight, 1e-12), -5, 5), 0.)


def estimate(ref, other, ref_ok, other_ok):
    """Shift for sampling other at (row + dr, col + dc). Weighted overlap changes by lag."""
    a, b = highpass(ref, ref_ok), highpass(other, other_ok)
    ma, mb = ref_ok.astype(float), other_ok.astype(float)
    mid = np.array(ref.shape) - 1
    where = tuple(slice(m-SEARCH, m+SEARCH+1) for m in mid)

    def cc(x, y):
        return correlate(x, y, method="fft", mode="full")[where].copy()

    n = np.rint(cc(mb, ma))
    if n.max() < 10000:
        raise ValueError("Insufficient control overlap")
    nb = np.maximum(n, 1)
    sa, sb = cc(mb, a), cc(b, ma)
    va, vb = cc(mb, a*a) - sa*sa/nb, cc(b*b, ma) - sb*sb/nb
    score = (cc(b, a) - sa*sb/nb) / np.sqrt(np.maximum(va*vb, 1e-18))
    score[n < .75*n.max()] = -np.inf
    r, c = np.unravel_index(score.argmax(), score.shape)
    peak = score[r, c]
    if peak < .25 or min(r, c, 2*SEARCH-r, 2*SEARCH-c) == 0:
        raise ValueError(f"Ambiguous or edge peak {peak:.3f} at {r},{c}")

    def interp(x, y):
        return 0. if not np.isfinite(x+y) else .5*(x-y)/(x+y-2*peak)

    dr = r-SEARCH + interp(score[r-1, c], score[r+1, c])
    dc = c-SEARCH + interp(score[r, c-1], score[r, c+1])
    return dr, dc, peak


def sample(z, valid, dr, dc):
    r, c = np.indices(z.shape, dtype=float)
    r += dr
    c += dc
    i, j = np.floor(r).astype(int), np.floor(c).astype(int)
    inside = (i >= 0) & (i < z.shape[0]-1) & (j >= 0) & (j < z.shape[1]-1)
    ok = np.zeros(z.shape, dtype=bool)
    ok[inside] = four_valid(valid)[i[inside], j[inside]]
    values = map_coordinates(z, [r[ok], c[ok]], order=1, output=np.float64)
    shifted = np.full(z.shape, np.nan)
    shifted[ok] = values
    return shifted


def alignment(z, qa, pair, row, col, sector="full"):
    """Fit a horizontal translation and vertical median on an outer ring only."""
    win = np.s_[row-PAD:row+SIDE+PAD, col-PAD:col+SIDE+PAD]
    ring = np.ones((SIDE+2*PAD,)*2, dtype=bool)
    ring[PAD-GAP:PAD+SIDE+GAP, PAD-GAP:PAD+SIDE+GAP] = False
    mid = PAD+SIDE//2
    if sector == "west":
        ring[:, mid:] = False
    elif sector == "east":
        ring[:, :mid] = False
    elif sector != "full":
        raise ValueError(sector)
    test = np.s_[PAD:PAD+SIDE, PAD:PAD+SIDE]
    ref, other = (z[key][win] for key in pair)
    left, right = (qa[key][win] for key in pair)
    dr, dc, peak = estimate(ref, other, ring & left, ring & right)
    diff = sample(other, right & ring, dr, dc) - ref
    control = ring & left & np.isfinite(diff)
    dz = np.median(diff[control])
    moved = sample(other, right, dr, dc)[test] - ref[test]
    # Restrict to the same nominal three-product mask before and after moving.
    use = np.logical_and.reduce([q[win][test] for q in qa.values()]) & np.isfinite(moved)
    before = (other[test]-ref[test])[use]
    after = moved[use] - dz
    return dict(n_control=int(control.sum()), sample_east_m=dc*DX, sample_north_m=-dr*DX,
                ring_r=peak, subtract_m=dz, n_test=int(use.sum()),
                raw_rmse_m=np.sqrt(np.mean(before**2)), xy_rmse_m=np.sqrt(np.mean(moved[use]**2)),
                xyz_rmse_m=np.sqrt(np.mean(after**2)), xyz_median_m=np.median(after),
                xyz_nmad_m=1.4826*np.median(np.abs(after-np.median(after))))


def block_means(diff, block, rng):
    """Spatial block resampling of the area mean, with pixel weights and no i.i.d. pixel claim."""
    groups = diff.reshape(SIDE//block, block, SIDE//block, block)
    sums = np.nansum(groups, axis=(1, 3)).ravel()
    counts = np.isfinite(groups).sum(axis=(1, 3)).ravel()
    ix = rng.integers(len(sums), size=(2000, len(sums)))
    n = counts[ix].sum(axis=1)
    means = sums[ix].sum(axis=1)[n > 0] / n[n > 0]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {f"mean_p025_{block*DX}m": lo, f"mean_p975_{block*DX}m": hi}
