"""Test the reported intensity fit and try to falsify a geometric interpretation."""
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter, spline_filter

from projection import check, stretch


def metrics(lr, mask):
    a, b = lr[:, mask]
    check(len(a) > 1 and np.isfinite([a, b]).all(), "missing image sample")
    return dict(n=len(a), mae=np.mean(abs(a-b)), correlation=np.corrcoef(a, b)[0, 1])


def project(pair, z):
    return pair.mid+(pair.dc[:, None, None]*pair.x-pair.ds[:, None, None]*z.astype(float))/pair.g


def linear(images, u, v):
    """Rows correspond exactly, so only column interpolation is necessary."""
    cols = np.arange(images.shape[2])
    return np.array([[np.interp(loc, cols, image[row], left=np.nan, right=np.nan)
                      for loc, row in zip(view, v)] for view, image in zip(u, images)])


def hidden(z, u, rows, cols):
    """1-D piecewise linear, continuous height graph along a rectified row.

    A vertex loses visibility if a nearer segment crosses the same ray.
    All 64 columns can occlude the inner target. Never bridge a missing endpoint.
    """
    obscured = np.zeros_like(u, bool)
    for row in rows:
        height, x = z[row].astype(float), u[row]
        a = x[:-1, None]
        dx = np.diff(x)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (x[cols]-a)/dx
            front = height[:-1, None]+t*np.diff(height)[:, None]
        hit = (t >= -1e-10) & (t <= 1+1e-10) & (front > height[cols]+1e-6)
        vertical = (dx == 0) & (x[cols] == a)
        hit |= vertical & (np.maximum(height[:-1], height[1:])[:, None] > height[cols]+1e-6)
        obscured[row, cols] = hit.any(axis=0)
    return obscured


def visibility(pair, z, u, common):
    rows = np.arange(12, 52)
    du = np.diff(u[:, 12:52, 12:52], axis=2)
    mask = [hidden(z, a, rows, rows) for a in u]
    invisible = np.logical_or(*mask)[pair.sl] & common
    core = [hidden(z[pair.sl], a[pair.sl], range(40), np.arange(40)) for a in u]
    core_invisible = np.logical_or(*core) & common
    check(not (core_invisible & ~invisible).any(), "interior visibility")
    return (dict(hidden_either_core=core_invisible.sum(), n_links=np.isfinite(du[0]).sum(), reversed_links=(du <= 0).sum(axis=(1, 2)),
                 hidden_per_view=[np.sum(m[pair.sl] & common) for m in mask], hidden_either=invisible.sum()),
            invisible)


def native(pair, views, cams, z, common):
    points = pair.frame(pair.x, pair.y, z.astype(float))[pair.sl][common]
    mask = np.ones(len(points), dtype=bool)
    affine, exact, iof, shift = [], [], [], []
    for i, (v, cam) in enumerate(zip(views, cams)):
        sl = pair.b[i]+points @ pair.A[i].T
        native_sl = cam.batch(points, pair)
        shift.append(np.linalg.norm(native_sl-sl, axis=1).max())
        affine.append(stretch(v.sample(sl), v.levels))
        iof.append(v.sample(native_sl))
        exact.append(stretch(iof[-1], v.levels))
    # Keep the same low/high limits, then remove only clipping for a controlled comparison.
    unclipped = np.array([.1+.8*(a-v.levels[0])/np.ptp(v.levels) for a, v in zip(iof, views)])
    return dict(affine=metrics(np.array(affine), mask), pushbroom=metrics(np.array(exact), mask),
                unclipped=metrics(unclipped, mask), clip_any=((unclipped < 0) | (unclipped > 1)).any(0).sum(),
                iof_min_max=[[t.min(), t.max()] for t in iof],
                pushbroom_raw_iof=metrics(np.array(iof), mask), max_drift_px=shift)


def challenge(pair, images, common, sweep):
    """Can an incorrect pairing yield a small score? No reference DTM involved."""
    rows = np.arange(10, 54)
    v = np.broadcast_to(rows[:, None], (44, 44))
    base = pair.x[10:54, 10:54]
    bins = np.arange(-120, 121)/10.
    coeff = [spline_filter(im.astype(float), order=3, mode="mirror") for im in images]
    scores, loss = [], []
    for h in bins:
        u = pair.mid+(pair.dc[:, None, None]*base-pair.ds[:, None, None]*h)/pair.g
        check(np.min(u) > 0 and np.max(u) < 63, "control support")
        a, b = np.array([map_coordinates(c, [v, col], order=3, mode="mirror", prefilter=False)
                         for c, col in zip(coeff, u)])
        scores.append([uniform_filter((a-right)**2, size=5)[2:-2, 2:-2] for right in (b, b[::-1])])
        a, b = linear(images, u, rows)[:, 2:-2, 2:-2]
        loss.append([abs(a-b), abs(a-b[::-1])])
    winner = np.argmin(scores, axis=0)
    delta = abs(bins[winner[0]]-sweep[pair.sl])
    info = dict(n_cubic_box_disagreements=np.sum(delta > 1.e-6), max_delta_m=delta.max())
    loss = np.array(loss)
    for j, name in enumerate(["original_rows", "reversed_rows"]):
        best = bins[np.argmin(loss[:, j], axis=0)]
        x = pair.x[pair.sl]
        u = pair.mid+(pair.dc[:, None, None]*x-pair.ds[:, None, None]*best)/pair.g
        box_loss = np.take_along_axis(loss[:, j], winner[j][None], axis=0)[0]
        plane = np.argmin(loss[:, j].mean(axis=(1, 2)))
        info[name] = dict(at_zero_mae=loss[120, j][common].mean(),
                          best_single_plane_m=bins[plane],
                          single_plane_mae=loss[plane, j][common].mean(),
                          cubic_box_sweep_mae=box_loss[common].mean(),
                          best_pixelwise_mae=loss[:, j].min(axis=0)[common].mean(),
                          reversed_links=(np.diff(u, axis=2) <= 0).sum(axis=(1, 2)))
    return info


def audit(pair, views, cams, surfaces, images, opacity, record):
    for j, v in enumerate(views):
        np.testing.assert_allclose(images[j], v.image, rtol=0, atol=1.2e-7)
    shared = np.ones((40, 40), bool)
    projections, samples, masks, results = {}, {}, {}, {}
    for k, z in surfaces.items():
        if k in ("mean", "median", "mode"):
            np.testing.assert_array_equal(np.isfinite(z), opacity >= .5)
        u = project(pair, z)
        projections[k] = u
        samples[k] = linear(images, u[:, 12:52, 12:52], range(12, 52))
        masks[k] = np.isfinite(samples[k]).all(axis=0)
        np.testing.assert_array_equal(masks[k], np.isfinite(z[pair.sl]))
        shared &= masks[k]
    check(shared.sum() == record["n_common"] and shared.size == record["n_target"], "common pixels")
    visible = shared.copy()
    for k, z in surfaces.items():
        lr = samples[k]
        reported = record["methods"][k]
        metric = metrics(lr, shared)
        np.testing.assert_allclose([metric["mae"], metric["correlation"], masks[k].mean()],
                                   [reported["mae"], reported["correlation"], reported["coverage"]],
                                   atol=1.e-10, rtol=0)
        vis, hidden_mask = visibility(pair, z, projections[k], shared)
        visible &= ~hidden_mask
        results[k] = dict(own=metrics(lr, masks[k]), common=metric, visibility=vis,
                          own_visible_on_common=metrics(lr, shared & ~hidden_mask))
        if np.any(masks[k] & ~shared):
            results[k]["excluded"] = metrics(lr, masks[k] & ~shared)
        if k == "sweep":
            endpoint = abs(z[pair.sl]) >= 12-1.e-8
            results[k].update(n_limit=endpoint.sum(), n_limit_common=(endpoint & shared).sum())
            check(endpoint.mean() == reported["endpoint_fraction"], "endpoint count")
        if k == "mode" and np.array_equal(z, surfaces["median"], equal_nan=True):
            results[k]["native"] = "identical to median"
        else:
            results[k]["native"] = native(pair, views, cams, z, shared)
    for k, lr in samples.items():
        results[k]["visible_all"] = metrics(lr, visible)
    return dict(n_target=shared.size, n_common=shared.sum(), n_visible_all=visible.sum(),
                n_different_median_mode=np.sum((surfaces["mode"] != surfaces["median"]) &
                                               np.isfinite(surfaces["median"])),
                methods=results, controls=challenge(pair, images, shared, surfaces["sweep"]))
