"""Constructed examples only. Print deterministic aggregates to stdout."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score359 import FB_T11, Panel, detail_pair


def toy(z, old, q=None, bound=.001):
    all_points = np.ones(z.shape, bool)
    return Panel(roi=all_points, q=all_points if q is None else q, terrain=all_points,
                 ref_z_m=z, ref_d_px=FB_T11/z, old_d_px=old, fb_px_m=FB_T11,
                 pooled_e073=False, bound_m=bound)


def period():
    z = 10. + .030*np.array([[1., 1., -1., -1.]*2])
    old = np.full_like(z, 10.12)
    scene = toy(z, FB_T11/old)
    out = {}
    for name, estimate in dict(old=old, flat=np.full_like(z, 10.), reversed=20-z,
                               shifted=np.roll(z, 1, axis=1), correct=z).items():
        row = scene.score(FB_T11/estimate)
        detail = row["detail_vs_flat"]["x1"]
        assert row["fine"]["n"] == 8 and row["x4"]["fine"]["n"] == 4
        out[name] = dict(mae_mm=row["main"]["complete_mae_mm"],
                         x4_mm=row["x4"]["fine"]["capped_mm"],
                         h1_mm=detail["capped_mm"], scale=detail["signed_scale"],
                         residual_rms_mm=detail["residual_rms_mm"])
    return out


def survivors():
    ref = np.array([[5., 5.030, 5., 5., 5., 5.090, 5.]])
    q = np.ones_like(ref, bool)
    q[:, 3] = False
    old = np.full_like(ref, np.nan)
    old[:, :3] = FB_T11/ref[:, :3]
    a, b = ref.copy(), ref.copy()
    a[:, 5] = b[:, 1] = 5.
    ans = {}
    for group, use in (("old_only", q & np.isfinite(old)), ("all", q)):
        panel = toy(ref, old, use)
        for name, z in (("a", a), ("b", b)):
            row = panel.score(FB_T11/z)["detail_vs_flat"]["x1"]
            ans[group+"_"+name] = dict(n=row["n"], mm=row["capped_mm"])
    return ans


def patch():
    # Three left samples. The right array begins at absolute column 5.
    left = np.array([0., .5, 1.])
    right = np.array([1., 0., .25, .5, 0., 1.])
    offsets = np.arange(-1, 2)
    ds = np.array([8, 9])
    truth = 8
    z = 64./np.array([9., 8., 7.])
    g_depth = (64./z[2]-64./z[0])/2
    out = {}
    for source, g in (("zero", 0), ("field", -1), ("depth", g_depth)):
        x = 16-ds[:, None]+(1-g)*offsets
        assert np.all(x == np.rint(x))
        a = left-left.mean()
        b = right[x.astype(int)-5]
        b -= b.mean(1, keepdims=True)
        rho = b @ a / (np.linalg.norm(a)*np.linalg.norm(b, axis=1))
        selected = int(ds[rho.argmax()])
        out[source] = dict(zncc=rho.tolist(), chosen=selected,
                           abs_mm=1000*abs(64./selected-64./truth),
                           valid_if_x10_missing=np.all(x != 10, axis=1).tolist())
    return out


def covariance():
    # First-order projection. Marginal left footprint and center depth do not fix joint moments.
    left = np.array([[8., 0., 0.], [0., 8., 0.]])
    right = np.array([8., 0., 1.])
    disp = left[0]-right
    result = []
    for sign in (-1, 1):
        cov = np.diag([1/64, 1/64, 1.])
        cov[0, 2] = cov[2, 0] = sign/16
        np.linalg.cholesky(cov)
        ll = left @ cov @ left.T
        g = disp @ cov @ left.T @ np.linalg.inv(ll)
        g2 = np.array([1., 0.])-right @ cov @ left.T @ np.linalg.inv(ll)
        np.testing.assert_allclose(g, g2)
        result.append(dict(sign=sign, left=ll.tolist(), right=float(right @ cov @ right),
                           gradient=g.tolist(), joint_gradient=g2.tolist()))
    return result


def mixture():
    def d(x):
        front = np.exp((1.-(x-1.)**2)/6.)/3.
        rear = (1.-front)*np.exp(-x*x/6.)/2.
        return 64.*(front+rear)/(6.*front+10.*rear)
    step = 1.e-5
    return dict(center=float(d(0.)), derivative=float((d(step)-d(-step))/(2*step)))


def noise():
    # Measured Z triplet (4,4.0005,4). Endpoint errors +0.2 mm and middle -0.2 mm are feasible.
    arr = np.array([.0005])
    a = detail_pair(arr, arr*0., arr, .0002)
    return {k: a[k] for k in ("gain_mm", "lower_gain_mm")}


def make():
    return dict(period=period(), survivors=survivors(), patch=patch(), covariance=covariance(),
                mixture=mixture(), noise=noise())


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(y) for k, y in x.items()}
    if isinstance(x, list):
        return [rounded(y) for y in x]
    return round(x, 8) if isinstance(x, float) else x


if __name__ == "__main__":
    print(json.dumps(rounded(make()), sort_keys=True, indent=2, allow_nan=False))
