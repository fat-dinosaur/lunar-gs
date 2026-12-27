"""Frozen two-view continuous forward map and compact dictionary scan, R177."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
from itertools import product
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS = HERE.parents[1]/"04_月球数据"/"ratio_geometry"/"vectors.json"
AXES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
XY = np.array([p for axis in AXES for p in product(axis, repeat=2)], dtype=float)
PHASES = (slice(0, 49), slice(49, 85))
LEVELS = (0, -2, 2, -4, 4)
MODES = ("LS", "Lambert", "constant", "reverse")
FAMILIES = ("F", "T", "G", "P")
S = (XY**2).sum(axis=1)/64**2
G = np.exp(-2*S)
P = np.maximum(1-S, 0.)**2
TRUE = 2*G
NODES = np.arange(-64, 65, 4)  # eighths of a metre


def cameras():
    row, = [r for r in json.loads(VECTORS.read_text(encoding="utf-8")) if r["k"] == 0]
    result = []
    for v in row["views"]:
        view, sun = (np.asarray(v[k]) for k in ("v", "s"))
        J = np.asarray(v["J"])
        a = view[:2]/view[2]
        B = np.linalg.inv(J[:, :2])
        assert abs(J[:, :2]@a+J[:, 2]).max() < 2.e-8
        result.append((a, B, sun/np.linalg.norm(sun), view/np.linalg.norm(view)))
    return result


def height(x, y):
    return 2*np.exp(-(x*x+y*y)/2048.)


def ray(u, v, a):
    # Fixed true surface throughout. Solve z = z_true((u,v)+a*z).
    z = height(u, v)
    for _ in range(9):
        z = height(u+a[0]*z, v+a[1]*z)
    x, y = u+a[0]*z, v+a[1]*z
    assert abs(height(x, y)-z).max() < 5.e-14
    assert max(abs(x).max(), abs(y).max()) < 76.
    return x, y, -z*x/1024., -z*y/1024.


def radiance(x, y, p, q, sun, view):
    u, v = x/32., y/32.
    base = .30*np.exp(.04*v+.025*v*v)
    factor = np.exp(.14*u*u)
    rho = base*factor
    assert rho.max() < 1. and rho.min() > 0.
    i, e = (s[2]-s[0]*p-s[1]*q for s in (sun, view))
    assert min(i.min(), e.min()) > 0.
    ls = i/(i+e)
    return rho*ls, rho*i/np.sqrt(1.+p*p+q*q), rho, (base/factor)*ls


def integrate(xy, depth, n, camera_pair=None):
    """Average fixed images over native unit squares at candidate projections."""
    if camera_pair is None:
        camera_pair = cameras()
    points, weights = np.polynomial.legendre.leggauss(n)
    e = np.array(list(product(points/2, repeat=2)))
    wt = np.outer(weights, weights).reshape(-1)/4
    result = np.empty((len(MODES), 2, len(xy)))
    for j, (a, B, sun, view) in enumerate(camera_pair):
        du, dv = (e@B.T).T
        for i in range(0, len(xy), 1024):
            k = slice(i, i+1024)
            origin = xy[k]-depth[k, None]*a
            x, y, p, q = ray(origin[:, 0, None]+du, origin[:, 1, None]+dv, a)
            for m, color in enumerate(radiance(x, y, p, q, sun, view)):
                result[m, j, k] = color@wt
    return result


def dictionary():
    rows = []
    members = {key: [] for key in FAMILIES}
    keys = {}
    for family in FAMILIES:
        for a, b, d in product(LEVELS, repeat=3):
            if (family == "F" and (a or b or d)) or (family == "T" and d):
                continue
            key = (a, b, d, family if d else "T")
            if key not in keys:
                keys[key] = len(rows)
                basis = G if family == "G" else P
                rows.append(np.rint((a*XY[:, 0]+b*XY[:, 1])/8+8*d*basis).astype(int))
            members[family].append((keys[key], a, b, d))
    assert len(rows) == 225
    assert [len(members[k]) for k in FAMILIES] == [1, 25, 125, 125]
    z = np.stack(rows)[:, None, :]+NODES[None, :, None]
    assert abs(z).max() <= 160
    return z, members


def correlation(image):
    # Input (...,2,85), output (...,2 phases), minimum track RMS.
    score, texture = [], []
    for sl in PHASES:
        t = image[..., sl]
        c = t-t.mean(axis=-1, keepdims=True)
        rms = np.sqrt(np.mean(c*c, axis=-1))
        assert rms.min() > 0.
        score.append(np.mean(c[..., 0, :]*c[..., 1, :], axis=-1)/np.prod(rms, axis=-1))
        texture.append(rms.min(axis=-1))
    return np.stack(score, axis=-1), np.stack(texture, axis=-1)


def run(n):
    z, members = dictionary()
    site, level = np.nonzero(np.array([np.bincount(r+160, minlength=321)
                                      for r in z.reshape(-1, 85).T]))
    inverse = np.full((85, 321), -1, dtype=int)
    inverse[site, level] = np.arange(len(site))
    ix = inverse[np.arange(85), z+160]
    assert ix.min() >= 0
    # Identical candidate coordinates are reused, never fitted from another phase.
    values = integrate(XY[site], (level-160)/8., n)
    data = {}
    fixed = {}
    for m, mode in enumerate(MODES):
        im = np.moveaxis(values[m][:, ix], 0, -2)
        scores, rms = correlation(im)
        for family in FAMILIES:
            ids = np.array(members[family])
            s, r = scores[ids[:, 0]], rms[ids[:, 0]]
            chosen = []
            for k in (0, 1):
                train = np.where(r[..., k] >= .003, s[..., k], -np.inf)
                j, h = np.unravel_index(np.argmax(train), train.shape)
                assert np.isfinite(train[j, h])
                best = train[j, h]
                row, a, b, d = ids[j]
                selected = z[row, h]/8.
                chosen.append(selected)
                runner = np.partition(train.ravel(), -2)[-2]
                transfer = float(s[j, h, 1-k]) if r[j, h, 1-k] >= .003 else -1.
                data[mode, family, k] = dict(mode=mode, family=family, train_axis=7-k,
                    candidates=train.size, valid=int(np.isfinite(train).sum()), ties=int((train == best).sum()),
                    a=int(a), b=int(b), d=int(d), h=NODES[h]/8., fit=float(best), transfer=transfer,
                    margin=float(best-runner),
                    fit_rms=r[j, h, k], test_rms=r[j, h, 1-k], truth_rmse=np.sqrt(np.mean((selected-TRUE)**2)),
                    truth_max=abs(selected-TRUE).max())
            m0, m1 = (data[mode, family, k] for k in (0, 1))
            delta = chosen[0]-chosen[1]
            for r0 in (m0, m1):
                r0.update(cross_min=min(m0["transfer"], m1["transfer"]),
                    phase_max=abs(delta).max(), phase_rms=np.sqrt(np.mean(delta**2)),
                    phase_centered=np.std(delta), edge_h=int(abs(r0["h"]) == 8),
                    edge_shape=int(max(abs(r0[f]) for f in ("a", "b", "d")) == 4),
                    witness=int(min(m0["fit"], m1["fit"], m0["transfer"], m1["transfer"]) >= .96
                                and abs(delta).max() <= 4.))
    for key, depth in (("true", TRUE), ("false", -TRUE), ("flat", np.zeros(85)),
                       ("true_Q", np.rint(TRUE*8)/8), ("false_Q", -np.rint(TRUE*8)/8)):
        s, t = correlation(integrate(XY, depth, n))
        for i, mode in enumerate(MODES):
            fixed[mode, key] = dict(mode=mode, query=key, r7=s[i, 0], r6=s[i, 1],
                                    rms7=t[i, 0], rms6=t[i, 1])
    return data, fixed, len(site)
