"""P1 盘与截断高斯。按射线穿越的格线拆分，径向精确积分，角向求积。"""
from functools import lru_cache

import numpy as np
from scipy.special import erf

from chain import E, S, require

# 半径、偏移以格距为单位，东起向南。
OFFSETS = [(0., 0.)]+[(25*np.cos(t), 25*np.sin(t)) for t in np.arange(8)*np.pi/4]


def clearance(mask):
    cells = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    row, col = np.where(~cells)
    return float(np.hypot(np.maximum(abs(row-47.5)-.5, 0),
                          np.maximum(abs(col-47.5)-.5, 0)).min(initial=48)*2)


def supported(distance, diameter, guard=0.):
    return bool(distance > .75*diameter+guard+np.sqrt(8.)*1e-9)


def breaks(r, x, y):
    """穿越格顶点或穿出圆盘的所在边变化时，另起一个角区间。"""
    axis = np.arange(-48, 49)
    i, j = np.meshgrid(axis-x, axis-y)
    angles = [np.arange(9)*np.pi/4, np.arctan2(j, i)[np.hypot(i, j) < r]]
    lines = []
    for a, b in [(1, 0), (0, 1), (-1, 1)]:
        d = np.arange(-96, 97)-(a*x+b*y)
        reach = r*np.hypot(a, b)
        d = d[abs(d) <= reach+1.e-12]
        lines.append((a, b, d))
        phi = np.arccos(np.clip(d/reach, -1, 1))
        angles.extend((np.arctan2(b, a)+phi, np.arctan2(b, a)-phi))
    alpha = np.sort(np.r_[np.concatenate(angles) % (2*np.pi), 2*np.pi])
    return alpha[np.r_[True, np.diff(alpha) > 1e-12]], lines


def bary(x, y):
    col, row = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x-col, y-row
    base = (row+48)*97+col+48
    return (base, base+np.where(u >= v, 1, 97), base+98), (1-np.maximum(u, v), abs(u-v), np.minimum(u, v))


@lru_cache(None)
def weights(diameter, gaussian=False, shift=0, order=12):
    x, y = OFFSETS[shift]
    sigma = diameter/8
    radius = 3*sigma if gaussian else diameter/4
    edges, lines = breaks(radius, x, y)
    nodes, gl = np.polynomial.legendre.leggauss(order)
    w = np.diff(edges)[:, None]/2
    theta = (edges[:-1, None]+w*(nodes+1)).ravel()
    angular = (w*gl).ravel()
    out = np.zeros(9409)
    for start in range(0, len(theta), 512):
        batch = slice(start, start+512)
        dx, dy = np.cos(theta[batch, None]), np.sin(theta[batch, None])
        cuts = [np.zeros_like(dx), np.full_like(dx, radius)]
        for a, b, offsets in lines:
            cuts.append(offsets/(a*dx+b*dy))
        cuts = np.sort(np.clip(np.hstack(cuts), 0., radius), axis=1)
        k, j = np.where(np.diff(cuts) > 1e-12)
        r = np.stack((cuts[k, j], cuts[k, j+1]))
        if gaussian:
            f = np.exp(-.5*(r/sigma)**2)
            mass, moment = -sigma**2*f, sigma**2*(np.sqrt(np.pi/2)*sigma*erf(r/(sigma*np.sqrt(2)))-r*f)
        else:
            mass, moment = r**2/2, r**3/3
        area = mass[1]-mass[0]
        mid = (moment[1]-moment[0])/area
        indices, coeff = bary(x+mid*dx[k, 0], y+mid*dy[k, 0])
        for index, c in zip(indices, coeff):
            out += np.bincount(index, c*area*angular[batch][k], minlength=len(out))
    norm = 2*np.pi*sigma**2*(1-np.exp(-4.5)) if gaussian else np.pi*radius**2
    require(abs(out.sum()/norm-1) < 1.e-11 and out.min() > -1e-10, "kernel mass")
    return out/norm


@lru_cache(None)
def bounds_geometry():
    edges, _ = breaks(35., 0., 0.)
    theta = (edges[:-1]+edges[1:])/2
    x, y = 35*np.cos(theta), 35*np.sin(theta)
    corner, diag, opposite = bary(x, y)[0]
    return edges, corner, diag, opposite


def envelope(z):
    """半径 70 m 内所有 P1 值的极端值，含与圆周相切的等值线。"""
    edges, a, b, c = bounds_geometry()
    z = z.ravel()
    step1 = z[b]-z[a]
    step2 = z[c]-z[b]
    dx = np.where(b-a == 1, step1, step2)
    dy = np.where(b-a == 1, step2, step1)
    peak = np.arctan2(dy, dx)
    theta = np.r_[edges, *(t[(edges[:-1] < t) & (t < edges[1:])]
                           for t in (peak % (2*np.pi), (peak+np.pi) % (2*np.pi)))]
    indices, coeff = bary(35*np.cos(theta), 35*np.sin(theta))
    boundary = sum(z[i]*w for i, w in zip(indices, coeff))
    whole = np.r_[z[(E*E+S*S).ravel() <= 70**2], boundary]
    return float(whole.min()), float(whole.max())


def measure(z, distance):
    q = np.nan_to_num(z.ravel())
    row = {}
    for d in (30, 40, 50):
        ok = supported(distance, d)
        row["nominal"+str(d)] = ok
        row["guard"+str(d)] = supported(distance, d, 50.)
        for label in ("d", "g"):
            row[f"{label}{d}_m"] = float(weights(d, label == "g")@q) if ok else None
    guarded = row["guard40"]
    row["bound_min_m"], row["bound_max_m"] = envelope(z) if guarded else (None, None)
    for j in range(1, 9):
        row[f"shift{j}_m"] = float(weights(40, False, j)@q) if guarded else None
    return row


def convergence():
    result = []
    for d, g, j in ([(d, g, 0) for d in (30, 40, 50) for g in (False, True)]
                    + [(40, False, j) for j in range(1, 9)]):
        a = weights(d, g, j)
        b = weights(d, g, j, 8)
        x, y = OFFSETS[j]
        drift = np.hypot(a@E.ravel()-2*x, a@S.ravel()-2*y)
        require(drift < 1.e-9 and abs(a-b).sum() < 1.e-8, "integration precision")
        result.append(dict(diameter=d, gaussian=g, shift=j, mass_delta=abs(a.sum()-1),
                           centroid_drift_m=drift, order8_12_l1=abs(a-b).sum()))
    return result
