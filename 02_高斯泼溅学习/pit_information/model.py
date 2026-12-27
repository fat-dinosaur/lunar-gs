"""Local tangent experiment. Units: east/north metres, linear brightness, not log noise."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NOMINAL = HERE.parents[1]/"04_月球数据/repeat_geometry/nominal.csv"
PIN = "f7451c70007170d1b798b054c34e50fe8461c603f7b2e4a7d40e09761bd6f4d7"
R = 3.0
SIGMA = .01
XY = 1.5*np.indices((7, 7)).reshape(2, -1).T-4.5
HALF = len(XY)//2
# Mean height at four cardinal R-metre rim samples minus height at the centre.
RIM = np.array([1.-np.exp(-.5), 0., 0.])
LAWS = ("Lambert", "LS", "mix")


def unit(u):
    return u/np.linalg.norm(u, axis=-1, keepdims=True)


def vectors(slope):
    return unit(np.column_stack((slope, np.ones(len(slope)))))


def geometry(site):
    """Infer constant local view slopes from redundant, rounded public angular data."""
    assert sha256(NOMINAL.read_bytes()).hexdigest() == PIN
    with NOMINAL.open(encoding="utf-8-sig", newline="") as source:
        row, = [d for d in csv.DictReader(source)
                if d["site"] == site and d["k"] == "52"]
    assert not row["failures"] and float(row["east"]) == float(row["north"]) == 0.
    suns, slopes = [], []
    for ep in "AB":
        names = [ep+"1_", ep+"2_"]
        s = unit(np.array([[float(row[name+"sun_"+axis]) for axis in "enu"]
                           for name in names]))
        def ang(field):
            return np.deg2rad([float(row[name+field]) for name in names])
        diff = np.array([float(row[ep+"_slope_"+a]) for a in "en"])
        em = ang("em")
        rhs = np.cos(ang("phase"))/np.cos(em)-s[:, 2]
        rhs[1] += diff@s[1, :2]
        extra = np.tan(em[0])**2-np.tan(em[1])**2+diff@diff
        mat = np.vstack([s[:, :2], 2*diff])
        assert np.linalg.cond(mat) < 50
        a = np.linalg.lstsq(mat, np.r_[rhs, extra], rcond=None)[0]
        pair = np.stack([a, a-diff])
        obs = vectors(pair)
        assert np.max(abs(np.arccos(obs[:, 2])-em)) < 2.e-8
        assert np.max(abs(np.arccos((obs*s).sum(1))-ang("phase"))) < 2.e-8
        assert abs(np.arccos(obs[0]@obs[1])-np.deg2rad(float(row[ep+"_convergence"]))) < 2.e-8
        slopes.extend(pair)
        suns.extend(s)
    return np.array(slopes), np.array(suns)


def basis(x=XY):
    u = x/R
    h = -np.exp(-.5*(u*u).sum(1))
    phi = h[:, None]*np.column_stack([np.ones(len(x)), u])
    dphi = -phi[:, :, None]*u[:, None, :]/R
    dphi[:, 1:, :] += h[:, None, None]*np.eye(2)/R
    return phi, dphi


def material(kind, x=XY):
    """Nominal values and spatial gradient of log reflectance. Free perturbations are separate."""
    t = {"flat": 0., "weak": .01, "strong": 1.}[kind]
    e, n = x.T
    p, q = .8*e+.33*n, .9*n-.15*e
    val = .32*np.sin(p)+.25*np.cos(q)+.1*e*n/R**2
    g = np.column_stack([.32*.8*np.cos(p)+.25*.15*np.sin(q)+.1*n/R**2,
                         .32*.33*np.cos(p)-.25*.9*np.sin(q)+.1*e/R**2])
    return .24*np.exp(t*val), t*g


def reaction(a, sun, law):
    """Flat response and its log derivative with respect to the two components of slope."""
    v = vectors(a)
    s, w = sun[:, 2], v[:, 2]
    assert np.min(s) > 0. and np.min(w) > 0.
    t = sun[:, :2]/s[:, None]
    ls = s/(s+w)
    c = (1.-ls[:, None])*(a-t)
    if law == "Lambert":
        return s, -t
    if law == "LS":
        return ls, c
    assert law == "mix"
    # Lunar-Lambert with L=1/2: (1-L)*mu0 + 2L*mu0/(mu0+mu).
    resp = .5*s+ls
    return resp, (-.5*s[:, None]*t+ls[:, None]*c)/resp[:, None]


def tangent(a, sun, law, rho, gradient, free=True, x=XY):
    phi, dphi = basis(x)
    resp, c = reaction(a, sun, law)
    v, n = len(a), len(x)
    intensity = resp[:, None]*rho[None, :]
    geo = (a@gradient.T)[:, :, None]*phi[None]
    shade = np.einsum("ij,nkj->ink", c, dphi)
    nuisance = np.zeros((v*n, n+2*(v-1)*int(free)))
    nuisance[:, :n] = np.tile(np.eye(n), (v, 1))
    if free:
        for i in range(1, v):
            nuisance[i*n:(i+1)*n, n+2*i-2:n+2*i] = gradient
    scale = intensity.reshape(-1, 1)
    return tuple(scale*z.reshape(v*n, -1) for z in (geo, shade, nuisance)), scale.ravel()


def covariance(v, r, n=len(XY)):
    assert -1/(v-1) < r < 1
    return SIGMA**2*np.kron((1.-r)*np.eye(v)+r*np.ones((v, v)), np.eye(n))


def complement(b, z):
    """Project off the whitened nuisance space. Normalize nonzero nuisance columns only."""
    norms = np.linalg.norm(b, axis=0)
    b = b[:, norms > 0.]/norms[norms > 0.]
    u, s, _ = np.linalg.svd(b, full_matrices=False)
    rank = int(np.sum(s > (1.e-11*s[0] if len(s) else 0.)))
    u = u[:, :rank]
    return z-u@(u.T@z), rank


def project(blocks, cov):
    g, h, b = blocks
    y = np.linalg.solve(np.linalg.cholesky(cov), np.column_stack([g, h, b]))
    z, rank = complement(y[:, 6:], y[:, :6])
    return z[:, :3], z[:, 3:], rank


def target(z, ell, scale):
    """Return efficient information, attainable standard deviation and whitened GLS row."""
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    ok = s > 1.e-10*max(1., scale)
    c = vt[ok]@ell
    if np.linalg.norm(ell-vt[ok].T@c) > 1.e-9*np.linalg.norm(ell):
        return 0., np.inf, None
    w = u[:, ok]@(c/s[ok])
    var = w@w
    return 1./var, np.sqrt(var), w


def describe(a, sun, law, mat, free, corr):
    blocks, mean = tangent(a, sun, law, *mat, free)
    cov = covariance(len(a), corr)
    g, s, rank = project(blocks, cov)
    z = g+s
    level = max(1., np.linalg.norm(g), np.linalg.norm(s))
    i, sd, _ = target(z, np.eye(3)[0], level)
    ig, _, _ = target(g, np.eye(3)[0], level)
    _, rim, _ = target(z, RIM, level)
    f = z.T@z
    return dict(nuisance_rank=rank, shape_rank=int(sum(np.linalg.svd(z, compute_uv=False)>1.e-10*level)),
                geom=g[:, 0]@g[:, 0], normal=s[:, 0]@s[:, 0], cross=2*(g[:, 0]@s[:, 0]),
                **{f"I{j}{k}": f[j, k] for j in range(3) for k in range(j, 3)},
                geom_eff=ig, pit_eff=i, pit_sd_m=sd, rim_sd_m=rim)
