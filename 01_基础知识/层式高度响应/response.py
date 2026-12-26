"""LH01. Exact exponential layers and directional derivatives on one ray."""
import numpy as np


def phi_pair(x):
    x = np.asarray(x, dtype=float)
    small = x < 1e-3
    u = np.where(small, x, 0.)
    v = np.where(small, 1., x)
    # Taylor evaluation around removable singularities.
    f = 1+u*(-.5+u*(1/6+u*(-1/24+u*(1/120-u/720))))
    df = -.5+u*(1/3+u*(-1/8+u*(1/30+u*(-1/144+u/840))))
    return np.where(small, f, -np.expm1(-v)/v), np.where(
        small, df, (v*np.exp(-v)+np.expm1(-v))/(v*v))


def kappa(p, total=1.):
    p = np.asarray(p, dtype=float)
    q = 1.-p
    a, b = phi_pair(q*total)[0], phi_pair(p*total)[0]
    return total*(a-b-np.expm1(-q*total)*b)/(-np.expm1(-total))


def compose(tau, energy, dtau, de, reverse=False):
    if reverse:
        tau, energy, dtau, de = (a[::-1] for a in (tau, energy, dtau, de))
    if min(tau) < 0 or tau.sum() <= 0:
        raise ValueError("positive optical mass required")
    total = tau.sum()
    opacity = -np.expm1(-total)
    prefix = np.exp(-np.r_[0., np.cumsum(tau[:-1])])
    phi, dphi = phi_pair(tau)
    factors = prefix*phi
    light = energy*factors
    value = light.sum()/opacity
    tail = np.r_[np.cumsum(light[:0:-1])[::-1], 0.]
    h = prefix*dphi*energy-tail
    derivative = (factors@de+h@dtau-value*np.exp(-total)*dtau.sum())/opacity
    return np.array([value, derivative])


def ray(k, c, h, *, b=.5, lam=1/3, dk=0., dc=0., dh=0., db=0., groups=None,
        reverse=False, normalized=False):
    """Return signal and JVP. At knots it uses the floor-selected branch."""
    k, c, h, dk, dc, dh = [v.astype(float) for v in np.broadcast_arrays(k, c, h, dk, dc, dh)]
    if (k.ndim != 1 or np.any(k <= 0) or
            not np.isfinite([k, c, h, dk, dc, dh]).all()):
        raise ValueError("use finite vectors and omit zero masses")
    if normalized:
        mu = k@c/k.sum()
        return np.array([mu, (dk@(c-mu)+k@dc)/k.sum()])
    if groups is not None:
        labels = np.asarray(groups)
        if labels.shape != h.shape:
            raise ValueError("wrong groups")
        for group in np.unique(labels):
            m = labels == group
            avg = k[m]@h[m]/k[m].sum()
            dh[m] = (k[m]@dh[m]+dk[m]@(h[m]-avg))/k[m].sum()
            h[m] = avg
    depth, v = b-lam*h, db-lam*dh
    idx = np.floor(depth).astype(int)
    p = depth-idx
    idx -= min(idx)
    n = max(idx)+2

    def deposit(a, da):
        def scatter(left, right):
            return (np.bincount(idx, left, minlength=n)
                    +np.bincount(idx+1, right, minlength=n))
        return scatter(a*(1-p), a*p), scatter(da*(1-p)-a*v, da*p+a*v)

    tau, dtau = deposit(k, dk)
    energy, de = deposit(k*c, dk*c+k*dc)
    return compose(tau, energy, dtau, de, reverse)


def covariance(k, c, dh):
    pi = np.asarray(k)/sum(k)
    return pi@((c-pi@c)*dh)


def smooth_density(n):
    """C1 compact beta density on [0,1], two velocities and colors."""
    u, w = np.polynomial.legendre.leggauss(4)
    p = (u+1.)/2.
    x = (np.arange(n)[:, None]+p)/n
    mass = 30*x**2*(1-x)**2*w/(2*n)
    tau = np.r_[mass@(1-p), 0.] + np.r_[0., mass@p]
    flow = .5*n*mass.sum(axis=1)
    de = np.r_[0., flow]-np.r_[flow, 0.]
    return compose(tau, tau/2, np.zeros_like(tau), de)[1]


def density_limit(order):
    u, w = np.polynomial.legendre.leggauss(order)
    x = (u+1.)/2.
    t = 30*x**2*(1.-x)**2
    acc = x**3*(10.-15.*x+6*x**2)
    return -.25*w@(np.exp(-acc)*t*t)/(-np.expm1(-1.))
