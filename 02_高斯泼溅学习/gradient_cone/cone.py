"""Scalar Gauss–Newton direction for a static translation. All examples are analytic."""
from math import erf, sqrt, pi
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

SIGMA = .5
WINDOWS = (4, 32, 128, 512)
SHIFT = 1.e-4


def transfer(w, sigma=SIGMA):
    """Unit pixel, unit grid, centered Gaussian, angular frequency in rad/pixel."""
    return np.exp(-.5*(np.asarray(w)*sigma)**2)*np.sinc(np.asarray(w)/(2*pi))


def metrics(a, b, residual):
    dot = lambda x, y: float(np.vdot(x, y))
    ab, aa, bb = dot(a, b), dot(a, a), dot(b, b)
    if min(aa, bb) <= 0:
        raise ValueError("zero gradient")
    return dict(min_abs_true=float(np.min(abs(a))), min_abs_discrete=float(np.min(abs(b))),
                max_product=float(np.max(a*b)), cosine=ab/sqrt(aa*bb), dot=ab,
                linear_gain=ab/bb, actual_step=dot(b, residual)/bb,
                reference_step=dot(a, residual)/aa)


def two_tones(width):
    """Two horizontal tones with a mild, separable row modulation."""
    if width < 2 or width % 2:
        raise ValueError("positive even width required")
    L = width//2
    w = pi-np.array([.2, .8])/L
    u = np.array([1., -.6])/transfer(w)
    scale = .48/np.sum(abs(u))
    u *= scale
    ky = pi/3
    x = np.arange(1-L, 1+L)[None, :]
    y = np.arange(2)[:, None]
    v = (1+.1*transfer(ky)*np.cos(ky*y))/1.1
    def image(t):
        return .5+v*(np.sin(np.multiply.outer(x+t, w)) @ (u*transfer(w)))
    a = v*(np.cos(np.multiply.outer(x, w)) @ (w*u*transfer(w)))
    b = (image(1)-image(-1))/2
    info = metrics(a, b, image(SHIFT)-image(0.))
    info.update(width=width, rows=2, frequencies=w.tolist(), object_coeff=u.tolist(),
                scale=float(scale), observed_abs_max=float(np.max(abs(image(0.)-.5))),
                true_bound=float(scale*(.9/1.1)*pi*(np.cos(.2)-.6)),
                discrete_bound=float(scale*(.9/1.1)*(.6*np.sin(.8)*np.cos(.8)-.2)/L))
    return info, a, b


def eight_nodes(pre):
    """Same 2x4 data, both signs at every output. Finite exact frequency set."""
    freq = pi*np.arange(1, 8, 2)/8
    h = transfer(freq)
    x = np.array([.5, 1.5])
    node = np.sin(np.outer(x, freq))*(1. if pre else h)
    deriv = np.cos(np.outer(x, freq))*(freq*h)
    matrix = np.vstack((node, deriv))
    rhs = np.column_stack([np.r_[x, [s, s]] for s in (1., -1.)])
    coeff = np.linalg.solve(matrix, rhs)
    amp = .48/np.max(abs(coeff).sum(0))
    coeff *= amp
    t = np.arange(4)-1.5
    inputs = np.sin(np.outer(t, freq))*(1. if pre else h) @ coeff
    truth = np.cos(np.outer(t, freq))*(freq*h) @ coeff
    data = np.tile(inputs[None, :, :], (2, 1, 1))
    a = np.tile(truth[None, :, :], (2, 1, 1))
    slope = np.einsum("ijk,j->k", data, t)/(2*t.dot(t))
    return dict(domain="object" if pre else "detector", amplitude=float(amp),
                condition=float(np.linalg.cond(matrix)), coefficients=coeff.T.tolist(),
                node_difference=float(abs(data[..., 0]-data[..., 1]).max()),
                slope=slope.tolist(), abs_target_error=float(abs(a-amp*np.array([1., -1.])).max()),
                min_abs_true=float(abs(a).min())), data, a


def edge_certificate(b, sigma=SIGMA, node_error=0.):
    """Lower bound for <g',b> on a rectangular crop of post-integration central differences.

    No periodic extension of the crop. Assumes unit-range object everywhere and known PSF.
    Absolute node error <= node_error includes the one-column halo on each side.
    """
    b = np.atleast_2d(np.asarray(b, dtype=float))
    if (b.ndim != 2 or not b.size or not np.isfinite(b).all() or not np.isfinite(node_error)
            or node_error < 0 or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("invalid certificate input")
    # Uniform |g'| <= central value of the normalized detector kernel.
    C = erf(.5/(sqrt(2.)*sigma))
    d = np.arange(1., b.shape[1]+1)
    tail = np.empty_like(d)
    tail[0] = .5
    tail[1:] = (1/(d[1:]-1)+1/d[1:])/(2*pi*pi)
    e = C*(tail+tail[::-1])+node_error
    bulk = float(np.sum(np.maximum(abs(b)-e, 0.)**2))
    cost = float(C*b.shape[0]*np.sum(e))
    return dict(lower=bulk-cost, boundary=cost, retained=bulk, certified=bulk > cost)


def exact_edge_bound(row, error=0):
    """Rational sufficient test for sigma=.5, one observed row including both halo nodes.

    Pass integers, Fractions or decimal strings for the observed data and absolute error.
    Floats are taken to denote their exact stored binary values.
    """
    from fractions import Fraction as F
    values = [F(z) for z in row]
    error = F(error)
    m = len(values)-2
    if error < 0 or m < 1:
        raise ValueError("invalid row or noise bound")
    def tail(d):
        return F(1, 2) if d == 1 else (F(1, d-1)+F(1, d))/18
    C = F(7, 10)
    lower = F(0)
    for j in range(m):
        b = (values[j+2]-values[j])/2
        e = C*(tail(j+1)+tail(m-j))+error
        lower += max(abs(b)-e, F(0))**2-C*e
    return lower


def exact_half_interval(nodes, weights, error=0):
    """Rational object-side bound for sigma=.5 and unit pixels at half-integers.

    One horizontal row, invariant in the transverse direction. m+3 consecutive raw
    nodal values for m targets. weights are the actual computed coefficients of a.
    """
    from fractions import Fraction as F
    f, d = [F(x) for x in nodes], [F(x) for x in weights]
    eps = F(error)
    if eps < 0 or not d or len(f) != len(d)+3 or any(x < -eps or x > 1+eps for x in f):
        raise ValueError("invalid node count or range")
    u, v, err = F(".5450"), F(".1781"), F(".0002")
    mid = radius = F(0)
    for j, weight in enumerate(d):
        near = f[j+2]-f[j+1]
        far = f[j+3]-f[j]
        mid += weight*(u*near+v*far)
        radius += abs(weight)*(F(16, 75)+err*(abs(near)+abs(far))+2*eps*(u+v+2*err))
    return mid-radius, mid+radius


def periodic_counter(width):
    """A wider two-step difference has a negative band, independent of window length."""
    n = np.arange(width)
    w = 2*pi/3
    c = .48*transfer(w)
    g = lambda x: .5+c*np.sin(w*x)
    a = c*w*np.cos(w*n)
    b = (g(n+2)-g(n-2))/4
    return metrics(a, b, g(n+SHIFT)-g(n))


def cone_check(A, B, tol=1.e-10):
    """Numerical cone diagnostic on a given finite real basis, not a symbolic proof."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError("expected two equal-sized matrices")
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    rank = int((s > tol).sum())
    if rank == 0:
        raise ValueError("empty identifiable space")
    v = vt[:rank]
    projected = u[:, :rank].T @ B
    K = (projected @ v.T)/s[:rank]
    defect = float(np.linalg.norm(projected-(K*s[:rank]) @ v))
    low = float(np.linalg.eigvalsh((K+K.T)/2)[0])
    return dict(defect=defect, min_eigenvalue=low, reliable=defect < tol and low > tol)


def kernels(x, omega):
    """K, K', K'' for the post-detector PW energy ball. Values at zero by limits."""
    if not 0 < omega < pi:
        raise ValueError("strict positive sub-Nyquist band required")
    x = np.asarray(x, float)
    t = omega*x
    if ((abs(t) < 1.e-3) & (x != 0)).any():
        raise ValueError("small nonzero separation needs stable series")
    z = np.where(x != 0, x, 1.)
    k = (omega/pi)*np.sinc(t/pi)
    d = np.where(x == 0, 0., (omega*np.cos(t)/pi-k)/z)
    dd = np.where(x == 0, -omega**3/(3*pi), -omega**2*k-2*d/z)
    return k, d, dd


def energy_interval(nodes, values, locations, weights, omega, radius):
    """Sharp range of sum_i weights[i] * g'(locations[i]) for ||g||_2 <= radius.

    The signal here is detector contrast after subtracting a known background.
    """
    n, s, x, d = (np.asarray(u, float) for u in (nodes, values, locations, weights))
    if (any(u.ndim != 1 or not u.size or not np.isfinite(u).all() for u in (n, s, x, d))
            or n.shape != s.shape or x.shape != d.shape or len(set(n)) != len(n)
            or not np.isfinite(radius) or radius < 0):
        raise ValueError("invalid constraints")
    G = kernels(n[:, None]-n, omega)[0]
    cross = kernels(x[:, None]-n, omega)[1]
    H = -kernels(x[:, None]-x, omega)[2]
    if np.linalg.cond(G) > 1.e9:
        raise ValueError("ill-conditioned Gram matrix")
    h = cross.T @ d
    alpha, beta = np.linalg.solve(G, np.column_stack((s, h))).T
    excess = radius**2-float(s @ alpha)
    slack = float(d @ H @ d-h @ beta)
    if excess < 0 or slack < 0:
        raise ValueError("infeasible ball or numerical cancellation")
    mid = float(h @ alpha)
    half = sqrt(excess*slack)
    return dict(lower=mid-half, upper=mid+half, center=mid, half=half,
                norm_min=sqrt(float(s @ alpha)), slack=slack,
                verdict="positive" if mid > half else "negative" if mid < -half else "abstain")


def energy_cases():
    omega = pi/2
    n = np.arange(-2., 3.)
    G = kernels(n[:, None]-n, omega)[0]
    out = []
    for label, mix, radius in (("trusted", 0., 1.05), ("unresolved", 0., 1000.),
                               ("opposite", -1.21, 1.0001)):
        alpha = np.array([-mix, -1., 0., 1., mix])
        s = G @ alpha/sqrt(alpha @ G @ alpha)
        b = (s[3]-s[1])/2.
        out.append(dict(name=label, samples=s.tolist(), b=float(b), radius=radius,
                        **energy_interval(n, s, [0.], [b], omega, radius)))
    return out


def boundary_signal(width):
    """Finite-energy horizontal contrast. The largest terms are just outside the crop."""
    from scipy.special import sici
    if not isinstance(width, int) or width < 1:
        raise ValueError("positive integer width required")
    m = width
    k = np.arange(m)
    c = .06
    t = (-1.)**(k+1)*c/(k+1.)**2
    gamma = 1+t.sum()
    taps = np.r_[-gamma, 1., t]
    omega = pi*(1-.005/m**2)
    scale = .48*transfer(pi)/(1+3*c)
    lag = k[:, None]-np.arange(-2, m)
    def g(shift):
        return (scale/pi)*(sici(omega*(lag+shift))[0] @ taps)
    a = scale*(kernels(lag, omega)[0] @ taps)
    b = (g(1)-g(-1))/2.
    entry = metrics(a, b, g(SHIFT)-g(0))
    entry.update(width=m, gap=float(pi-omega), scale=float(scale),
                 norm_true=float(np.linalg.norm(a)), norm_discrete=float(np.linalg.norm(b)),
                 normalized_min_true=float(np.min(abs(a)*(k+1.)**2)/scale),
                 normalized_min_discrete=float(np.min(abs(b)*(k+1.)**2)/scale))
    return entry, a, b


def gaussian_pixel_integral(omega, sigma=SIGMA, order=48):
    """Independent numerical integration in the object and detector coordinates."""
    u, wu = np.polynomial.legendre.leggauss(order)
    z, wz = np.polynomial.hermite.hermgauss(order)
    offset = u[:, None]/2 + sqrt(2)*sigma*z
    weights = np.outer(wu/2, wz/sqrt(pi))
    phase = np.exp(1j*np.asarray(omega)[..., None, None]*offset)
    return np.sum(phase*weights, axis=(-2, -1))


def matched_stencil(width):
    """Object nodes, same Gaussian and pixel function, half-lattice phase, two views."""
    from scipy.special import ndtr
    if width < 4 or width % 2:
        raise ValueError("even width >= 4 required")
    L = width//2
    j = np.arange(1-L, 1+L)
    offsets = np.arange(4)-1.5
    omega = pi-np.array([.6, .02])/L**2
    rho = 1+.16/L**2
    u = .48*np.array([1., -rho])/(1+rho)
    nodes = .5+np.sin((j[:, None, None]+offsets[None, :, None])*omega) @ u
    def kernel(x):
        return ndtr((x+.5)/SIGMA)-ndtr((x-.5)/SIGMA)
    def fitted(t):
        k = kernel(t-offsets)
        return nodes @ (k/k.sum())
    def exact(t):
        return .5+np.sin(np.outer(j+t, omega)) @ (transfer(omega)*u)
    phi = lambda x: np.exp(-.5*(x/SIGMA)**2)/(SIGMA*sqrt(2*pi))
    derivative = phi(.5-offsets)-phi(-.5-offsets)
    b = nodes @ (derivative/kernel(offsets).sum())
    a = np.cos(np.outer(j, omega)) @ (omega*transfer(omega)*u)
    # Positive and negative parallax share the same unshifted value, including its bias.
    residual = np.stack([exact(t)-fitted(0.) for t in (SHIFT, -SHIFT)])
    rows = lambda z: np.stack([z, -z])
    entry = metrics(rows(a), rows(b), residual)
    fd = (fitted(1.e-5)-fitted(-1.e-5))/2.e-5
    entry.update(width=width, frequencies=omega.tolist(), object_coeff=u.tolist(),
                 value_bias_max=float(abs(fitted(0.)-exact(0.)).max()),
                 derivative_fd_max=float(abs(fd-b).max()),
                 central_residual_dot=float(b @ ((exact(SHIFT)-exact(-SHIFT))/2)))
    return entry, a, b


def record():
    counter, edge, certified, negative = [], [], [], []
    for width in WINDOWS:
        r, a, b = two_tones(width)
        r["integration_error"] = float(np.max(abs(gaussian_pixel_integral(r["frequencies"])
                                                   -transfer(r["frequencies"]))))
        r["certificate"] = edge_certificate(b)
        counter.append(r)
        edge.append(boundary_signal(width)[0])
        n = np.arange(width)
        w = pi/2
        b0 = .48*transfer(w)*np.cos(w*n)
        good = edge_certificate(np.stack((b0, b0)))
        obs = [("0.5", "0.75", "0.5", "0.25")[j % 4] for j in range(-1, width+1)]
        exact = exact_edge_bound(obs, "0.001")
        certified.append(dict(width=width, dot=float(2*w*b0.dot(b0)), **good,
                              rational_one_row_lower=float(exact), rational_positive=exact > 0))
        negative.append(dict(width=width, **periodic_counter(width)))
    object_bounds = []
    for left, right in ((".2", ".8"), (".48", ".52")):
        lo, hi = exact_half_interval([left, left, right, right], [1], ".001")
        object_bounds.append(dict(left=left, right=right, lower=float(lo), upper=float(hi)))
    return dict(sigma=SIGMA, shift=SHIFT, object_bounds=object_bounds, two_tones=counter, edge_signal=edge,
                matched=[matched_stencil(w)[0] for w in WINDOWS],
                sign_change=negative, eight_nodes=[eight_nodes(p)[0] for p in (True, False)],
                energy_intervals=energy_cases(), edge_bounds=certified)


if __name__ == "__main__":
    import json
    print(json.dumps(record(), indent=2, allow_nan=False))
