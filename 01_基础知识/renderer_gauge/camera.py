"""Synthetic flat-camera experiment, using a full 64x64 material tangent space."""
import numpy as np
from numpy.linalg import norm, svd

N = 64
AXIS = np.arange(N)-(N-1)/2


def kernel(sigma, edge=False):
    taps = np.exp(-.5*(np.arange(-2, 3)/sigma)**2)
    result = np.zeros((N, N))
    for i in range(N):
        for j, v in enumerate(taps/taps.sum()):
            k = i+j-2
            if edge or 0 <= k < N:
                result[i, min(N-1, max(0, k))] += v
    return result


P = kernel(.65, True)[8:-8]
B = kernel(.5)
K = B/B.sum(axis=1, keepdims=True)
Y = P@K


def footprint(angle, z):
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    projected = AXIS[None, :]*c-z[:, None]*s
    dist = AXIS[None, :, None]-projected[:, None, :]
    center = np.rint(projected+(N-1)/2)-(N-1)/2
    keep = abs(AXIS[None, :, None]-center[:, None, :]) <= 2
    w = np.exp(-.5*(dist/(.5*c))**2)*keep
    return w, -s*dist*w/(.5*c)**2


def finite(angle, z, g):
    """Exact two-layer forward expression for row-only z, including phase effects."""
    assert max(abs(z)) < .5
    weights = footprint(angle, z)[0]
    mass = weights.sum(2)
    energy = mass*g[:, None] if g.ndim == 1 else np.einsum("yij,yj->yi", weights, g)
    color = np.zeros_like(mass)
    trans = np.ones_like(mass)
    for fraction in (.5+z, .5-z):
        contrib = mass*fraction[:, None]
        tau = B@contrib
        ratio = np.where(tau < 1.e-4, 1-.5*tau, -np.expm1(-tau)/np.maximum(tau, 1.e-4))
        color += trans*ratio*(B@(fraction[:, None]*energy))
        trans *= np.exp(-tau)
    return P@(color/np.maximum(1.-trans, 1.e-8))@P.T


def pair(angle):
    d = np.cos(np.arange(N)*np.pi/2+.21)
    g = .4+.2*d
    w, dw = (a[0] for a in footprint(angle, np.zeros(1)))
    mass = w.sum(1)
    X = P@(w/mass[:, None])
    kappa = K@(d*g)-(K@d)*(K@g)
    even = P@(2*np.tanh(B.sum(1)[:, None]*mass[None, :]/4)*kappa[:, None])@P.T
    odd = P@(kappa[:, None]*(dw.sum(1)/mass)[None, :])@P.T
    ideal = (2*np.tanh(.5*np.sqrt(2*np.pi)/4)*P@kappa)[:, None]*np.ones((1, len(P)))
    # Zero parallax at fixed material under the corresponding exact horizontal pull.
    pull = (Y@g)[:, None]*np.ones((1, len(P)))
    assert np.max(abs(finite(angle, 0*d, g)-pull)) < 1.e-12
    eps = 1.e-5
    texture = np.random.default_rng(27092).uniform(.1, .9, (N, N))
    material_err = max(float(np.max(abs(finite(k*angle, 0*d, texture)-Y@texture@X.T)))
                       for k in (-1., 1.))
    assert material_err < 1.e-12
    err = 0.
    for sign in (-1, 1):
        fd = (finite(sign*angle, eps*d, g)-finite(sign*angle, -eps*d, g))/(2*eps)
        err = max(err, float(np.max(abs(fd-even-sign*odd))))
    assert err < 1.e-6
    return X, even, odd, ideal, err, material_err


def profile(H, X, ridge=0., cutoff=1.e-12):
    """Minimize ||H + Y G X^T||_F² + ridge ||G||_F² by tensor product SVD."""
    L, sy, V = svd(Y, full_matrices=False)
    R, sx, U = svd(X, full_matrices=False)
    sig = sy[:, None]*sx[None, :]
    valid = sig > cutoff*sig[0, 0]
    filt = sig/(sig**2+ridge) if ridge else np.divide(
        1., sig, out=np.zeros_like(sig), where=valid)
    correction = -V.T@((L.T@H@R)*filt)@U
    residual = H+Y@correction@X.T
    loss = norm(residual)**2+ridge*norm(correction)**2
    orthogonal = H-L@(L.T@H@R)@R.T
    shrink = (ridge/(sig**2+ridge)) if ridge else (~valid).astype(float)
    predicted = norm(orthogonal)**2+np.sum((L.T@H@R)**2*shrink)
    assert abs(loss-predicted) < 1.e-8
    return dict(loss=loss, correction_norm=norm(correction), correction_peak=np.max(abs(correction)),
                effective_rank=int(valid.sum()), singular_min_retained=sig[valid].min())


def camera_trials():
    pairs = {angle: pair(angle) for angle in (4, 16)}
    output = {}
    for subset in ((4,), (16,), (4, 16)):
        parts = [pairs[a] for a in subset]
        X = np.hstack([item[0].T for item in parts for _ in range(2)]).T
        even = np.hstack([item[1] for item in parts for _ in range(2)])
        odd = np.hstack([sign*item[2] for item in parts for sign in (-1., 1.)])
        ideal = np.hstack([item[3] for item in parts for _ in range(2)])
        signal = even+odd
        # Row-only material coefficients use an orthonormal horizontal DC vector.
        rowX = X@np.ones((N, 1))/np.sqrt(N)
        free = profile(even, X)
        row = profile(even, rowX)
        joint = profile(signal, X)
        ridge = profile(signal, X, .01)
        alternate = profile(even, X, cutoff=1.e-8)
        perfect = profile(ideal, rowX)
        fixed, odd_loss = norm(signal)**2, norm(odd)**2
        assert abs(joint["loss"]-free["loss"]-odd_loss) < 1.e-8
        assert perfect["loss"] < 1.e-20 and joint["loss"] <= ridge["loss"] <= fixed
        assert free["loss"] <= row["loss"]+1.e-10
        if len(subset) == 1:
            assert free["effective_rank"] == 48*48 and free["loss"] < 1.e-20
        output["+".join(map(str, subset))] = dict(
            derivative_absolute_error=max(item[4] for item in parts), fixed_loss=fixed,
            material_absolute_error=max(item[5] for item in parts),
            even_loss=norm(even)**2, odd_loss=odd_loss, retained_free=joint["loss"]/fixed,
            retained_row=(row["loss"]+odd_loss)/fixed, retained_ridge=ridge["loss"]/fixed,
            even_full=free, even_row=row, full=joint, ridge_001=ridge,
            even_full_cutoff_1e8=alternate, ideal_even_row=perfect,
            free_fraction_lower=odd_loss/fixed,
            free_fraction_upper=(row["loss"]+odd_loss)/fixed,
            bounded=bounded(signal, X, subset))
    return output


def bounded(H, X, subset, radius=1.5):
    """Primal and support-function dual checks for a hypothetical material norm cap."""
    L, sy, V = svd(Y, full_matrices=False)
    # Sum/difference first. Duplicated views otherwise inject roundoff into null modes.
    Xeven = np.sqrt(2.)*X.reshape(-1, 2, len(P), N)[:, 0].reshape(-1, N)
    Heven = np.sqrt(2.)*H.reshape(len(P), -1, 2, len(P)).mean(axis=2).reshape(len(P), -1)
    R, sx, U = svd(Xeven, full_matrices=False)
    sig = sy[:, None]*sx[None, :]
    base = -(L.T@Heven@R)*sig

    def coeff(lam):
        return base/(sig**2+lam)

    lam, high = 0., 1.
    assert norm(coeff(high)) <= radius
    if sig.min() > 1.e-10 and norm(coeff(0.)) <= radius:
        high = 0.
    else:
        for _ in range(100):
            mid = (lam+high)/2.
            if norm(coeff(mid)) > radius:
                lam = mid
            else:
                high = mid
    T = V.T@coeff(high)@U
    T *= min(radius/norm(T), 1.)
    residual = H+Y@T@X.T
    upper = norm(residual)**2
    lower = 2*np.sum(H*residual)-upper-2*radius*norm(Y.T@residual@X)
    assert -1.e-12 < upper-lower < 1.e-9 and norm(T) <= radius+1.e-12
    d = np.cos(np.arange(N)*np.pi/2+.21)
    g = .4+.2*d

    def images(z, material):
        return np.hstack([finite(sign*a, z, material) for a in subset for sign in (-1, 1)])

    saved, ref = {}, images(0*d, g)
    for amp in (.00001, .001, .01, .1):
        mat = g[:, None]+amp*T
        assert mat.min() > 0. and mat.max() < 1.
        shifted = images(amp*d, mat)
        secant = (shifted-ref)/amp
        deviation = norm(secant-residual)
        change = images(amp*d, g)
        if amp <= .00001:
            assert deviation < 1.e-4
        saved[str(amp)] = dict(secant_loss=norm(secant)**2, mismatch=deviation,
                               fixed_secant_loss=norm((change-ref)/amp)**2,
                               material_min=mat.min(), material_max=mat.max())
    return dict(radius=radius, ridge_multiplier=high, norm=norm(T), peak=np.max(abs(T)),
                lower=lower, upper=upper, fraction=upper/norm(H)**2, secants=saved)
