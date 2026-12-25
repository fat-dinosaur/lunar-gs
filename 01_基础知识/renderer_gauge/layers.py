"""Finite and continuous ordered mixtures. All amplitudes and materials are synthetic."""
import numpy as np
from scipy.integrate import quad
from scipy.special import expit


def absorption(tau):
    """Normalized alpha compositing of strictly positive masses, ordered near to far."""
    front = np.r_[0., np.cumsum(tau)[:-1]]
    return np.exp(-front)*np.expm1(-tau)/np.expm1(-sum(tau))


def uniform_mass(tau):
    return tau/sum(tau)


def back_heavy(tau):
    x = np.r_[0., np.cumsum(tau)]/sum(tau)
    return np.diff(x*(1.+x)/2)


def mix(kernel, masses, weights=absorption):
    """One observed value is mix(...) @ g. Input masses[i,l] include all optical factors."""
    joint = kernel[:, None]*masses
    t = joint.sum(axis=0)
    if np.any(t <= 0.):
        raise ValueError("strictly positive illuminated layers required")
    return joint@(weights(t)/t)


def finite_trials(count=240, seed=27092):
    rng = np.random.default_rng(seed)
    errors = {w.__name__: [] for w in (absorption, uniform_mass, back_heavy)}
    shift = []
    for j in range(count):
        sites, levels = int(rng.integers(2, 13)), int(rng.integers(2, 10))
        K = rng.uniform(.2, 1.5, sites)
        K /= K.sum()
        g = rng.uniform(.1, .95, sites)
        d = rng.uniform(-1., 1., sites)
        tau = rng.uniform(.1, 5.)
        p = rng.uniform(.05, 1., levels)
        p /= p.sum()
        tilt = rng.uniform(-1., 1., (sites, levels))
        rho = rng.uniform(-1., 1., sites)
        # r_i(h) = tau exp(rho_i h_i) softmax(log(p)+tilt_i h_i).
        def masses(step):
            h = step*d[:, None]
            f = p*np.exp(tilt*h)
            return tau*np.exp(rho[:, None]*h)*f/f.sum(axis=1, keepdims=True)

        log_derivative = rho[:, None]+tilt-(tilt@p)[:, None]
        eps = 1.e-5
        for transfer in (absorption, uniform_mass, back_heavy):
            def measure(step):
                return mix(K, masses(step), transfer)@g
            assert abs(measure(0)-K@g) < 1.e-12
            numeric = (measure(eps)-measure(-eps))/(2*eps)
            predicted = (K*d*(g-K@g))@(log_derivative@transfer(tau*p))
            errors[transfer.__name__].append(abs(numeric-predicted))
        # Arbitrary smooth tilt towards front. Sign reverses for a back-heavy transfer.
        score = np.linspace(1., -1., levels)
        score -= score@p
        values = [score@tr(tau*p) for tr in (absorption, uniform_mass, back_heavy)]
        assert values[0] > 0 and abs(values[1]) < 1.e-12 and values[2] < 0.
        shift.append(values[0])
    maxima = {name: max(v) for name, v in errors.items()}
    assert max(maxima.values()) < 1.e-6
    return dict(seed=seed, trials=count, derivatives_per_trial=3, maxima=maxima,
                min_front_shift=min(shift), max_front_shift=max(shift))


def logistic(tau, L):
    """Equal-probability bins of a shifted logistic layer distribution."""
    t = np.arange(L+1)/L
    p = np.diff(t)
    dp = np.diff(t*(1.-t))
    derivative = absorption(tau*p)@(dp/p)
    analytic = 1./np.tanh(tau/2)-1./(L*np.tanh(tau/(2*L)))
    assert abs(derivative-analytic) < 1.e-11
    return derivative


def continuum():
    results = {}
    for tau in (.05, 1., 4., 10.):
        # Integrate in the original continuous optical coordinate, not the quantile grid.
        def integrand(z):
            u = expit(z)
            return (tau*tau*np.exp(-tau*u)/(-np.expm1(-tau)))*(u*(1-u))**2
        evaluated, _ = quad(integrand, -np.inf, np.inf, epsabs=1.e-12, epsrel=1.e-12)
        beta = 1/np.tanh(tau/2)-2/tau
        assert abs(beta-evaluated) < 1.e-11
        values = {str(k): logistic(tau, k) for k in (1, 2, 4, 8, 16, 64, 256)}
        assert min(np.diff(list(values.values()))) > 0
        scaled = (beta-values["256"])*256**2
        assert abs(scaled/(tau/6)-1.) < 5.e-5
        results[str(tau)] = dict(analytic=beta, integrated=evaluated, discrete=values,
                                 scaled_error_L256=scaled, asymptotic=tau/6)
    # At fixed physical width the thin-optics response scales as tau/6.
    small = 1.e-3
    assert abs((1/np.tanh(small/2)-2/small)/small-1/6) < 1.e-7
    return results


def examples():
    K, g = np.array([.5, .5]), np.array([.2, .8])
    p = np.full((2, 2), .5)

    def quadratic(step):
        x = p.copy()
        x[1] += .25*step**2*np.array([1., -1.])
        return mix(K, 1.2*x)@g

    assert quadratic(.1) == quadratic(-.1) and quadratic(.2) > quadratic(0.)
    # A non-mass-linear weight can still be invisible on a restricted family.
    r = np.array([[.15, .35, .5], [.25, .25, .5]])
    c = np.array([1.5, 1.5, .5])
    weight = lambda t: c*t
    a = mix(K, r, weight)
    mismatch = np.max(abs(a-K))
    assert mismatch < 1.e-14 and abs(weight(K@r)[2]-.5) > .1
    # A three-layer first-order cancellation for one strictly ordered kernel,
    # despite a signed atomic shift with nonzero partial sums.
    p0 = np.full(3, 1/3)
    coeff = absorption(2*p0)/p0
    signed = np.array([coeff[1]-coeff[2], coeff[2]-coeff[0], coeff[0]-coeff[1]])
    assert abs(signed.sum()) < 1.e-14 and abs(coeff@signed) < 1.e-14
    assert np.prod(np.cumsum(signed)[:-1]) < 0
    return dict(zero_derivative_nonzero_finite=quadratic(.2)-quadratic(0.),
                restricted_nonmass_mismatch=mismatch, cancelling_score=coeff@signed,
                cancelling_mass_derivative=signed.tolist())
