"""Conservative correction for one unoccluded detector point with known row sampling."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax

from layers import absorption


def correct(raw, K, x, targets=None):
    """KL projection, requiring known row weights and, optionally, horizontal centroids."""
    raw, K, x = [np.asarray(v, dtype=float) for v in (raw, K, x)]
    if (raw.shape != (K.size, x.size) or x.ndim != 1 or K.ndim != 1 or
            not all(np.all(np.isfinite(v)) for v in (raw, K, x)) or
            raw.min() < 0. or K.min() < 0. or abs(K.sum()-1.) > 1.e-12):
        raise ValueError("invalid support or row masses")
    if targets is not None:
        targets = np.asarray(targets, dtype=float)
        if targets.shape != K.shape or not np.isfinite(targets).all():
            raise ValueError("invalid centroids")
    Q = np.zeros_like(raw)
    for i in np.flatnonzero(K > 0.):
        use = raw[i] > 0.
        if not use.any():
            raise ValueError("a required row is absent")
        q = raw[i, use]/raw[i, use].sum()
        if targets is not None:
            d = x[use]-targets[i]
            if d.min() > 0 or d.max() < 0:
                raise ValueError("centroid outside support")
            if d.min() == 0 or d.max() == 0:
                q = np.where(d == 0., q, 0.)
                q /= q.sum()
            else:
                z = d/np.max(abs(d))
                logprior = np.log(q)

                def moment(k):
                    return z@softmax(logprior+k*z)
                scale = 1.
                for _ in range(80):
                    if moment(-scale) <= 0 <= moment(scale):
                        break
                    scale *= 2
                else:
                    raise ValueError("ill-conditioned centroid")
                tilt = brentq(moment, -scale, scale, xtol=1.e-14)
                q = softmax(logprior+tilt*z)
                if abs(d@q) > 1.e-10:
                    raise ValueError("centroid not reproduced")
        Q[i, use] = K[i]*q
    return Q


def cases(count=200, seed=27092):
    rng = np.random.default_rng(seed)
    x = np.arange(-4., 5.)
    errors = np.zeros((count, 3, 3))
    derivatives = []
    for j in range(count):
        n = int(rng.integers(3, 10))
        K = rng.uniform(.2, 1., n)
        K /= K.sum()
        angle = (-1.)**j*rng.uniform(.03, .5)
        c, s = np.cos(angle), np.sin(angle)
        sigma, u = rng.uniform(.35, .8), rng.uniform(-.8, .8)
        d = rng.uniform(-1., 1., n)
        g, slope = rng.uniform(.25, .75, n), rng.uniform(-.05, .05, n)
        basis = np.stack([g[:, None]+0*x, g[:, None]+slope[:, None]*x])
        expected_derivative = np.tan(angle)*(K@(slope*d))
        derivatives.append(abs(expected_derivative))

        def render(t):
            z = t*d
            delta = u-x[None, :]*c+z[:, None]*s
            w = np.exp(-.5*(delta/(sigma*c))**2)*(abs(delta) < 2.5)
            joint = (K[:, None]*w)[:, :, None]*np.c_[.5+z, .5-z][:, None, :]
            mass = joint.sum(axis=(0, 1))
            raw = joint@(absorption(mass)/mass)
            target = (u+s*z)/c
            matrices = np.stack((raw, correct(raw, K, x), correct(raw, K, x, target)))
            return np.einsum("mij,kij->mk", matrices, basis), np.array([K@g, K@(g+slope*target)])
        values, ideal = render(.4)
        errors[j, :, :2] = abs(values-ideal)
        h = 1.e-5
        fd = (render(h)[0][:, 1]-render(-h)[0][:, 1])/(2*h)
        errors[j, :, 2] = abs(fd-expected_derivative)
    peak = errors.max(axis=0)
    assert max(peak[1, 0], *peak[2, :2]) < 1.e-10 and peak[2, 2] < 1.e-6
    assert peak[0, 0] > 1.e-4 and peak[1, 1] > 1.e-5 and max(derivatives) > 1.e-4
    rejected = []
    for row, target in [([0., 0.], 0.), ([.5, .5], 3.)]:
        try:
            correct([row], [1.], [-1., 1.], [target])
        except ValueError as exc:
            rejected.append(str(exc))
    assert len(rejected) == 2
    assert np.allclose(correct([[.5, .5]], [1.], [-1., 1.], [-1.]), [[1., 0.]])
    return dict(seed=seed, cases=count, max_errors_raw_row_both=peak.tolist(),
                median_errors_raw_row_both=np.median(errors, axis=0).tolist(),
                max_true_slope_response=max(derivatives), rejected=rejected)
