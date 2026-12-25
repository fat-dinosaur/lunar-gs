"""Synthetic deterministic tests of the ray, phase and limiting operations."""
import numpy as np

from response import covariance, density_limit, kappa, ray, smooth_density


def close(a, b, tol=2.e-14):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


K = np.array([.1, .2, .3, .4])
C = np.array([.2, .8, .3, .6])
H = np.array([-1.2, .3, 1.7, 4.1])
L = 1/3
B = .417


def average(fn, cuts=()):
    x, w = np.polynomial.legendre.leggauss(16)
    edges = np.unique(np.r_[0., cuts, 1.])
    return sum(wi*(b-a)*.5*fn((a+b+(b-a)*xi)*.5)
               for a, b in zip(edges, edges[1:]) for xi, wi in zip(x, w))


def nonflat():
    dk = np.array([.11, -.07, -.16, .21])
    dc = np.array([-.2, .1, .02, .14])
    dh = np.array([-.5, 1., -.4, .25])
    db = -.45
    eps = 2.e-6
    variants = {"base": {}, "reversed": {"reverse": True},
                "groups": {"groups": [0, 0, 1, 1]}, "normalized": {"normalized": True}}
    diffs = {}
    for name, opts in variants.items():
        actual = ray(K, C, H, b=B, dk=dk, dc=dc, dh=dh, db=db, **opts)
        full = [ray(K+t*dk, C+t*dc, H+t*dh, b=B+t*db, **opts)[0] for t in (eps, -eps)]
        fd = (full[0]-full[1])/(2*eps)
        close(actual[1], fd, 1.e-9)
        diffs[name] = dict(jvp=actual[1], fd=fd)
    bgrad = ray(K, C, H, b=B, db=1.)[1]
    geom = ray(K, C, H, b=B, dk=dk)[1]
    shift = ray(K, C, H, b=B, dk=dk, dh=1.)[1]
    close(shift, geom-L*bgrad)
    close(ray(K, C, H, b=B, dk=dk, dh=1., db=L)[1], geom)
    close(ray(K, C, H, b=B, db=1.), ray(K, C, H, b=B+4, db=1.))
    close(ray(K, C, H+.75, b=B+L*.75), ray(K, C, H, b=B))
    close(ray(K, .27, H, b=B, dk=dk, dh=dh, db=db), [.27, 0.])

    def integrated(h):
        return average(lambda b: ray(K, C, h, b=b, db=1.), (L*h) % 1.)

    value, deriv = integrated(H)
    close(integrated(H+.75), [value, 0.])
    close(deriv, 0.)
    if abs(bgrad) < 1.e-8:
        raise ArithmeticError("nonflat witness not informative")
    return dict(mixed=diffs, db=bgrad, dk=geom, uniform_height=shift,
                phase_mean=value, integrated_db=deriv)


def flat():
    dh = np.array([-.5, .4, .1, .7])
    cov = covariance(K, C, dh)
    mu = K@C

    def branch(p, **opts):
        result = ray(K, C, 0., b=p, dh=dh, **opts)
        close(result[0], mu)
        return result[1]

    details = {}
    for p in (.125, .5, .875):
        fwd, rev = branch(p), branch(p, reverse=True)
        close(fwd, L*kappa(p)*cov)
        close(rev, -L*kappa(1.-p)*cov)
        close(ray(K, C, 0., b=p, db=1.)[1], 0.)
        close(ray(K, C, 0., b=p, dh=1.)[1], 0.)
        close(branch(p, normalized=True), 0.)
        close(branch(p, groups=[0]*4), 0.)
        close(branch(p, groups=list(range(4))), fwd)
        grouped = branch(p, groups=[0, 0, 1, 1])
        pi = K.reshape(2, 2).sum(axis=1)
        cg, dg = [(K*v).reshape(2, 2).sum(axis=1)/pi for v in (C, dh)]
        close(grouped, L*kappa(p)*covariance(pi, cg, dg))
        details[str(p)] = dict(kappa=float(kappa(p)), original=fwd, reversed=rev,
                              mean_order=.5*(fwd+rev), groups=grouped)
    avg = average(lambda p: kappa(p))
    orig = average(lambda p: branch(p))
    rev = average(lambda p: branch(p, reverse=True))
    close(orig, L*avg*cov)
    close(orig+rev, 0.)
    close(kappa([0., .5, 1.]), [1.-1./np.expm1(1.), 2*np.tanh(.25), -1./np.expm1(-1.)-1.])
    for total in (.01, .7, 1., 5., 20.):
        vals = kappa(np.linspace(0., 1., 101), total)
        if not (vals[0] > 0 and (np.diff(vals) > 0).all()):
            raise ArithmeticError("phase monotonicity")
        close(ray(total*K, C, 0., dh=dh)[1], L*kappa(.5, total)*cov)
    witness = (np.full(4, .25), [0., .5, .5, 1.], 0.)
    d = [.5, 0., 1., .5]
    before = ray(*witness, dh=d)[1]
    after = ray(*witness, dh=d, groups=[0, 0, 1, 1])[1]
    close([before, after], [0., L*kappa(.5)/16])
    # At a knot the two sides need different adjacent pairs.
    def value(t):
        return ray(K, C, t*dh, b=0.)[0]

    endpoint = L*np.array([kappa(1.), kappa(0.)])
    side = [sum(K*(C-mu)*dh*np.where(sign*dh > 0, endpoint[0], endpoint[1]))
            for sign in (1., -1.)]
    fd = [(value(t)-value(0.))/t for t in (1.e-6, -1.e-6)]
    close(fd, side, 1.e-8)
    return dict(covariance=cov, by_phase=details, kappa_mean=avg, integrated_layer=orig,
                integrated_reverse=rev, group_counterexample=[before, after],
                knot_right_left=side, knot_fd=fd, knot_floor=branch(0.))


def limits():
    predicted = L*kappa(.5)/6
    smooth = density_limit(72)
    close(smooth, density_limit(48), 1.e-13)
    seq = {}
    for n in (8, 16, 32, 64, 128):
        x = -1+(2*np.arange(n)+1.)/n
        val = ray(np.ones(n)/n, (1+x)/2, 0., dh=x)[1]
        close(val, predicted*(1.-n**-2))
        d = smooth_density(n)
        seq[str(n)] = dict(surface=val, depth=d, depth_error=abs(d-smooth))
    errors = [v["depth_error"] for v in seq.values()]
    if np.any(np.diff(errors) >= 0) or errors[-1] >= 2.e-4:
        raise ArithmeticError("density test did not approach analytic limit")
    layers = {}
    for delta in (.04, .01, .0025):
        def at(height):
            return ray([.5, .5], [1., 0.], [height, 0.], lam=1./delta, dh=[1., 0.])
        same = at(0.)
        front = at(np.sqrt(delta))
        back = at(-np.sqrt(delta))
        close(same, [.5, kappa(.5)/(4*delta)], 1.e-12)
        close(front, [1./(1.+np.exp(-.5)), 0.], 1.e-12)
        close(back, [1.-front[0], 0.], 1.e-12)
        layers[str(delta)] = dict(tied=same.tolist(), front=front.tolist(), back=back.tolist())
    return dict(surface_limit=predicted, depth_limit=smooth, sequence=seq, sheets=layers)


def run():
    return dict(nonflat=nonflat(), flat=flat(), limits=limits())
