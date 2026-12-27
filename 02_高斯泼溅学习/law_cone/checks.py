"""Single-worker checks. Uses synthetic arrays and only group 0 A fixtures."""
from dataclasses import fields, replace
from inspect import signature
from develop import np, simulate_a, compile_grid, vectors, custom, truth, prepare, solve
from law_cone import (D, N, TRACE, I0, _measure, _vectors, _predict, _curve, _tangent,
                      _stencil, _FILTER, _contrast)
from unknown_law import Layout
from unknown_law.geometry import X, Y, DEPTH
from pit_forward.model import profile
from scipy.ndimage import map_coordinates, laplace

close = np.testing.assert_allclose


def analytic():
    # Two opposite-signed depths, interiors and clipped endpoints. No simulator.
    a = np.sin(np.arange(N)*2*np.pi/N)
    b = np.cos(np.arange(N)*2*np.pi/N)
    d = DEPTH[:, None]
    for target, exponent in ((-.375, .3), (.125, 1.), (0., .5), (1.671875, 0.),
                             (.05078125, .625), (-1., .1), (3., .5)):
        u, v = (target-d)*a+target*exponent*b, d*b
        p = _predict(u, v)
        close(p.depth_m, target, atol=1.e-13)
        assert (p.exponent is None) == (target == 0.)
        if target:
            close(p.exponent, exponent, atol=2.e-13)
        assert p.edge == (target in (-1., 3.))
        close([p.kappa, p.eta], np.sqrt(.5), atol=1.e-13)
        close(p.score, np.sqrt(p.flat_mse), atol=1.e-13)
    for factor, expected in ((0., (1., 1.)), (1., (1., 0.)), (-2., (0., 0.))):
        close(np.array(_tangent(-d*a, factor*d*a))*np.sqrt(2.), expected, atol=1.e-12)
    no_signal = _predict(np.broadcast_to(a, (33, N)), np.zeros((33, N)))
    assert no_signal.depth_m == no_signal.score == 0.
    close(_FILTER.sum(axis=1), 1.)
    close(_FILTER, _FILTER.T)
    close(np.sum(np.linalg.eigvalsh(_FILTER)**2)**2, TRACE)
    # A native quadratic has exact box error curvature/32 per axis at pitch one.
    y, x = np.indices((96, 96))
    f = lambda r, c: .01*(2*r*r+.5*r*c-c*c)
    integrated = sum(f(y+i, x+j) for i in (-.25, .25) for j in (-.25, .25))/4.
    close((integrated-laplace(integrated)/32.)[1:-1, 1:-1], f(y, x)[1:-1, 1:-1],
          atol=5.e-13, rtol=0.)
    # 1D alias: samples a quarter pixel apart, opposite low-frequency signs.
    for phase in (0., .25):
        u = np.arange(-10, 11)+phase
        k = 4*np.pi+.1
        s = np.mean([np.cos(k*(u+t)) for t in (-.25, .25)], axis=0)
        close(s, (-1. if phase == 0. else 1.)*np.cos(.025)*np.cos(.1*u), atol=2.e-14)
    print("analytic cone, rank, filtering and alias checks passed; trace", TRACE)


def brute(u, v):
    # Direct four-point interpolation at every depth, no Gram matrix.
    loss, coef = _curve(u, v)
    for i, d in enumerate(D):
        j = max(0, min(29, int(np.searchsorted(DEPTH, d, side="right"))-2))
        xs = DEPTH[j:j+4]
        weight = []
        for k, x in enumerate(xs):
            other = np.delete(xs, k)
            weight.append(np.prod((d-other)/(x-other)))
        r, b = weight @ u[j:j+4], weight @ v[j:j+4]
        t = np.clip(np.linalg.lstsq(b[:, None], r, rcond=None)[0][0], 0., 1.) if i != I0 else 0.
        assert abs(coef[i]-t) < 1.e-9
        assert abs(np.mean((r-t*b)**2)-loss[i]) < 2.e-14


def midpoint(pair, geo, u, v):
    # Independently reproject at all 32 midpoints with the original A cameras.
    ds = np.r_[.5*(DEPTH[1:]+DEPTH[:-1]), 3.]
    z, zx, zy = profile(X, Y, ds[:, None], pair.shape)
    rc = []
    for view in pair.views:
        c, r, ok = view.local(*np.broadcast_arrays(X, Y, z))
        assert ok.all()
        rc.append([r, c])
    sun, obs = vectors(pair)
    alt = prepare(Layout(np.array(rc), np.stack((zx, zy))), suns=sun, observers=obs)
    exact = _vectors(_measure(pair.images, alt), alt)
    rows, w = _stencil((ds+1.)*8.)
    errors = []
    for matrix, truth_mat in zip((u, v), exact, strict=True):
        delta = (np.einsum("ni,nij->nj", w, matrix[rows])-truth_mat)[:-1]
        errors.extend([np.sqrt(np.mean(delta**2)), np.max(abs(delta))])
    print("midpoint log residual, axis RMS/max", *errors)
    assert errors[1] < 5.e-5 and errors[3] < 5.e-6
    # Interpolation of a known native sinusoid; excludes the intentional prefilter.
    yy, xx = np.indices((96, 96))
    for period in (6., 3.):
        f = lambda y, x: .1*np.cos((.8*x-.6*y)*(2.*np.pi/period))
        delta = np.stack([map_coordinates(f(yy, xx), pos, order=3)-f(*pos) for pos in geo.rc])
        print("native sinusoid period", period, "RMS/max", np.sqrt(np.mean(delta**2)), abs(delta).max())


def single():
    anchor = simulate_a(0, "P", law="ls", noise=.002)
    grid = compile_grid(anchor)
    sun, obs = vectors(anchor)
    geo = prepare(grid, suns=sun, observers=obs)
    assert tuple(signature(solve).parameters) == ("images", "geometry")
    assert {f.name for f in fields(geo)} == {"rc", "sums", "lambert", "law_axis"}
    assert all(type(getattr(geo, f.name)) is np.ndarray for f in fields(geo))
    signal = anchor.images
    p = solve(signal, geo)
    poisoned = replace(anchor, law="poison", noise=-9., sub=888)
    geo2 = prepare(compile_grid(poisoned), suns=sun, observers=obs)
    # Input order, other images, and external labels may not influence the prediction.
    empty = solve(np.ones_like(signal)*np.array([.1875, 1.])[:, None, None], geo2)
    assert empty.score == empty.depth_m == empty.raw_m == 0.
    assert solve(poisoned.images, geo2) == p
    scaled = solve(signal*np.array([2.e-190, 3.e190])[:, None, None], geo)
    close([scaled.depth_m, scaled.score], [p.depth_m, p.score], rtol=0., atol=1.e-10)
    swap = prepare(Layout(grid.rc[::-1], grid.slopes), suns=sun[::-1], observers=obs[::-1])
    q = solve(signal[::-1], swap)
    close([q.depth_m, q.score], [p.depth_m, p.score], rtol=0., atol=1.e-11)
    for bad in (anchor, np.zeros_like(signal), -signal, signal[0], signal.astype("f4"),
                np.full_like(signal, np.nan)):
        try:
            solve(bad, geo)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    assert solve(np.where(signal > signal.mean(), 1.e200, 1.e-200), geo).score >= 0.
    for law, sigma, pair in custom(0, anchor, sun, obs, truth(0, "P").depth):
        if law != "mix":
            close(pair, simulate_a(0, "P", law=law, noise=sigma).images, rtol=0., atol=1.e-15)
    u, v = _vectors(_measure(signal, geo), geo)
    brute(u, v)
    midpoint(anchor, geo, u, v)
    print("single-pair, generator, direct 4097-depth check passed")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    analytic()
    single()
