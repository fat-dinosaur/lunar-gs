"""Directly compare nuisance elimination, weighted projectors and Schur complements."""
import numpy as np
from numpy.linalg import norm, lstsq, pinv, svd

from layers import mix


def direct(signal, C, W=None, G=None):
    W = np.eye(len(signal)) if W is None else W
    G = np.zeros((0, C.shape[1])) if G is None else G
    stack = np.vstack((W@C, G))
    data = np.r_[W@signal, np.zeros(len(G))]
    correction = lstsq(stack, -data, rcond=1.e-12)[0]
    return norm(data+stack@correction)**2, correction


def trials(count=180, seed=27092):
    rng = np.random.default_rng(seed)
    schur_error, projector_error, pair_error = [], [], []
    for k in range(count):
        n, m = int(rng.integers(5, 10)), int(rng.integers(2, 6))
        r = m if k % 2 else m-1
        U = np.linalg.qr(rng.normal(size=(n, m)))[0]
        V = np.linalg.qr(rng.normal(size=(m, m)))[0]
        C = (U[:, :r]*rng.uniform(.7, 2, r))@V[:, :r].T
        W = np.diag(rng.uniform(.5, 1.8, n))+.02*rng.normal(size=(n, n))
        G = np.diag(rng.uniform(.2, 1., m)*(np.arange(m) < (0, 1, m)[k % 3]))@V.T
        J = rng.normal(size=(n, 3))
        d = rng.normal(size=3)
        signal = J@d
        val, _ = direct(signal, C, W, G)
        X, H = W@C, W@J
        cross = H.T@X
        schur = H.T@H-cross@pinv(X.T@X+G.T@G, rcond=1.e-12)@cross.T
        schur_error.append(abs(val-d@schur@d))
        stack = np.vstack((X, G))
        data = np.r_[W@signal, np.zeros(m)]
        projector_error.append(abs(val-norm(data-stack@pinv(stack, rcond=1.e-12)@data)**2))
        e, o = rng.normal(size=(2, n))
        both = np.r_[e+o, e-o]
        L = (.0, .1, 1.)[k % 3]
        joint, _ = direct(both, np.vstack([C, C]), G=np.sqrt(L)*np.eye(m))
        coefficients = U[:, :r].T@e
        residual = norm(e-U[:, :r]@coefficients)**2
        singular = np.diag(U[:, :r].T@C@V[:, :r])
        predicted = 2*(norm(o)**2+residual+sum(L/(2*singular**2+L)*coefficients**2))
        pair_error.append(abs(joint-predicted))
    peaks = [max(x) for x in (schur_error, projector_error, pair_error)]
    assert max(peaks) < 1.e-8
    return dict(seed=seed, trials=count, schur_error=peaks[0], projector_error=peaks[1],
                mean_difference_error=peaks[2])


def degeneracies():
    n = 16
    y = np.arange(n)
    d = np.cos(2*np.pi*y/4+.21)
    g = .4+.2*d
    eye = np.eye(n)
    K = .8*eye+.1*(np.roll(eye, 1, axis=1)+np.roll(eye, -1, axis=1))
    cov = K@(d*g)-(K@d)*(K@g)
    fixed = K@g

    def response(tau):
        return 2*np.tanh(tau/4)*cov

    def rows(t, tau):
        masses = tau*np.c_[.5+t*d, .5-t*d]
        return np.stack([mix(row, masses) for row in K])

    A = rows(.2, 1.2)
    alt_g = np.linalg.solve(A, fixed)
    assert min(alt_g) > 0 and max(alt_g) < 1.
    assert norm(alt_g-g) > 1.e-3 and norm(A@alt_g-fixed) < 1.e-12
    e1, e2 = response(1.2), response(2.)
    J = np.r_[e1, e1]
    C = np.vstack((K, K))
    no_prior, _ = direct(J, C)
    constrained, _ = direct(J, C, G=.1*eye)
    separate, _ = direct(np.r_[J, J], np.vstack((C, C)))
    mixed, _ = direct(np.r_[J, e2, e2], np.vstack((C, C)))
    assert max(no_prior, separate) < 1.e-20 and 0 < constrained < norm(J)**2
    assert abs(mixed-norm(e1-e2)**2) < 1.e-12 and mixed > 0
    # A semidefinite prior permits constant corrections but penalizes varying ones.
    D = eye-np.roll(eye, 1, axis=1)
    dc = np.ones_like(J)
    flat_prior, _ = direct(dc, C, G=D)
    textured_prior, _ = direct(J, C, G=D)
    assert flat_prior < 1.e-20 and textured_prior > .00001

    # Shared visible material versus two disjoint supports.
    odd = np.array([1., -1.])
    overlap, _ = direct(odd, np.ones((2, 1)))
    disjoint, _ = direct(odd, np.eye(2))
    assert abs(overlap-2.) < 1.e-14 and disjoint == 0.
    kink = [(.8-.2)/(2*h) for h in (.1, .01, .001)]
    # At material g=0, a positive brightness change cannot be cancelled by a negative update.
    walls = [min((s+t)**2 for t in (0., max(-s, 0.))) for s in (1., -1.)]
    assert walls == [1., 0.]

    # Squaring condition numbers can make an exactly unidentifiable signal appear strong.
    thin = np.diag([1., 1.e-9])
    j = np.array([0., 1.])
    true, v = direct(j, thin)
    naive = j@j-j@thin@pinv(thin.T@thin, rcond=1.e-12)@thin.T@j
    assert true < 1.e-20 and naive == 1.
    return dict(finite_scalars=dict(new_material_min=min(alt_g), new_material_max=max(alt_g),
                                  material_change_norm=norm(alt_g-g), image_change_fixed=norm(A@g-fixed),
                                  image_change_adjusted=norm(A@alt_g-fixed)),
                pair=dict(fixed=norm(J)**2, profiled=no_prior, ridge_001=constrained,
                          common_multi=separate, different_multi=mixed, smooth_dc=flat_prior,
                          smooth_variation=textured_prior),
                occlusion=dict(shared=overlap, disjoint=disjoint, hard_difference_quotient=kink),
                one_sided=walls, rank_cutoff=dict(exact=true, squared_naive=naive, change=norm(v)))


def higher_order():
    """Two row-stochastic views, constant rank, hidden first derivative, visible second jet."""
    K = np.array([[.8, .2], [.2, .8]])
    B = np.array([[.3, -.3], [-.3, .3]])
    C = np.vstack([K, K])
    D, E = C@B, np.vstack([K@B, -K@B])
    g = np.array([.75, .25])
    a = -B@g
    assert norm(D@g+C@a) < 1.e-14
    second, _ = direct(E@g+D@a, C)
    assert abs(second-norm(E@g)**2) < 1.e-14 and second > 0
    ratios = {}
    for t in (.2, .05, .01, .001):
        moved = C+t*D+t*t*E
        assert moved.min() > 0 and np.max(abs(moved.sum(axis=1)-1.)) < 1.e-14
        loss, update = direct((moved-C)@g, moved)
        assert min(g+update) > 0. and max(g+update) < 1.
        ratios[str(t)] = loss/t**4
    assert abs(ratios["0.001"]/second-1.) < .002
    # Linearized first-order motion depends on the residual, even at identical J,C.
    C0 = np.ones((2, 1))
    j = np.array([1., -1.])
    offsets = []
    for residual in (np.zeros(2), np.ones(2)*.01, .01*j, -.01*j):
        _, change = direct(residual, np.column_stack((j, C0)))
        offsets.append(change[0])
    assert np.allclose(offsets, [0., 0., -.01, .01], atol=1.e-14)
    return dict(first=norm(D@g+C@a), second=second, loss_div_t4=ratios,
                linear_step_residuals=offsets)
