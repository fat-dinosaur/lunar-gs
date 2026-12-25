"""Finite-angle, all-directions remainder for rotations at fixed measured rows."""
import numpy as np
from numpy.linalg import norm
from sensor import intersect, CONTRAST, ELL


def expansion(ref, sec, cap):
    """F(a)-F(0) = L p + Q[p,p] + error for p=axis*tan(angle/2)."""
    h, rem, d = intersect(ref, sec)
    D = norm(d, axis=1)
    B = sec.c[:, 2]-h
    m = rem-B[:, None]*d
    z = sec.dir[:, 2]
    v = sec.v
    D0 = (D*z)**2

    def terms(p):
        p = np.array(p)
        linear = 2*np.cross(p, sec.u)
        square = 2*np.outer(sec.u@p, p)-(p@p)*sec.u
        def project(r):
            q = (sec.r@r[:, :, None])[:, :, 0]
            return q[:, :2]-v*q[:, 2:], q[:, 2]

        g1, z1 = project(linear)
        g2, _ = project(square)
        first = np.sum(m*g1, axis=1)*z
        second = (np.sum(m*g1, axis=1)*z1+np.sum(m*g2, axis=1)*z+B*np.sum(g1*g1, axis=1))
        D1 = 2*z*np.sum(d*(z1[:, None]*d-g1), axis=1)
        return first/D0, (second-D1*first/D0)/D0

    L = np.zeros((len(h), 3))
    Q = np.zeros((len(h), 3, 3))
    for j, e in enumerate(np.eye(3)):
        L[:, j], Q[:, j, j] = terms(e)
        for k in range(j):
            xy = terms(e+np.eye(3)[k])[1]
            Q[:, j, k] = Q[:, k, j] = .5*(xy-Q[:, j, j]-Q[:, k, k])
    p = np.tan(cap/2.)
    M = np.sqrt(1+norm(v, axis=1)**2)
    a1 = 2*p*(D+M)
    a2 = p*p*(D+M)
    den = abs(z)*D
    assert np.all(den > a1+a2)
    E1 = 2*den*(a1+a2)+(a1+a2)**2
    E2 = 2*den*a2+(a1+a2)**2
    EN = (norm(m, axis=1)*M+abs(B)*M*M)*(4*p**3+p**4)
    rest = (EN + norm(L, axis=1)*p*E2 + norm(Q, ord=2, axis=(1, 2))*p*p*E1)/(den-a1-a2)**2
    return h, L, Q, rest


def grouped(sec, weights, L, Q, remainder, cap):
    """Group identical observed lines only. Never assume two nearby lines coincide."""
    unique, ids = np.unique(sec.uv[:, 1], return_inverse=True)
    G = np.eye(len(unique))[ids].T*weights
    first = G@L
    second = (G@Q.reshape(-1, 9)).reshape(-1, 3, 3)
    rho = np.tan(cap/2)
    orders = np.array([rho*norm(first, axis=1).sum(),
                       rho**2*norm(second, ord=2, axis=(1, 2)).sum(), abs(weights)@remainder])
    return orders.sum(), orders, first, ids


def bound(ref, sec, cap=.000020, verify=True):
    h, L, Q, rest = expansion(ref, sec, cap)
    total, parts, first, ids = grouped(sec, CONTRAST, L, Q, rest, cap)
    naive = grouped(sec, np.r_[ELL, np.zeros(34)], L, Q, rest, cap)
    worst = first/np.maximum(1e-30, norm(first, axis=1)[:, None])
    actual, _, _ = intersect(ref, sec, cap*worst[ids])
    realised = abs(CONTRAST@(actual-h))
    assert realised < total+1e-8
    if verify:
        # Deterministic oblique axes and both signs at the cap check all three orders.
        idx = np.arange(len(h))
        trial = np.c_[np.cos(idx), np.sin(.6*idx), np.cos(2*idx)]
        trial /= norm(trial, axis=1)[:, None]
        for a in (cap, -.5*cap):
            candidate = intersect(ref, sec, trial*a)[0]
            p = np.tan(a/2)*trial
            approx = h + (L*p).sum(1) + np.einsum("ij,ijk,ik->i", p, Q, p)
            assert np.max(abs(candidate-approx)-rest) < 1e-8
    # Extra horizontal closure tube, specified separately from attitude.
    D = norm(intersect(ref, sec)[2], axis=1)
    alpha = 2*np.sin(cap/2)
    b = np.sqrt(1+norm(sec.v, axis=1)**2)*alpha/(abs(sec.dir[:, 2])-alpha)
    assert min(D-b) > 0
    cost = abs(CONTRAST)@(1/(D-b))
    per_point = max(0., .02-.002-total)/cost
    return dict(horizontal_cost=cost, max_tube_for_20mm_and_guard2_mm=per_point*1000,
                cap_urad=cap*1e6, relative_bound_mm=total*1000, terms_mm=parts*1000,
                ring_bound_mm=naive[0]*1000, aligned_replay_mm=realised*1000)
