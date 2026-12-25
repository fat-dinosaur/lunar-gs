"""Sharp bounded image-gradient problem and a different, finite ray-error model."""
import numpy as np
from numpy.linalg import norm
from scipy.optimize import brentq, minimize, root


def constrained(u, g, ell, z, limit=.005, delta=.02):
    m, n = u.shape[:2]
    s = norm(g, axis=1)
    U = u - u.mean(axis=1, keepdims=True)
    ll = ell @ ell
    q = np.kron(s, ell) * delta / ll
    # Each gradient is along its secondary's disparity direction. Divide by
    # limit so each unknown pair now lies in the unit disk.
    raw = np.zeros((m*n, 2*m))
    for i in range(m):
        raw[i*n:i*n+n, 2*i:2*i+2] = limit * U[i]
    M = raw - np.kron(np.outer(s, s)/(s@s), np.eye(n) - np.outer(ell, ell)/ll) @ raw
    gram, rhs = M.T @ M / (q @ q), M.T @ q / (q @ q)

    def objective(v):
        return .5*v @ gram @ v - rhs @ v, gram @ v - rhs

    def slack(v):
        return 1 - (v.reshape(m, 2)**2).sum(1)

    opt = minimize(objective, np.zeros(2*m), jac=True, method="SLSQP",
                   constraints={"type": "ineq", "fun": slack},
                   options={"ftol": 1e-13, "maxiter": 500})
    v = opt.x
    active = np.where(slack(v) < 1e-6)[0]

    def kkt(t):
        w, multipliers = t[:2*m], np.zeros(m)
        multipliers[active] = t[2*m:]
        return np.r_[objective(w)[1] + w * np.repeat(multipliers, 2), slack(w)[active]]

    if norm(rhs) < 1e-12:
        v = np.zeros_like(v)
    elif len(active):
        refined = root(kkt, np.r_[v, np.zeros(len(active))], tol=1e-12)
        if norm(kkt(refined.x)) < 1e-9:
            v = refined.x[:2*m]
    V = v.reshape(m, 2)
    V = V / np.maximum(norm(V, axis=1, keepdims=True), 1.)
    residual = M @ V.flatten() - q
    vals = (raw @ V.flatten()).reshape(m, n)
    avg = s @ vals / (s @ s)
    h = avg + (delta-ell@avg)*ell/ll
    errors = np.outer(s, h) - vals
    np.testing.assert_allclose(errors.flatten(), -residual, atol=1e-12, rtol=0)
    np.testing.assert_allclose(ell @ h, delta, atol=1e-12, rtol=0)
    # Minimize the first-order affine minorant over the product of disks.
    grad = (2 * M.T @ residual).reshape(m, 2)
    gap = float(np.sum(V*grad) + norm(grad, axis=1).sum())
    upper = norm(residual)
    lower = np.sqrt(max(0., upper**2 - max(0., gap)))
    old = norm(s) * max(0., delta-limit*abs(ell@z)) / norm(ell)
    assert old <= upper + 1e-11 and upper-lower < 1e-9
    return dict(gradient_limit=limit, old_floor_px=old, min_norm_interval_px=[lower, upper],
                min_rms_interval_px=np.array([lower, upper])/np.sqrt(m*n),
                witness_gradients=limit*V, witness_span_m=float(np.ptp(h)))


def ray_bounds(g, z, ell, delta=.02):
    # g_i'=(1+t_i)g_i, across three secondary cameras.
    limits = np.array([.011, .013, .015])
    D = ell @ z
    wanted = -delta / (D+delta)
    tbox = np.full(3, wanted)
    assert np.max(abs(tbox)/limits) < 1 and norm(tbox/limits) > 1
    scale = norm(g, axis=1) * (D+delta)
    hidden = (1+tbox[:, None, None]) * g[:, None, :] * (z*(1+delta/D))[:, None]
    np.testing.assert_allclose(hidden, g[:, None, :] * z[:, None], atol=1e-12, rtol=0)

    def optimum(lam):
        return wanted * (scale*limits)**2 / ((scale*limits)**2 + lam)

    lam = brentq(lambda r: norm(optimum(r)/limits)-1, 0, 1., xtol=1e-17)
    trial = optimum(lam)
    trial /= max(1., norm(trial/limits))
    contrast = scale * (trial - wanted)
    normal = contrast/norm(contrast)
    # Support plane against the entire ellipsoid, valid for any trial normal.
    lower = (-wanted*(scale@normal) - norm(limits*scale*normal)) / norm(ell)
    assert lower > 0
    np.testing.assert_allclose(lower, norm(contrast)/norm(ell), atol=1e-10, rtol=0)
    b = (g*(1+trial[:, None])).ravel()
    k = b - g.ravel()
    centered = z-z.mean()
    rest = centered - D*ell/(ell@ell)
    h = delta*ell/(ell@ell) - (b@k)/(b@b)*rest
    upper = norm(np.outer(h, b) + np.outer(centered, k))
    np.testing.assert_allclose(ell@h, delta, rtol=0, atol=1e-12)
    np.testing.assert_allclose(upper**2, norm(contrast)**2/(ell@ell) +
                               norm(rest)**2 * norm(k-b*(b@k)/(b@b))**2, atol=1e-11)
    # A uniform fractional error gives another feasible, often better bound.
    same = -1/norm(1/limits)
    uniform = norm(g) * abs(delta + (D+delta)*same)/norm(ell)
    assert min(uniform, upper) >= lower-1e-12
    return dict(axes=limits, exact_cancel_relative_change=wanted,
                box_required_fraction=max(abs(tbox)/limits),
                ellipsoid_required_radius=norm(tbox/limits),
                ellipsoid_support_normal=normal, trial_relative_change=trial,
                min_norm_interval_px=[lower, min(uniform, upper)],
                min_rms_interval_px=np.array([lower, min(uniform, upper)])/np.sqrt(3*len(z)))


def joint_threshold(a, rays, d, x, z, gamma=.01, limit=.005):
    """Exact finite joint cancellation certificate for these local coefficients."""
    rows = []
    for m in [1, 2, 3]:
        b, baseline = a[1:m+1, :, :2], d[1:m+1]
        g = (b @ baseline[:, :, None])[:, :, 0]
        s = norm(g, axis=1)
        # Upper bound the best minimum by a single active pair i,j.
        bounds = []
        for i in range(m):
            e = g[i]/s[i]
            for j in range(m):
                vec = b[i]@baseline[j]/s[i]
                fun = lambda t: t - limit*norm(vec - t*e)
                bound = brentq(fun, 0., 1., xtol=1e-17)
                v = vec - bound*e
                v /= norm(v)
                p = limit*v/(1+limit*(e@v))
                q = b[i].T@p/s[i]
                bounds.append((bound, i+1, j+1, q))
        bound, i, j, q = min(bounds, key=lambda a: a[0])
        c = (1+gamma)*q
        t = 1/((1+gamma)*(1-baseline@q)) - 1
        assert max(t) <= 0
        threshold = 1 - 1/((1+gamma)*(1-bound))
        np.testing.assert_allclose(max(abs(t)), threshold, atol=1e-13, rtol=0)
        H = np.eye(3)
        H[-1] = np.r_[c, 1+gamma]
        gradients, angles, residual = [], [], []
        for k in range(m):
            new_g = (1+t[k])*g[k]
            M = np.eye(2) + np.outer(new_g, np.linalg.solve(b[k].T, c))
            gradients.append(norm(M-np.eye(2), 2))
            P = np.c_[b[k], g[k]]
            new_p = np.c_[b[k], new_g]
            restored = np.linalg.solve(M, new_p) @ H
            np.testing.assert_allclose(restored, P, atol=1e-12, rtol=0)
            residual.append(np.max(abs(np.c_[x, z]@(restored-P).T)))
            r = rays[k+1]
            altered = r - np.r_[t[k]*baseline[k], 0.]
            angles.append(np.degrees(np.arctan2(norm(np.cross(r, altered)), r@altered)))
        assert max(gradients) <= limit + 1e-12
        assert min(baseline@q) >= bound - 1e-12
        # Different metric: minimize the largest absolute angular deflection.
        def angular(k, projection):
            dt = 1/((1+gamma)*(1-projection)) - 1
            r = rays[k+1]
            altered = r - np.r_[dt*baseline[k], 0.]
            return np.degrees(np.arctan2(norm(np.cross(r, altered)), r@altered))

        lower = [(angular(jj-1, min(m0, gamma/(1+gamma))), ii, jj, v)
                 for m0, ii, jj, v in bounds]
        angle_opt, ii, jj, v = max(lower, key=lambda a: a[0])
        angles2 = [angular(k, baseline[k]@v) for k in range(m)]
        grad2 = [s[k]*norm(np.linalg.solve(b[k].T, v))/(1-baseline[k]@v)
                 for k in range(m)]
        assert max(grad2) <= limit+1e-12 and min(1-baseline@v) > 0
        assert abs(angle_opt-max(angles2)) < 1e-11
        H[-1, :2] = (1+gamma)*v
        for k in range(m):
            altered_g = g[k]/((1+gamma)*(1-baseline[k]@v))
            M = np.eye(2) + np.outer(altered_g, np.linalg.solve(b[k].T, H[-1, :2]))
            candidate = np.linalg.solve(M, np.c_[b[k], altered_g]) @ H
            np.testing.assert_allclose(candidate, np.c_[b[k], g[k]], atol=1e-12, rtol=0)
        angle_info = dict(exact_threshold_deg=angle_opt, witness_c=(1+gamma)*v,
                          tight_gradient_view=ii+1, tight_ray_view=jj+1,
                          angles_deg=angles2, gradients=grad2)
        rows.append(dict(views=m+1, angular_optimum=angle_info,
                         exact_threshold=threshold, tight_gradient_view=i+1,
                         tight_ray_view=j+1, upper_bound_min_projection=bound,
                         witness_c=c, relative_changes=t, gradients=gradients,
                         witness_ray_angles_deg=angles, restored_max_px=max(residual)))
    return rows
