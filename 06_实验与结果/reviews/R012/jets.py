"""Pointwise necessary and sufficient camera jets, not a band-limited attitude fit."""

from g13 import np, norm, unit, at, tr, SIGMA, Rotation


def reference_cov(s):
    # Preserve reference first derivative exactly in a ray-adapted 3-D basis.
    _, n, *_ = s["cams"][0].bundle(s["u"][0])

    def basis(j):
        return np.concatenate((j, n[:, None]), axis=1)

    T = np.linalg.solve(basis(s["K"][0]), basis(s["J"][0]))
    return T @ SIGMA @ tr(T)


def data(s, i):
    cam = s["cams"][i]
    uv = s["u"][i]
    c, n0, ns, cd, nl, A = cam.bundle(uv)
    r = s["Y"] - c
    n = unit(r)
    rho = norm(r, axis=1)
    # Shortest rotation sends the measured detector direction onto the new point.
    rot = np.cross(n0, n)
    assert norm(rot, axis=1).max() < 1e-4
    factor = np.ones(len(rot))
    size = norm(rot, axis=1)
    np.divide(np.arcsin(size), size, out=factor, where=size > 0)
    R = Rotation.from_rotvec(rot * factor[:, None]).as_matrix()
    assert norm(at(R, n0) - n, axis=1).max() < 1e-14
    e = unit(at(R, ns))
    E = np.stack([e, np.cross(n, e)], axis=2)
    beta = norm(ns, axis=1) * rho
    J = s["J"][i]
    F = J @ SIGMA @ tr(J)
    W = np.linalg.inv(F)
    target = beta**2 / W[:, 0, 0]
    return dict(
        cam=cam,
        uv=uv,
        c=c,
        cd=cd,
        n=n,
        n0=n0,
        ns=ns,
        A=A,
        rho=rho,
        R=R,
        E=E,
        beta=beta,
        F=F,
        W=W,
        t=target,
    )


def margin(d, S):
    E = d["E"]
    eig = np.linalg.eigvalsh(tr(E) @ S @ E)
    return np.minimum(d["t"] - eig[:, 0], eig[:, 1] - d["t"])


def lift(d, S, no_twist=False):
    E, n, cam, uv = d["E"], d["n"], d["cam"], d["uv"]
    W, rho, A = d["W"], d["rho"], d["A"]
    G = np.linalg.inv(tr(E) @ S @ E)
    # The only scalar compatibility equation when detector orientation is free.
    q = (G[:, 0, 0] - G[:, 1, 1]) / 2
    u = G[:, 0, 1]
    val = (1 / d["t"] - np.trace(G, axis1=1, axis2=2) / 2) / np.hypot(q, u)
    if not no_twist:
        assert max(abs(val)) < 1
    val = np.clip(val, -1, 1)
    choices = 0.5 * (np.arctan2(u, q)[:, None] + np.arccos(val)[:, None] * np.array([-1.0, 1.0]))
    choices = (choices + np.pi / 2) % np.pi - np.pi / 2
    angle = choices[np.arange(len(n)), np.argmin(abs(choices), axis=1)]
    if no_twist:
        angle[:] = 0
    # R twists in the local coordinate chart. Conjugation deals with handedness.
    T = Rotation.from_rotvec(n * angle[:, None]).as_matrix() @ d["R"]
    U = tr(A) @ T @ A
    assert np.linalg.det(U).min() > 0.999999
    ctr = norm(at(T, d["n0"]) - n, axis=1)
    a = at(tr(E), at(T, d["ns"])) * rho[:, None]
    ga = at(G, a)
    orth = np.stack([-ga[:, 1], ga[:, 0]], axis=1)
    c0 = W[:, 0, 0]
    c1 = W[:, 0, 1]
    a2 = a * (c1 / c0)[:, None]
    comp = (W[:, 1, 1] - c1**2 / c0) / np.sum(orth * at(G, orth), axis=1)
    other = orth * np.sqrt(comp)[:, None]
    _, _, _, w = cam.pose(uv[:, 1])
    base_l = at(A, np.cross(w, at(tr(A), n)))
    aim = at(tr(E), d["cd"] + rho[:, None] * base_l)
    b = np.where((np.sum(other * (aim - a2), axis=1) > 0)[:, None], a2 + other, a2 - other)
    new_l = (at(E, b) - at(E, at(tr(E), d["cd"]))) / rho[:, None]
    # Body rotation of U: R(l) U'(l) detector = new_l - base_l.
    detector = at(tr(A), d["n0"])
    omega = np.cross(detector, at(tr(A @ U), new_l - base_l))
    check_l = base_l + at(A @ U, np.cross(omega, detector))
    Q = np.stack([rho[:, None] * at(T, d["ns"]), d["cd"] + rho[:, None] * check_l, n], axis=-1)
    K = np.linalg.inv(Q)[:, :2]
    err = norm(K @ S @ tr(K) - d["F"], axis=(-2, -1))
    assert err.max() < 1.0e-11 and ctr.max() < 2.0e-14
    idx = np.argsort(uv[:, 1])
    diff = tr(U[idx[:-1]]) @ U[idx[1:]]
    dt = np.diff(uv[idx, 1]) * cam.T
    assert min(dt) > 0
    rate = Rotation.from_matrix(diff).magnitude() / dt
    i, j = idx[:-1], idx[1:]
    derivative = at(U, np.cross(omega, detector)) / cam.T
    acc1 = 2 * norm(at(U[j] - U[i], detector[i]) - dt[:, None] * derivative[i], axis=1) / dt**2
    acc2 = 2 * norm(at(U[j] - U[i], detector[j]) - dt[:, None] * derivative[j], axis=1) / dt**2
    return dict(
        min_dt_us=min(dt) * 1e6,
        min_margin_m2=margin(d, S).min(),
        min_required_accel_rad_s2=max(max(acc1), max(acc2)),
        max_angle_urad=Rotation.from_matrix(U).magnitude().max() * 1e6,
        worst_secant_rad_s=max(rate),
        max_required_knot_rate_rad_s=norm(omega, axis=1).max() / cam.T,
        max_direction_error=ctr.max(),
        max_cov_error_px2=err.max(),
        min_abs_determinant=abs(np.linalg.det(Q)).min(),
    )


def gain(cam, uv, rho, cap):
    # Norm bounds for the declared piecewise cubic camera interpolation, within 1 pixel.
    assert max(abs(uv[:, 1] - cam.seed)) < 97 and cam.cam.k >= 0

    def envelope(poly):
        h = np.diff(poly.x)
        c = norm(poly.c, axis=-1)
        assert c.shape == (4, len(h))
        return max(3 * h * h * c[0] + 2 * h * c[1] + c[2])

    pos_speed = envelope(cam.pos)
    rot_speed = envelope(cam.rot.interpolator)
    radial = min(rho) - pos_speed
    assert radial > 0
    return np.hypot(abs(cam.cam.pitch) / cam.cam.f, rot_speed + pos_speed / radial + cap * cam.T)


def obstruction(d):
    # Necessary for all rotations taking the detector vectors to these fixed points.
    # Use stable differences in a tangent direction to remove arbitrary local twist.
    A, cam = d["A"], d["cam"]
    t = (d["uv"][:, 1] - d["uv"][0, 1]) * cam.T
    idx = np.argsort(t)
    u = at(tr(A), d["n0"])
    y = at(tr(A), d["n"])
    e = at(tr(A), d["E"][:, :, 0])
    width = 2 * abs(cam.cam.pitch) / cam.cam.f
    cap = width * 12 * np.pi
    accel = cap * 12 * np.pi + cap**2

    def angle(p, q):
        return np.arctan2(norm(np.cross(p, q), axis=-1), np.sum(p * q, axis=-1))

    i, j = idx[:-1], idx[1:]
    required = max(abs(angle(u[i], u[j]) - angle(y[i], y[j])) / (t[j] - t[i]))
    pix_gain = gain(cam, d["uv"], d["rho"], cap)
    peak_bounds = []
    sum_bounds = []
    # For each central sample use its actual detector derivative direction, sign included.
    es = unit(at(tr(A), d["ns"]))
    req = []
    for i, j, k in zip(idx, idx[1:], idx[2:]):
        a, b = t[j] - t[i], t[k] - t[j]
        w = np.array([b, -a - b, a]) / (a + b)
        ids = [i, j, k]
        time = np.array([-a, 0.0, b])
        C = u[ids] @ u[j]
        S = (u[ids] - u[j]) @ es[j]
        K = (y[ids] - y[j]) @ e[j]
        # The angular cap applies at the centre of the image patch, not this knot.
        limit = 0.00021 + cap * abs(t[j]) + angle(u[j], y[j])
        loss = 2 * np.sin(limit / 2) ** 2 * abs(w @ S) + cap * (
            abs((w * time) @ C) + np.sin(limit) * abs((w * time) @ S)
        )
        # Add an explicit guard for arithmetic noise, not interval arithmetic.
        slack = abs(w @ (K - S)) - loss - 2e-14
        req.append((2 * slack / (a * b), i, j, k, slack))
        wabs = abs(w)
        wabs[1] += abs(w @ C)
        angular = max(0.0, slack - accel * a * b / 2.0)
        peak_bounds.append(angular / (sum(wabs) * pix_gain))
        sum_bounds.append(angular / (norm(wabs) * pix_gain))
    best = max(req)
    return dict(
        speed_limit=cap,
        accel_limit=accel,
        necessary_speed=required,
        necessary_accel_at_speed_cap=max(0.0, best[0]),
        ids=list(best[1:4]),
        triplet_slack_before_accel=best[4],
        unit_per_px_upper=pix_gain,
        peak_px_lower=max(peak_bounds),
        l2_px_lower=max(sum_bounds),
    )


def evaluate(s):
    S = reference_cov(s)
    D = [data(s, i) for i in range(1, len(s["cams"]))]
    margins = np.stack([margin(d, S) for d in D])
    ref = s["K"][0] @ S @ tr(s["K"][0]) - s["J"][0] @ SIGMA @ tr(s["J"][0])
    assert min(np.linalg.eigvalsh(S)[:, 0]) > 0 and norm(ref) < 1e-12
    assert margins.min() > 0
    result = dict(
        reference_error_px2=norm(ref),
        max_cov_move_m2=norm(S - SIGMA, axis=(-2, -1)).max(),
        min_eigen_m2=np.linalg.eigvalsh(S).min(),
        per_secondary=[lift(d, S) for d in D],
    )
    _, r, *_ = s["cams"][0].bundle(s["u"][0])

    def conditions(S):
        residual, deriv = [], []
        for d in D:
            E = d["E"]
            G = np.linalg.inv(tr(E) @ S @ E)
            g = at(E, G[:, :, 0])
            residual.append(G[:, 0, 0] - 1 / d["t"])
            deriv.append(-2 * np.sum(g * r, axis=1)[:, None] * g)
        return np.stack(residual, axis=1), np.stack(deriv, axis=1)

    # Keep reference footprint unchanged. S += r z^T + z r^T.
    initial = S.copy()
    for _ in range(15):
        err, A = conditions(S)
        if np.max(abs(err)) < 5e-14:
            break
        dz = -at(np.linalg.pinv(A), err)
        step = r[:, :, None] * dz[:, None, :]
        S = S + step + tr(step)
    err, A = conditions(S)
    result["no_twist"] = dict(
        max_eq_error=np.max(abs(err)),
        max_cond=np.linalg.cond(A).max(),
        min_eig=np.linalg.eigvalsh(S).min(),
        max_change=norm(S - SIGMA, axis=(-2, -1)).max(),
        max_reference_error_px2=abs(s["K"][0] @ (S - initial) @ tr(s["K"][0])).max(),
    )
    if np.max(abs(err)) < 1e-10 and np.linalg.eigvalsh(S).min() > 0:
        result["no_twist"]["per_secondary"] = [lift(d, S, True) for d in D]
    result["centres_only"] = [obstruction(d) for d in D]
    # At zero perturbation: hypotheses for the local existence theorem.
    nominal = dict(s, Y=s["X"], K=s["J"])
    D = [data(nominal, i) for i in range(1, len(s["cams"]))]
    _, A0 = conditions(np.broadcast_to(SIGMA, initial.shape))
    mins = np.linalg.svd(A0, compute_uv=False)[:, -1]
    result["nominal"] = dict(
        min_margin_m2=min(margin(d, SIGMA).min() for d in D),
        min_singular_per_m4=min(mins),
        min_range_gap_m=min(
            np.diff(np.sort(norm(c.pos(u[:, 1]) - s["X"], axis=1))).min()
            for c, u in zip(s["cams"], s["u"])
        ),
    )
    assert all(x > 0 for x in result["nominal"].values())
    return result
