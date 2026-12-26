"""Necessary inequalities for any admissible height pattern and rotation; LP dual audit."""

from g13 import np, norm, unit, at, tr
from scipy.optimize import linprog, OptimizeWarning
import warnings


def rows(s, i, H, record, orbit=0.0):
    c = s["cams"][i]
    uv = s["u"][i]
    C, N, Ns, _, _, A = c.bundle(uv)
    u = at(tr(A), N)
    es = unit(at(tr(A), Ns))
    times = (uv[:, 1] - uv[0, 1]) * c.T
    idx = np.argsort(times)
    ref = s["cams"][0].bundle(s["u"][0])[1]
    q = ref / ref[:, 2:3]
    x = at(tr(A), s["X"] - C)
    rho = norm(x, axis=1)
    y = unit(x)
    v = at(tr(A), q)
    v = (v - y * np.sum(v * y, axis=1)[:, None]) / rho[:, None]
    motion = H * norm(q, axis=1) + orbit
    # Uniform first/second order expansions. Include the range change due to the orbit.
    rem = (motion / (rho - motion)) ** 2 / np.sqrt(3)
    cubic = (motion / (rho - motion)) ** 3
    S = record["speed_limit"]
    K = record["accel_limit"]
    # Recompute range floor over the entire box; bound cam speed on every spline interval.
    from jets import gain

    L = gain(c, uv, rho - motion, S)
    stencils = []
    for j in range(1, len(idx) - 1):
        # Adjacent and a few longer spans. We never assume these tests are sufficient.
        for left in (1, 2, 4, 8, 16):
            for right in (1, 2, 4, 8, 16):
                if j >= left and j + right < len(idx):
                    stencils.append((idx[j - left], idx[j], idx[j + right]))
    p = np.array(stencils)
    j = p[:, 1]
    dt = times[p] - times[j, None]
    a = -dt[:, 0]
    b = dt[:, 2]
    C0 = np.einsum("ijk,ik->ij", u[p], u[j])
    D0 = np.einsum("ijk,ik->ij", u[p] - u[j, None], es[j])
    weight = np.column_stack([b / (a + b), np.zeros_like(a), a / (a + b)])

    def scalar(M):
        return np.sum(weight * M, axis=1)

    weight[:, 1] = -scalar(C0)
    assert max(abs(scalar(C0))) < 1e-14
    limit = 0.00021 + S * abs(times[j])
    cost = 2 * np.sin(limit / 2) ** 2 * abs(scalar(D0))
    cost += S * (abs(scalar(dt * C0)) + np.sin(limit) * abs(scalar(dt * D0)))
    cost += K / 2 * a * b + np.sum(abs(weight), axis=1) * 2e-14
    first = np.sum(abs(weight) * rem[p], axis=1)
    pix_boost = np.ones(len(p))
    correction = scalar(np.einsum("ijk,ik->ij", (y - u)[p], es[j]))
    slope = np.einsum("ijk,ik->ij", v[p], es[j])
    block = np.zeros((len(p), 3 * (len(s["cams"]) - 1)))
    if orbit > 0:
        # Direction e enforced at the middle time. Use world/local ESU for a common shift.
        normal = at(A, y)
        e = at(A[p], es[j, None, :])
        n = normal[p]
        proj = np.sum(e * n, axis=-1)
        en = e - proj[:, :, None] * n
        lin = np.sum(weight[:, :, None] * en / rho[p][:, :, None], axis=1)
        block[:, 3 * (i - 1) : 3 * i] = -lin
        P = np.eye(3) - n[..., None] * n[..., None, :]
        raw = n[..., None] * en[..., None, :]
        Q = -0.5 * (raw + tr(raw) + proj[..., None, None] * P) / rho[p][..., None, None] ** 2
        Qorbit = np.sum(weight[..., None, None] * Q, axis=1)
        Qq = at(Q, q[p])
        # The mixed quadratic h*b nearly rescales the entire height row.
        # Keep this common factor, bound only deviations, then divide it out.
        second = orbit**2 * np.max(abs(np.linalg.eigvalsh(Qorbit)), axis=1)
        second += np.sum(abs(weight) * (cubic[p] + H**2 * abs(np.sum(Qq * q[p], axis=2))), axis=1)
        assert min(abs(slope[:, 1])) > 1e-7
        t = -2 * Qq[:, 1] / slope[:, 1, None]
        gamma = orbit * norm(t, axis=1)
        assert max(gamma) < 0.05
        residue = -2 * Qq - slope[:, :, None] * t[:, None, :]
        second += H * orbit * np.sum(abs(weight) * norm(residue, axis=2), axis=1)
        adjusted = (cost + second + gamma * (abs(correction) + orbit * norm(lin, axis=1))) / (
            1 - gamma
        )
        pix_boost = np.where(adjusted < cost + first, 1 / (1 - gamma), 1.0)
        cost = np.minimum(cost + first, adjusted)
    else:
        cost += first
    factor = weight * slope
    M = np.zeros((len(p), len(uv)))
    M[np.arange(len(p))[:, None], p] = factor
    scale = L * pix_boost * np.sum(abs(weight), axis=1)
    B = np.zeros_like(M)
    B[np.arange(len(p))[:, None], p] = abs(weight) * (L * pix_boost / scale)[:, None]
    M = np.column_stack((M, block))
    return (
        np.vstack([M, -M]) / np.tile(scale, 2)[:, None],
        np.r_[cost - correction, cost + correction] / np.tile(scale, 2),
        np.vstack([B, B]),
        (p, scale),
    )


def dual(s, H, records, orbit=0.0, save=False):
    pieces = [rows(s, i, H, r, orbit) for i, r in enumerate(records, 1)]
    A, b = map(np.concatenate, zip(*[(x, y) for x, y, _, _ in pieces]))
    n = A.shape[1]
    count = len(s["X"])
    ell = np.zeros(n)
    ell[0] = -1.0
    ell[count - 16 : count] = 1 / 16
    # Only the nonnegative multipliers and a scalar are needed after the solve.
    options = dict(
        primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9, threads=1, parallel=False
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected: .*threads.*", category=OptimizeWarning
        )
        opt = linprog(
            np.r_[np.zeros(n), 1.0],
            np.c_[A, -np.ones(len(b))],
            b,
            np.r_[ell, 0.0][None, :],
            [0.02],
            [(-H, H)] * count + [(-orbit, orbit)] * (n - count) + [(0, None)],
            method="highs-ds",
            options=options,
        )
    assert opt.success
    w = np.maximum(-opt.ineqlin.marginals, 0.0)
    mu = opt.eqlin.marginals[0]
    if sum(w) == 0:
        return dict(height_cap=H, orbit=orbit, lower_px=0.0, rms_lower_px=0.0, active=0)
    g = w @ A - mu * ell
    support = H * norm(g[:count], ord=1) + orbit * sum(norm(g[count:].reshape(-1, 3), axis=1))
    margin = mu * 0.02 - b @ w - support
    lower = max(0.0, margin / sum(w))
    assert lower < 1.0 and lower <= s["rec"]["max_px"] + 1.0e-10
    ids = np.flatnonzero(w)
    ws = np.split(w, np.cumsum([len(x) for x, y, z, _ in pieces])[:-1])
    per = np.concatenate([row @ B for row, (_, _, B, _) in zip(ws, pieces)])
    packet = []
    if save and lower > 0.0:
        for j, (weight, (_, _, _, (p, scale))) in enumerate(zip(ws, pieces), 1):
            for k in np.flatnonzero(weight):
                idx = k % len(p)
                packet.append([j, *p[idx], 1 if k < len(p) else -1, float(weight[k] / scale[idx])])
    assert abs(sum(per) - sum(w)) < 1.0e-12
    rms = max(0.0, margin) / (norm(per) * np.sqrt(len(per)))
    assert rms <= s["rec"]["secondary_rms_px"] + 1e-10
    return dict(
        height_cap=H,
        orbit=orbit,
        lower_px=lower,
        rms_lower_px=rms,
        lp_value=opt.fun,
        active=len(ids),
        mu=mu,
        lower_pre_box=mu * 0.02 - b @ w,
        box_cost=support,
        mass=sum(w),
        multipliers=packet,
    )
