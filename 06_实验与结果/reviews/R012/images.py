"""A deliberately explicit synthetic grey-value model. No sensor image I/O."""

from g13 import np, norm, tr, SIGMA, rms
from scipy.special import ndtr, ndtri


def render(centres, uv, F, order, colour, alpha=0.65):
    # Smooth, untruncated, fixed footprint filter. Composite back-to-front.
    a = np.arange(-64, 65)
    x, y = np.meshgrid(a, a)
    shift = np.rint(centres)
    out = np.full(x.shape, 0.05)
    for j in order[::-1]:
        u, v = uv[j] - shift
        xx = x - u
        yy = y - v
        p = np.linalg.inv(F[j] + 0.30 * np.eye(2))
        q = p[0, 0] * xx * xx + 2 * p[0, 1] * xx * yy + p[1, 1] * yy * yy
        opacity = alpha * np.exp(-0.5 * q)
        out += (colour[j] - out) * opacity
    return out


def measure(s, free):
    J, K = s["J"], s["K"]
    n = len(s["X"])
    colour = 0.475 + 0.175 * np.cos(1.7 * np.arange(n))
    err = {k: [] for k in ("fixed", "free", "centre_only", "footprint_only", "free_old_order")}
    inversions = []
    for i, c in enumerate(s["cams"]):
        u, v = s["u"][i], s["up"][i]
        p = norm(c.pos(u[:, 1]) - s["X"], axis=1)
        q = norm(c.pos(v[:, 1]) - s["Y"], axis=1)
        old = np.argsort(p)
        new = np.argsort(q)
        inversions.append(int(np.count_nonzero((p[:, None] - p) * (q[:, None] - q) < 0) // 2))
        F = J[i] @ SIGMA @ tr(J[i])
        B = K[i] @ SIGMA @ tr(K[i])
        G = K[i] @ free @ tr(K[i])
        base = render(u[0], u, F, old, colour)
        for key, points, cov, order in (
            ("fixed", v, B, new),
            ("free", v, G, new),
            ("centre_only", v, F, old),
            ("footprint_only", u, G, old),
            ("free_old_order", v, G, old),
        ):
            diff = render(u[0], points, cov, order, colour) - base
            err[key].append(diff)
    results = {"order_inversions": inversions}
    for key, arr in err.items():
        arr = np.array(arr)
        # Known simple pair with independent additive noise, no fitting or calibration.
        results[key] = dict(
            max_abs=abs(arr).max(),
            l2=norm(arr),
            rms=rms(arr),
            upper_at_sigma_01=ndtr(norm(arr) / 0.01 - ndtri(0.95)),
            sigma_for_80=norm(arr) / (ndtri(0.95) + ndtri(0.80)),
        )
    return results


def examples():
    # Four generic orthographic directions; toggling bit i only displaces along ray i.
    N = np.array([[1, 0, 1], [0, 2, 2], [3, 3, 3], [10, -10, 5]])
    assert min(abs(np.linalg.det(np.delete(N, i, axis=0))) for i in range(4)) > 0
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    X = bits @ N
    assert len(np.unique(X, axis=0)) == 16
    parity = bits.sum(1) % 2
    ims = []
    for v in N:
        x, y, z = v
        A = np.array([[1.0, 0.0, -x / z], [0.0, 1.0, -y / z]])
        U = X @ A.T
        F = np.broadcast_to(A @ SIGMA @ A.T, (8, 2, 2))
        template = np.full(8, 0.53)
        a, b = [render([0.0, 0.0], U[parity == j], F, np.arange(8), template) for j in (0, 1)]
        ims.append(abs(a - b).max())
    assert max(ims) < 1.0e-14
    # An isolated positive Gaussian is log-quadratic. Six unisolvent point samples suffice.
    x, y = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1)]).T
    V = np.column_stack([np.ones(6), x, y, x * x, x * y, y * y])
    assert np.linalg.matrix_rank(V) == 6
    F = np.array([[0.9, 0.2], [0.2, 1.1]])
    mu = np.array([0.1, -0.2])
    r = np.column_stack([x, y]) - mu
    log_g = np.log(0.6) - 0.5 * np.sum((r @ np.linalg.inv(F)) * r, axis=1)
    a, b, c, d, e, f = np.linalg.solve(V, np.log(np.exp(log_g)))
    restored = np.linalg.inv(-np.array([[2 * d, e], [e, 2 * f]]))
    err = max(norm(restored - F), norm(restored @ [b, c] - mu))
    assert err < 1e-13
    # Order can change a pixel value with identical geometric footprints.
    reverse = 0.7 * 0.6 * abs(0.8 - 0.2)
    return dict(
        parity_max_abs=max(ims),
        min_z_even=X[parity == 0, 2].min(),
        min_z_odd=X[parity == 1, 2].min(),
        single_fit_error=err,
        log_design_min_singular=np.linalg.svd(V, compute_uv=False)[-1],
        order_delta=reverse,
    )
