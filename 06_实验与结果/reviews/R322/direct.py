"""R322 小样独立复算。调用方负责窗口支持、有效性及平方根变换。"""
import numpy as np


def _cubic(im, row, col):
    """均匀 Catmull–Rom，返回值和对横坐标的一阶导数。"""
    k = np.floor(col).astype(np.intp)
    t = col - k
    p, q, r, s = (im[row, k+j] for j in (-1, 0, 1, 2))
    v = (r-p)*0.5
    w = (s-q)*0.5
    b = 3*(r-q) - 2*v - w
    a = 2*(q-r) + v + w
    return q + t*(v + t*(b + t*a)), v + t*(2*b + t*3*a)


def _terms(left_unit, right, Y, X, design, theta):
    # J = P_left P_right C (-R' A) / ||C R||，C 去均值。
    val, slope = _cubic(right, Y, X - design @ theta)
    val -= val.mean()
    length = np.linalg.norm(val)
    if length / 9 < 1/255:
        return None
    r = val / length
    rho = left_unit @ r
    if rho < 0.5:
        return None
    residual = r - rho * left_unit
    J = -slope[:, None] * design
    J -= J.mean(axis=0)
    J = (J - np.outer(r, r @ J)) / length
    J -= np.outer(left_unit, left_unit @ J)
    return residual, J, rho, length


def one(L, R, x, y, d):
    """L,R 各为 float64 (2,h,w)，给定完整有效矩形，返回 (E,U,G) 绝对视差 px。"""
    x, y, d = int(x), int(y), float(d)
    v, u = np.mgrid[-4:5, -4:5].reshape(2, -1)
    A = np.column_stack((np.ones(81), u / 4, v / 4))
    idx = x + u
    X = idx - d
    Y = y + v
    active = []
    weights = []
    for l, r in zip(L, R, strict=True):
        left = l[Y, idx]
        left = left - left.mean()
        ell = np.linalg.norm(left)
        if ell / 9 < 1/255:
            continue
        unit = left / ell
        start = _terms(unit, r, Y, X, A, np.zeros(3))
        if start is None:
            continue
        _, _, corr, length = start
        gain = corr * length / ell
        gl = (l[Y, idx+1] - l[Y, idx-1]) * 0.5
        gr = (_cubic(r, Y, X+1)[0] - _cubic(r, Y, X-1)[0]) * 0.5
        weights.append([length**2 / (1 + gain**2), 1., gl @ gl + gr @ gr])
        active.append((unit, r))
    if not active:
        return d, d, d

    def fit(w):
        if w.sum() <= 0:
            w = np.ones_like(w)
        scale = np.sqrt(w / w.sum())

        def stack(theta):
            residuals, jac = [], []
            for a, (unit, r) in zip(scale, active, strict=True):
                t = _terms(unit, r, Y, X, A, theta)
                if t is None:
                    return None
                residuals.append(a*t[0])
                jac.append(a*t[1])
            return np.concatenate(residuals), np.vstack(jac)

        theta = np.zeros(3)
        err, J = stack(theta)
        for _ in range(3):
            H = J.T @ J
            mu = 0.025 * np.trace(H) + 1e-10
            trial = theta - np.linalg.solve(H + mu*np.eye(3), J.T @ err)
            radius = np.sum(np.abs(trial))
            if radius > 0.8:
                trial *= 0.8 / radius
            update = stack(trial)
            if update is None or update[0] @ update[0] >= err @ err:
                break
            theta = trial
            err, J = update
        return float(d + theta[0])

    return tuple(fit(w) for w in np.array(weights).T)