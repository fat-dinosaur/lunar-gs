"""R325 两个阶数共用的稀疏面片优化器。所有内部位移单位 px。"""
import numpy as np

R = 5
DY, DX = (a.ravel() for a in np.mgrid[-R:R+1, -R:R+1])
U, V = DX / R, DY / R
B = np.stack([np.ones_like(U), U, V, U*U, U*V, V*V], axis=1)
W = np.exp(-.5 * (DX**2 + DY**2) / 9.)
AT4 = (DX == 4) & (DY == 0)
BOUND = .8


def prepare(images, valid, y, x, d):
    """以中心视差固定全程共同支撑，四点卷积核须完整有效。"""
    row, col = y[:, None] + DY, x[:, None] + DX
    base = col - d[:, None]
    h, w = images.shape[1:]
    assert ((row >= 0) & (row < h) & (col >= 0) & (col < w)).all()
    lo = np.floor(base - BOUND).astype(int) - 1
    hi = np.floor(base + BOUND).astype(int) + 2
    use = valid[0, row, col] & (lo >= 0) & (hi < w)
    for k in range(6):
        use &= valid[1, row, np.minimum(lo+k, hi).clip(0, w-1)]
    weights = W * use
    weights /= np.where(use.any(1), weights.sum(1), 1.)[:, None]
    left = images[0, row, col].astype(float)
    left -= (weights * left).sum(1, keepdims=True)
    vl = (weights * left**2).sum(1)
    left /= np.sqrt(np.maximum(vl, 1.e-8))[:, None]
    ok = (use.sum(1) >= 6) & (vl >= 1.e-8)
    return (images[1].astype(float, copy=False), row, np.where(use, base, 3.),
            weights, left, ok)


def cubic(image, row, xx):
    i = np.floor(xx).astype(int)
    t = xx-i
    a, b, c, d = (image[row, i+k] for k in (-1, 0, 1, 2))
    q1, q2, q3 = .5*(c-a), a-2.5*b+2*c-.5*d, .5*(d-a)+1.5*(b-c)
    return b+t*(q1+t*(q2+t*q3)), q1+t*(2*q2+3*t*q3)


def evaluate(p, data):
    right, row, base, wt, left, ok = data
    design = B[:, :p.shape[1]]
    val, gx = cubic(right, row, base - p @ design.T)
    val -= (wt * val).sum(1, keepdims=True)
    variance = (wt * val**2).sum(1)
    sd = np.sqrt(np.maximum(1.e-8, variance))[:, None]
    val /= sd
    j = -gx[..., None] * design
    j -= (wt[..., None] * j).sum(1, keepdims=True)
    j -= val[..., None] * ((wt*val)[..., None] * j).sum(1, keepdims=True)
    j /= sd[..., None]
    res = val-left
    jw = (j * wt[..., None]).transpose(0, 2, 1)
    return (ok & (variance >= 1.e-8), (wt * res**2).sum(1),
            (jw @ res[..., None])[..., 0], jw @ j)


def information(h):
    """最终加权雅可比中横二次列对其他五列的条件能量。"""
    other = [0, 1, 2, 4, 5]
    a = h[:, other][:, :, other]
    b = h[:, other, 3, None]
    rest = (b.transpose(0, 2, 1) @ np.linalg.pinv(a, rcond=1.e-12, hermitian=True) @ b)
    return np.maximum(0., h[:, 3, 3]-rest[:, 0, 0]) / np.maximum(1.e-12, scale(h))


def scale(h):
    return h[:, :3, :3].trace(axis1=1, axis2=2)/3


def fit(data, dim):
    """保留旧平面 LM 尝试数与接受规则，采用全窗的位移上界。"""
    assert dim in (3, 6)
    p = np.zeros((len(data[1]), dim))
    valid, loss, grad, h = evaluate(p, data)
    start, active = loss.copy(), valid.copy()
    damp = np.full(len(p), .02)
    tries = np.zeros(len(p), dtype=int)
    for _ in range(10):
        mu = 1.e-12 + damp * scale(h)
        delta = np.linalg.solve(h + mu[:, None, None]*np.eye(dim), -grad[..., None])[..., 0]
        norm = lambda a: np.abs(a @ B[:, :dim].T).max(1)
        size = norm(delta)
        active &= size >= 1.e-8
        if not active.any():
            break
        proposal = p + delta / np.maximum(1., size/.6)[:, None]
        proposal /= np.maximum(1., norm(proposal)/BOUND)[:, None]
        ok, err, g, gram = evaluate(proposal, data)
        tries += active
        take = ok & active & (err < loss)
        damp = np.clip(damp * np.where(take, .4, 10.), 1.e-6, 1.e8)
        for target, update in ((p, proposal), (loss, err), (grad, g), (h, gram)):
            target[take] = update[take]
    travel = np.abs(p @ B[:, :dim].T).max(1)
    assert np.all(travel <= BOUND + 1.e-10) and np.all(loss <= start)
    assert np.all(p[~valid] == 0)
    coeff = np.zeros((len(p), 6))
    coeff[:, :dim] = p
    return dict(coef=coeff, loss=np.where(valid, loss, np.nan),
                start=np.where(valid, start, np.nan), skip=~valid, steps=tries,
                bound=travel >= BOUND-1.e-6, full=(data[3] > 0).all(1),
                use4=data[3][:, AT4].ravel() > 0,
                info=information(h)*valid if dim == 6 else np.zeros(len(p)))
