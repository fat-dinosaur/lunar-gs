"""仅人工数组，测试坐标、归一导数、病态例与原 P-C 的数值一致性。"""
from pathlib import Path
import sys
import numpy as np
from surface import B, prepare, fit, evaluate, information, cubic

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'05_算法代码/local_plane'))
from plane import Matcher


def degeneracy():
    j, i = np.mgrid[-10:11, -30:31]
    value = lambda t: .5+.001*j**3+.002*j*t
    img = np.stack([value(i), value(i+10)])
    valid = np.stack([(j == 0) | (abs(i) == 1), np.ones_like(i, bool)])
    data = prepare(img, valid, np.array([10, 10]), np.array([30, 34]), np.array([10., 10.]))
    p = np.array([[-.008, 0, 0, .2, 0, 0], [.12, .32, 0, .2, 0, 0]])
    assert np.max(np.abs(p @ B.T)) <= .8
    assert ((data[3] > 0).sum(1) == 31).all()
    for a in [p, p*0]:
        ok, loss, _, h = evaluate(a, data)
        assert ok.all() and loss.max() < 1.e-24
        assert np.all(np.linalg.matrix_rank(h[:, :3, :3]) == 3)
        assert np.all(np.linalg.matrix_rank(h) < 6)
        assert information(h).max() < 1.e-11
    print('exact ambiguity 0 vs', round(p[1, 0]-p[0, 0], 5), 'px')


def ideal():
    """独立同方差视差观测，重叠列共享噪声，单位为单点方差/121。"""
    var = []
    for m in [3, 6]:
        w = np.linalg.pinv(B[:, :m])
        same = (np.array([0, .8, 0, .64, 0, 0])[:m] @ w)
        a = w[0].reshape(11, 11)
        diff = np.pad(a, ((0, 0), (4, 0))) - np.pad(a, ((0, 0), (0, 4)))
        var.append(np.array([np.sum(a*a), np.sum(same*same), np.sum(diff*diff)])*121)
    print('center/same/two', var)
    np.testing.assert_allclose(var, [[1, 1.6, 8/11], [139/39, 952/195, 25516/5577]])


def check(lib):
    rng = np.random.default_rng(325)
    right = rng.random((24, 72))
    y, x = np.indices(right.shape)
    true = 12.24 + .015*(x-42) + .01*(y-12)
    left = cubic(right, y, np.maximum(2., x-true))[0]
    img = np.array([left, right])
    valid = np.ones_like(img, bool)
    valid[1, 10, 15] = False
    roi = (x >= 30) & (x < 54) & (y >= 7) & (y < 17)
    d = np.full(right.shape, 12.)
    data = prepare(img, valid, *np.nonzero(roi), d[roi])
    p = np.full((len(d[roi]), 6), .02)
    ok, loss, grad, _ = evaluate(p, data)
    assert ok.all()
    for k, v in enumerate(np.eye(6)*1.e-5):
        num = (evaluate(p+v, data)[1]-evaluate(p-v, data)[1])/2.e-5
        np.testing.assert_allclose(num, 2*grad[:, k], atol=2.e-8)
    old = Matcher(lib).fit(img, d, valid, roi, radius=5, budget=.8)
    r = fit(data, 3)
    ref = np.column_stack([old['d']-12., 5*old['sx'], 5*old['sy']])
    print('max coefficient gap vs legacy', abs(r['coef'][:, :3]-ref).max())
    np.testing.assert_allclose(r['coef'][:, :3], ref, atol=2.e-7, rtol=0.)
    c = np.array([.1, .05, -.1, .23, .1, -.08])
    dx, dy = (x-42)/5, (y-12)/5
    shift = np.stack([dx*0+1, dx, dy, dx**2, dx*dy, dy**2], axis=-1) @ c
    img[0] = cubic(right, y, np.clip(x-12-shift, 2, 69))[0]
    data = prepare(img, valid, np.array([12]), np.array([42]), np.array([12.]))
    recovered = fit(data, 6)['coef'][0]
    np.testing.assert_allclose(recovered, c, atol=1.e-7, rtol=0.)
    img[:] = .5
    data = prepare(img, valid, *np.nonzero(roi), d[roi])
    for m in (3, 6):
        r = fit(data, m)
        assert r['skip'].all() and (r['coef'] == 0).all()
    print('derivatives, P11, Q11 and fallback OK')


if __name__ == '__main__':
    ideal()
    degeneracy()
    check(ROOT/'local/R325/legacy/plane.dll')
