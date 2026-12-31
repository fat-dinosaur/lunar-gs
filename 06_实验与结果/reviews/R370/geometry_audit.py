"""R370 人工几何验收。仅调用待验入口，不读场、观测或参考数据。"""
import json
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "05_算法代码" / "ellipsoid_gs")]
from field import KEYS, Rig, validate
from recenter76 import transport


def cov(state, i):
    """主动 wxyz，直接用叉乘矩阵复原三根轴，不调用被验转换。"""
    w, x, y, z = state["quat"][i]
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    rot = np.eye(3) + 2 * (w * k + k @ k)
    assert_allclose(rot.T @ rot, np.eye(3), atol=2e-12, rtol=0.)
    assert_allclose(np.linalg.det(rot), 1., atol=2e-12, rtol=0.)
    axes = rot * state["scale"][i]
    s = axes @ axes.T
    np.linalg.cholesky(s)
    return s


def stereo(cam, point):
    x, y, z = point
    v = cam.cy + cam.fy * y / z
    return np.array([cam.cx + cam.fx * x / z, v, cam.cx + cam.fx * (x - cam.base) / z, v])


def shift(cam, point, delta):
    u, v, right, _ = stereo(cam, point)
    z = cam.fx * cam.base / (u - right + delta)
    return z * np.array([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, 1.])


def diff(fn, point):
    """两个步长外推的中心差分。步长与轴深同单位。"""
    def jac(h):
        return np.column_stack([(fn(point + v) - fn(point - v)) / (2 * h)
                                for v in np.eye(3) * h])
    h = point[2] / 1024
    return (4 * jac(h / 2) - jac(h)) / 3


def screen(cam, p, s):
    j = diff(lambda a: stereo(cam, a), p)
    q = np.vstack((j[:2], j[0] - j[2]))
    return q @ s @ q.T, j[2:] @ s @ j[2:].T


def conditional(g, blur=0.):
    slope = np.linalg.solve(g[:2, :2] + blur * np.eye(2), g[:2, 2])
    return slope, g[2, 2] - slope @ g[:2, 2]


def scene(unit):
    cam = Rig(641, 481, 273.5, 351.25, 320.25, 238.125, .375 * unit)
    quat = np.array([[-4., 1, 3, 2], [1, -3, 2, -2], [-1, 0, 0, 0], [1, 1, 1, 1]])
    state = dict(xyz=unit * np.array([[1.2, -.65, 4.5], [-1.8, .75, 6.25],
                                      [0., 0., 5.], [.8, .5, 10.]]),
                 scale=unit * np.array([[.25, .04, .02], [.07, .19, .11],
                                        [.02, .02, .02], [.31, .31, .04]]),
                 quat=quat / np.linalg.norm(quat, axis=1, keepdims=True),
                 alpha=np.array([.4, .8, .2, .5]), gray=np.array([.7, .1, .9, .2]),
                 id=np.array([1, 3, 7, 9]), parent=np.array([-1, -1, 1, 3]),
                 born=np.array([0, 0, 4, 9]))
    return cam, state


def audit(unit, errors):
    cam, src = scene(unit)
    frozen = {k: v.copy() for k, v in src.items()}
    delta = np.array([-6.5, 4.25, 0., .75])
    same = transport(cam, src, np.zeros_like(delta))
    dest = transport(cam, src, delta.copy())
    assert set(dest) == set(KEYS)
    validate(dest)
    validate(same)
    for k in KEYS:
        assert_array_equal(src[k], frozen[k])
        assert_array_equal(same[k], src[k])
        assert_array_equal(dest[k][2], src[k][2])
    for k in KEYS[3:]:
        assert_array_equal(dest[k], src[k])
    back = transport(cam, dest, -delta)
    validate(back)

    def check(key, got, ref, tol=2e-8):
        err = float(np.max(np.abs(got - ref) / (1 + np.abs(ref))))
        errors[key] = max(errors.get(key, 0.), err)
        assert err < tol, (key, err)

    for i, step in enumerate(delta):
        p, v = src["xyz"][i], dest["xyz"][i]
        a, b = cov(src, i), cov(dest, i)
        check("centres_px", stereo(cam, v), stereo(cam, p) - [0., 0., step, 0.], 2e-11)
        check("centres_m", v / unit, shift(cam, p, step) / unit, 2e-11)
        h = diff(lambda x: shift(cam, x, step), p)
        check("world_m2", b / unit**2, (h @ a @ h.T) / unit**2, 2e-10)
        check("det_ratio", np.linalg.det(b) / np.linalg.det(a), (v[2] / p[2])**8)
        check("roundtrip_m", back["xyz"][i] / unit, p / unit, 2e-11)
        check("roundtrip_m2", cov(back, i) / unit**2, a / unit**2, 2e-11)
        g, right = screen(cam, p, a)
        gd, rd = screen(cam, v, b)
        check("q_px2", gd, g)
        check("right_px2", rd, right)
        for eye in (np.eye(3), np.array([[1., 0., -1.], [0., 1., 0.], [0., 0., 1.]])):
            for blur in (0., .3):
                slope, thick = conditional(eye @ g @ eye.T, blur)
                ds, dt = conditional(eye @ gd @ eye.T, blur)
                check("slope_px_per_px", ds, slope)
                check("conditional_px2", dt, thick)
    assert src["xyz"][0, 2] < src["xyz"][1, 2] and dest["xyz"][0, 2] > dest["xyz"][1, 2]
    return dest


def counterexamples():
    cam = Rig(401, 301, 100., 100., 200., 150., 1.)
    x = np.array([0., 0., 10.])
    s = np.eye(3)
    s[0, 2] = s[2, 0] = .5
    g, right = screen(cam, x, s)
    naive, wrong = screen(cam, x / 2, s / 4)
    a, t = conditional(g)
    b, nt = conditional(naive)
    assert_allclose([right[0, 0], wrong[0, 0], a[0], b[0], t, nt],
                    [111., 124., -.05, -.10, .75, 3.], rtol=1e-8)
    one = {k: v[:1].copy() for k, v in scene(1.)[1].items()}
    one["xyz"][0] = x
    one["scale"][0] = np.sqrt([1.5, 1., .5])
    one["quat"][0] = [np.cos(np.pi / 8), 0., -np.sin(np.pi / 8), 0.]
    assert_allclose(cov(one, 0), s, atol=1e-14)
    moved = transport(cam, one, np.array([10.]))
    h = np.diag([.5, .5, .25])
    assert_allclose(cov(moved, 0), h @ s @ h.T, rtol=1e-11, atol=1e-13)
    # 精确变换有限偏移点与局部导数传递存在二阶偏差。
    exact_z = shift(cam, x + [0., 0., 1.], 10.)[2]
    assert_allclose(exact_z - 5.25, -1 / 84, atol=2e-12)
    # 不改变左屏幕分布和斜率的薄面，右方差损失 t。改变斜率后两种薄面均可补齐。
    left = np.array([[4., 1.], [1., 2.]])
    slope, t = np.array([.3, -.2]), .63
    eye = np.array([[1., 0., -1.], [0., 1., 0.]])

    def thin(g):
        basis = np.vstack([np.eye(2), g])
        return basis @ left @ basis.T

    full = thin(slope) + np.diag([0., 0., t])
    assert_allclose(eye @ (full - thin(slope)) @ eye.T, np.diag([t, 0.]), atol=1e-14)
    residual = left[0, 0] - left[0, 1]**2 / left[1, 1]
    for sign in (-1, 1):
        u = 1 + sign * np.sqrt((1 - slope[0])**2 + t / residual)
        v = slope[1] + left[0, 1] * (slope[0] - u) / left[1, 1]
        other = thin([u, v])
        assert np.linalg.matrix_rank(other) == 2 and not np.allclose(other, full)
        assert_allclose(other[:2, :2], full[:2, :2], atol=1e-14)
        assert_allclose(eye @ other @ eye.T, eye @ full @ eye.T, atol=1e-14)
    return dict(right_var_original_px2=float(right[0, 0]), right_var_naive_px2=float(wrong[0, 0]),
                finite_point_gap_m=float(exact_z - 5.25), thin_matches=2, order_reversed=True)


def main():
    errors = {}
    m = audit(1., errors)
    mm = audit(1000., errors)
    assert_allclose(mm["xyz"] / 1000, m["xyz"], rtol=1e-11, atol=1e-12)
    for i in range(4):
        assert_allclose(cov(mm, i) / 1e6, cov(m, i), rtol=1e-10, atol=1e-12)
    cam, src = scene(1.)
    bad = [np.array([0., 0., v, 0.]) for v in
           (np.nan, np.inf, -cam.fx * cam.base / src["xyz"][2, 2], -100.)]
    for delta in bad + [np.zeros((4, 1)), np.zeros(3)]:
        try:
            transport(cam, src, delta)
        except ValueError:
            continue
        raise AssertionError("非法视差未拒绝")
    print(json.dumps(dict(max_mixed_errors=errors, witnesses=counterexamples()),
                     allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
