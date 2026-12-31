"""R377 人工双目。逐核重画全图，不用候选的前缀、后缀或颜色拟合结果。"""

import numpy as np


def _axes(quat, scale):
    """wxyz 四元数将局部轴主动旋至左眼坐标系，列长为三轴标准差。"""
    w, x, y, z = (quat / np.linalg.norm(quat, axis=1, keepdims=True)).T
    rows = np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])
    return rows.transpose(2, 0, 1) * scale[:, None, :]


def render(camera, state, background, *, threshold=0., stop=0.):
    """在整数像素中心采样。输入为合法的 field 场或空场，返回 [左/右, 行, 列]。"""
    shape = (2, camera.height, camera.width)
    bg = np.broadcast_to(np.asarray(background, dtype=np.float64), shape)
    p = np.asarray(state["xyz"], dtype=np.float64)
    if not len(p):
        return bg.copy()
    axes = _axes(np.asarray(state["quat"], dtype=np.float64),
                 np.asarray(state["scale"], dtype=np.float64))
    alpha = np.asarray(state["alpha"], dtype=np.float64)
    gray = np.asarray(state["gray"], dtype=np.float64)
    image = np.zeros(shape)
    trans = np.ones(shape)
    live = np.ones(shape, dtype=bool) if stop else None
    row, col = np.ogrid[:camera.height, :camera.width]

    for i in np.lexsort((state["id"], p[:, 2])):
        x, y, z = p[i]
        # 右相机中心在 (+base, 0, 0)。分别对每眼的三条轴应用针孔微分。
        rx = np.array([x, x-camera.base]) / z
        ry = y / z
        ax, ay, az = axes[i]
        du = (ax - rx[:, None]*az) * (camera.fx/z)
        dv = (ay - ry*az) * (camera.fy/z)
        # 二维协方差的下三角 Cholesky 因子，含 0.30 px² 各向同性低通。
        l00 = np.sqrt(np.sum(du*du, axis=1) + .30)
        l10 = (du @ dv) / l00
        l11 = np.sqrt(dv @ dv + .30 - l10*l10)
        dx = col - (camera.cx + camera.fx*rx)[:, None, None]
        dy = row - (camera.cy + camera.fy*ry)
        a = dx / l00[:, None, None]
        b = (dy - l10[:, None, None]*a) / l11[:, None, None]
        with np.errstate(under="ignore"):
            opacity = alpha[i] * np.exp(-.5*(a*a+b*b))
        if threshold:
            opacity[opacity < threshold] = 0.
        if stop:
            # 会越线的这一层也不画。冻结该像素的透射率供最后合成底图。
            live &= trans*(1-opacity) >= stop
            opacity[~live] = 0.
        image += trans*opacity*gray[i]
        trans *= 1-opacity
    return image + trans*bg


def _self_test():
    from types import SimpleNamespace

    cam = SimpleNamespace(width=7, height=6, cx=3., cy=2., fx=4., fy=4., base=.5)
    state = dict(xyz=np.array([[0., 0., 4.], [0., 0., 2.], [0., 0., 2.]]),
                 scale=np.tile([.8, .4, .25], (3, 1)),
                 quat=np.tile([1., 0., 0., 0.], (3, 1)),
                 alpha=np.array([.25, .75, .5]), gray=np.array([1., .5, .125]),
                 id=np.array([0, 3, 1]), parent=np.full(3, -1), born=np.zeros(3, int))
    empty = {k: v[:0] for k, v in state.items()}
    bg = np.array([0, 1])[:, None, None]
    out = render(cam, empty, bg)
    assert out.dtype == np.float64 and out.shape == (2, 6, 7)
    np.testing.assert_array_equal(out, np.broadcast_to(bg, out.shape))

    # 左眼中心手算，原数组第 2、1、0 号依次绘制。等于截停线仍须绘制。
    def center(**options):
        return render(cam, state, .25, **options)[0, 2, 3]

    first = .5*.125
    through_two = first + .5*.75*.5
    assert center() == through_two + .125*.25 + .125*.75*.25
    assert center(stop=.125) == through_two + .125*.25
    assert center(stop=.375) == first + .5*.25
    assert center(threshold=.5) == through_two + .125*.25
    assert center(threshold=.625, stop=.25) == .75*.5 + .25*.25

    # 长轴绕 z 旋转 45°。沿两条对角线距离均为 sqrt(2) px。
    one = {k: v[2:].copy() for k, v in state.items()}
    one["quat"][0] = [np.cos(np.pi/8), 0., 0., np.sin(np.pi/8)]
    left, right = render(cam, one, 0.)
    peak = .5*.125
    major, minor = 1.6**2+.30, .8**2+.30
    np.testing.assert_allclose(
        [left[2, 3], right[2, 2], left[3, 4], left[1, 4]],
        [peak, peak, peak*np.exp(-1/major), peak*np.exp(-1/minor)],
        atol=1e-15, rtol=0.)
    # 右眼对深度的像素导数为 +0.5，故仅水平方差额外增加 (0.5*0.25)^2。
    m, c = (major+minor)/2, (major-minor)/2
    np.testing.assert_allclose(right[2, 3], peak*np.exp(-.5/(m+.125**2-c*c/m)),
                               atol=1e-15, rtol=0.)
    np.testing.assert_array_equal(render(cam, one, 0., threshold=.5), .0625 *
                                  (np.array([left, right]) == peak))

    # (x,y,z) 轮换为 (z,x,y)，相机系三轴标准差变为 (.25,.8,.4)。
    # 左右投影中心分别为 (4,4)、(3,4)。在各中心偏移 (1,1) 处直接代入逆矩阵。
    cam.fy = 8.
    one["xyz"][0] = [.5, .5, 2.]
    one["quat"][0] = [.5, .5, .5, .5]
    left, right = render(cam, one, 0.)
    np.testing.assert_allclose(
        [left[5, 5], right[5, 4]],
        [peak*np.exp(-.5*(.59+10.70-2*.08)/(.59*10.70-.08**2)),
         peak*np.exp(-.5*(1/.55+1/10.70))], atol=1e-15, rtol=0.)


if __name__ == "__main__":
    _self_test()
    print("R377 全画幅人工自测通过")
