"""仅用解析剖面与固定随机地形检验可见性。无需相机缓存、影像或 GPU。"""
import numpy as np
import pytest

from lunargs.visibility import common_support, stereo_visibility


def test_flat_and_signed_orthographic_projection():
    z = np.zeros((5, 9))
    r = stereo_visibility(z, [0, -60], .5, z_max_m=0)
    assert r.counts() == dict(target=45, sampleable=45, visible=45, supported=45)
    np.testing.assert_array_equal(r.u_px[0, 0], np.arange(9))
    np.testing.assert_allclose(r.du_px[1], .5)
    assert not r.folded_edges.any() and not np.isfinite(r.blocker_col).any()
    # 斜视在没有场外高度上界时只能肯定当前曲面上没有阻挡。
    t = stereo_visibility(z, [0, 60], .5)
    assert t.visible.all() and not t.supported.any()
    assert not t.unknown_edge[0].any() and t.unknown_edge[1].all()
    high = stereo_visibility(z + 5, [30, 0], .5, z_max_m=5)
    np.testing.assert_allclose(high.u_px[0, :, 4], -1, atol=1e-14)
    assert high.out_of_frame[0, :, 4].all()
    assert not high.sampleable[:, 4].any() and not high.invalid.any()


def test_exact_peak_crossing_and_tangent():
    r = stereo_visibility([[0, 0, 2, 0, 0]], [45, -45], 1, z_max_m=2)
    np.testing.assert_array_equal(r.occluded[:, 0], [[1, 1, 0, 0, 0], [0, 0, 0, 1, 1]])
    np.testing.assert_array_equal(r.reversed_edges[:, 0], [[0, 1, 0, 0], [0, 0, 1, 0]])
    np.testing.assert_allclose(r.blocker_col[0, 0, :2], [2, 7/3])
    np.testing.assert_allclose(r.blocker_col[1, 0, 3:], [5/3, 2])
    np.testing.assert_allclose(r.blocker_z_m[0, 0, :2], [2, 4/3])
    assert r.visible.sum() == r.supported.sum() == 1


def test_multiple_intersections_nearest_to_camera_wins():
    # j=1 的射线 z=x−1 先后穿过两条脊，第 5 到 6 列间的交点最靠近相机。
    r = stereo_visibility([[0, 0, 2, 0, 0, 5, 0, 0, 0]], [45, 0], 1)
    assert r.blocker_col[0, 0, 1] == pytest.approx(31/6)
    assert r.blocker_z_m[0, 0, 1] == pytest.approx(25/6)
    assert r.occluded[0, 0, 1] and not r.occluded[1].any()
    assert r.reversed_edges[0].sum() == 2


def test_collapsed_edges_and_small_slope_changes():
    r = stereo_visibility([[0, 1, 2, 3]], [45, 0], 1, z_max_m=3)
    assert r.collapsed_edges[0].all() and not r.reversed_edges.any()
    np.testing.assert_array_equal(r.blocker_col[0, 0, :3], [3, 3, 3])
    assert not r.occluded[0, 0, -1]
    for dh in (-1e-5, 1e-5):
        s = stereo_visibility([[0, 0, 1+dh, 0, 0]], [45, 0], 1)
        assert not s.collapsed_edges.any()
        assert bool(s.reversed_edges[0, 0, 1]) == (dh > 0)
        assert bool(s.occluded[0, 0, 1]) == (dh > 0)
    # 开放折线末端可反转而没有第二交点，不能把反转边数当遮挡点数。
    end = stereo_visibility([[0, 0, 0, 2]], [45, 0], 1, z_max_m=2)
    assert end.reversed_edges[0, 0, -1] and not end.occluded[0, 0, 2]
    assert end.unknown_edge[0, 0, 2]


def test_no_gap_bridging_and_conservative_unknown():
    z = np.zeros((1, 9))
    z[0, 4] = np.nan
    r = stereo_visibility(z, [45, 0], 1, z_max_m=2)
    assert r.invalid[0, 4] and not r.sampleable[0, 4]
    assert np.isnan(r.du_px[:, :, 3:5]).all()
    assert not r.occluded.any()
    # j=1 的射线到达最远可能遮挡位置时仍在第 3 列的已知端点。
    np.testing.assert_array_equal(np.flatnonzero(r.unknown_gap[0]), [2, 3])
    np.testing.assert_array_equal(np.flatnonzero(r.unknown_edge[0]), [7, 8])
    assert not r.unknown_gap[1].any()
    isolated = stereo_visibility([[0, 0, np.nan, 3, np.nan, 0]], [45, 0], 1, z_max_m=3)
    assert not isolated.occluded.any() and isolated.unknown_gap[0, 0, 0]
    # 缺口之后仍有已知阻挡线段时，遮挡证据优先。
    past_gap = stereo_visibility([[0, 0, np.nan, 3, 0, 0]], [45, 0], 1, z_max_m=3)
    assert past_gap.occluded[0, 0, 1] and not past_gap.unknown_gap[0, 0, 1]


def test_context_changes_blocker_not_target_or_camera():
    z = np.zeros((9, 9))
    z[4, 7] = 2
    full = stereo_visibility(z, [45, -45], 1, margin_px=2, z_max_m=2)
    core = stereo_visibility(z, [45, -45], 1, margin_px=2, z_max_m=2, context_margin_px=2)
    np.testing.assert_array_equal(full.target, core.target)
    np.testing.assert_array_equal(full.u_px, core.u_px)
    assert full.target.sum() == 25 and np.isfinite(core.du_px[0]).sum() == 20
    assert full.occluded[0, 4, 5] and full.blocker_col[0, 4, 5] == 7
    assert not core.occluded[0, 4, 5] and core.unknown_edge[0, 4, 5]
    assert not full.occluded[:, [3, 5]].any()
    with pytest.raises(ValueError):
        common_support([full, core])


def test_empty_and_common_support_are_on_a_fixed_grid():
    z = np.zeros((4, 7))
    v = stereo_visibility(z, [-35, 15], 1, z_max_m=2)
    z[:, 3] = np.inf
    hole = stereo_visibility(z, [-35, 15], 1, z_max_m=2)
    c = common_support({"one": v, "two": hole})
    assert c.target.sum() == 28 and c.sampleable.sum() == 24
    np.testing.assert_array_equal(c.supported, v.supported & hole.supported)
    empty = stereo_visibility(np.full_like(z, np.nan), [-35, 15], 1, z_max_m=2)
    assert common_support([v, empty]).counts() == dict(target=28, sampleable=0, visible=0, supported=0)
    assert empty.invalid.all() and not empty.occluded.any()
    assert np.isnan(empty.du_px).all() and np.isnan(empty.blocker_col).all()
    with pytest.raises(ValueError):
        common_support([])
    with pytest.raises(ValueError):
        common_support([v, stereo_visibility(z, [15, -35], 1, z_max_m=2)])


def test_reflection_scaling_view_order_and_continuity():
    z = np.random.default_rng(309).normal(size=(9, 13))
    z[5, 4] = np.nan
    before = z.copy()
    kw = dict(margin_px=1, context_margin_px=1, z_max_m=4)
    a = stereo_visibility(z, [27, -42], .6, **kw)
    b = stereo_visibility(2*z[:, ::-1], [42, -27], 1.2, **(kw | dict(z_max_m=8)))
    np.testing.assert_array_equal(z, before)
    for key in ("visible", "supported", "sampleable"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key)[:, ::-1])
    for key in ("occluded", "unknown_gap", "unknown_edge", "folded_edges", "out_of_frame"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key)[::-1, :, ::-1])
    np.testing.assert_allclose(a.blocker_col, 12-b.blocker_col[::-1, :, ::-1], atol=1e-12)
    # 远离临界投影时，连续微扰不得造成离散跳变。
    perturbed = stereo_visibility(z + 1e-10, [27, -42], .6, **kw)
    np.testing.assert_array_equal(a.occluded, perturbed.occluded)
    np.testing.assert_allclose(a.blocker_col, perturbed.blocker_col, atol=1e-12)


def test_ground_ray_oracle():
    # 在地面 x-z 平面解射线与折线的交点，用有向水平距离选最前交点。
    rng = np.random.default_rng(89)
    z = rng.uniform(-4, 4, (7, 17))
    z[rng.random(z.shape) < .18] = np.nan
    step = .7
    for angles in ((12, -47), (-22, -61), (25, 39)):
        r = stereo_visibility(z, angles, step, z_max_m=4)
        for v, angle in enumerate(angles):
            slope = step/np.tan(np.deg2rad(angle))
            expected = np.full_like(z, np.nan)
            for h, i in np.argwhere(~(r.invalid | r.out_of_frame[v])):
                dy = z[h] - (z[h, i] + (np.arange(z.shape[1])-i)*slope)
                hits = []
                for j in range(len(dy)-1):
                    if dy[j] * dy[j+1] <= 0:
                        x = j + dy[j]/(dy[j] - dy[j+1])
                        if (x-i)*slope > 1e-10:
                            hits.append(x)
                if hits:
                    expected[h, i] = max(hits) if angle > 0 else min(hits)
            np.testing.assert_allclose(r.blocker_col[v], expected, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(r.occluded[v], np.isfinite(expected))


@pytest.mark.parametrize("z,angles,step,kw", [
    (np.zeros((3, 4, 3)), [1, -2], 1, {}),
    (np.zeros((3, 4), bool), [1, -2], 1, {}),
    (np.ma.array([[0., 0.]]), [1, -2], 1, {}),
    ([[0, 1]], [1, 1], 1, {}), ([[0, 1]], [1, 90], 1, {}),
    ([[0, 1]], [1, np.nan], 1, {}), ([[0, 1]], [0], 1, {}),
    ([[0, 1]], [-1, 1], 0, {}), ([[0, 1]], [-1, 1], np.nan, {}),
    ([[0, 1]], [-1, 1], 1, dict(margin_px=True)),
    ([[0, 1]], [-1, 1], 1, dict(margin_px=1)),
    ([[0, 1]], [-1, 1], 1, dict(context_margin_px=1)),
    ([[0, 1]], [-1, 1], 1, dict(z_max_m=.1)),
])
def test_reject_bad_inputs(z, angles, step, kw):
    with pytest.raises(ValueError):
        stereo_visibility(z, angles, step, **kw)
