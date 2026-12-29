"""R311 的几何反证、成像对照与指纹复查。独立运行，不载入任何匹配器。"""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

from challenge import generator as m


_HERE = Path(__file__).resolve().parent
_SIGNS = (0, 1, -1)
_EXTRA = ("xyz", "normal", "slope_deg", "owner", "side_u", "in_frame",
          "side_z", "side_owner", "occluded", "backlit", "terrain_blocked",
          "rock_only_blocked", "cast")


def _bounds(g):
    """整片像幅，含所有亚像素。显式包住射线及地表梯度。"""
    f, baseline = m._RIGS[g]
    z, gx, gy, kx, ky, _, _, a, b, c, r = m._GROUND[g]
    assert min(kx, ky, a, b) > 0
    rho = np.hypot(52., 28.) / f
    radius = baseline + 3*rho
    tilt = np.hypot(gx, gy)
    low = z - gx**2/(4*kx) - gy**2/(4*ky) + min(0., c, r)
    high = z + tilt*radius + max(kx, ky)*radius**2 + max(0., c, r)
    assert 1.4 < low <= high < 3.
    grad = tilt + 2*max(kx, ky)*radius + 2*max(abs(c-r), 1.25*abs(r)/.5625)/min(a, b)
    assert rho*grad < 1.
    for x, y, rx, ry, rz, _, bury in m._ROCKS[g]:
        assert min(rx, ry, rz) > 0. and -1 < bury < 1.
        assert m._height(g, x, y) - (1-bury)*rz > 1.4
    assert 2.5 <= f*baseline/3 < f*baseline/1.4 <= 13.5
    return rho*grad


def _special():
    a, b, c = np.array([(1., -2., 1.), (1., -2., 1.+1e-11), (1., -2., 1.-1e-11),
                        (0., -2., 1.), (1., -1., 1e-14)]).T
    t, w = np.sort(np.stack(m._roots(a, b, c)), axis=0)
    assert t[0] == w[0] == 1. and np.isinf([t[1], w[1], w[3]]).all()
    assert t[2] < 1 < w[2] and t[3] == .5 and abs(t[4]-1e-14) < 1e-26
    assert not m._edge(np.zeros((7, 7))).any()
    d = np.zeros((7, 7))
    d[3, 3] = 1.
    assert m._edge(d).sum() == 21
    for i in (-1, 8, .5):
        try:
            m.render(i)
        except (ValueError, TypeError):
            continue
        raise AssertionError("景号未拒绝")
    # 直接构造 q=1、25/16 以及内外邻点。接缝高度连续，外侧导数由 q 比较约定。
    for g, row in enumerate(m._GROUND):
        z, gx, gy, kx, ky, x, y, a, b, c, r = row
        for q, height in ((0., c), (1., r), (25/16, 0.)):
            X = x + a*np.sqrt(q)
            expected = z + gx*X + gy*y + kx*X**2 + ky*y**2 + height
            np.testing.assert_allclose(m._height(g, X, y), expected, atol=2e-15, rtol=0)
            for offset in (-1e-9, 1e-9):
                assert abs(m._height(g, X+offset, y)-expected) < 2e-9


def _compare(g, s, u, v, z, owner):
    f, b = m._RIGS[g]
    # 用像面米制齐次方向 (u-cx, v-cy, f)，独立检查 t 的参数化及投影。
    ray = np.stack([u-51.5, v-27.5, np.full_like(u, f)], axis=-1)
    origin = np.array([-s*b, 0., 0.])
    t, member = m._trace(g, origin, ray)
    actual, direct_member = m._trace(g, origin, ray/f)
    assert np.array_equal(member, direct_member)
    err = np.maximum(abs(z-t*f), abs(actual-z))
    assert np.isfinite(err).all() and np.max(err) <= 1e-8
    assert np.array_equal(np.maximum(0, member-2), owner)
    xyz = origin + t[..., None]*ray
    assert np.all((f*b/xyz[..., 2] >= 2.5) & (f*b/xyz[..., 2] <= 13.5))
    normal = m._normal(g, xyz, member)
    assert np.all((ray*normal).sum(axis=-1) < 0)
    np.testing.assert_allclose(m._reference_normal(g, xyz, owner), normal, atol=1e-9, rtol=0)
    direct_xyz = origin + actual[..., None]*(ray/f)
    actual_n = m._normal(g, direct_xyz, direct_member)
    np.testing.assert_allclose(m._reference_normal(g, direct_xyz, owner), actual_n, atol=1e-9, rtol=0)
    if u.shape == (4*56, 4*104):
        j = _SIGNS.index(s)
        ref_xyz = origin + z[..., None]*(ray/f)
        ref_n = m._reference_normal(g, ref_xyz, owner)
        for i in (2*g, 2*g+1):
            sun = m._sun(i, j)
            if sun is None or i == 3 or (i == 5 and j != 1):
                continue
            back, terrain, rock = m._lighting(g, ref_xyz, ref_n, sun)
            front = np.einsum("ijk,k->ij", actual_n, sun) > 0
            assert np.array_equal(front, ~back)
            hits, _ = m._trace(g, direct_xyz[front], sun, m._EPS)
            assert np.array_equal(np.isfinite(hits), (terrain | rock)[front])
    return float(err.max())


def _geometry(g, data):
    v, u = np.indices((56, 104), dtype=np.float64)
    z = data["xyz"][..., 2]
    f, b = m._RIGS[g]
    err = 0.
    count = 0
    for s in _SIGNS:
        for sub in (1, 4):
            vs, us = (np.indices((56*sub, 104*sub), dtype=np.float64)+.5)/sub-.5
            zz, owner = m._reference(g, s, us, vs)
            err = max(err, _compare(g, s, us, vs, zz, owner))
            count += zz.size
    for j, s in enumerate((1, -1)):
        x, y, _ = np.moveaxis(data["xyz"], -1, 0)
        u2 = f*(x+s*b)/z + 51.5
        v2 = f*y/z + 27.5
        np.testing.assert_allclose(u2, data["side_u"][j], atol=1e-12, rtol=0)
        np.testing.assert_allclose(v2, v, atol=1e-12, rtol=0)
        # v 为同一行整数。不能让舍入误差把 0 或 55 判出画。
        valid = (u2 >= 0.) & (u2 <= 103.)
        vis, occ = data["visible"][j], data["occluded"][j]
        side, owner = data["side_z"][j], data["side_owner"][j]
        assert np.array_equal(valid, data["in_frame"][j])
        assert np.array_equal(valid, vis ^ occ) and not (vis & occ).any()
        assert (side[~valid] == 0).all() and (owner[~valid] == -1).all()
        assert (abs(z[vis]-side[vis]) <= 1e-8).all()
        assert (owner[vis] == data["owner"][vis]).all()
        assert (z[occ]-side[occ] > 1e-8).all()
        err = max(err, _compare(g, s, u2[valid], v[valid], side[valid], owner[valid]))
        count += int(valid.sum())
    assert np.array_equal(np.unique(data["owner"]), np.arange(1+len(m._ROCKS[g])))
    assert (data["slope_deg"] > 90).any() == bool(g)
    if g == 0:
        assert not data["occluded"].any()
    else:
        assert data["occluded"].any(axis=(1, 2)).all()
    return count, err


def _illumination(i, data):
    p = data["xyz"]
    for j in range(3):
        back, ground, rock, active = (data[name][j] for name in
                                     ("backlit", "terrain_blocked", "rock_only_blocked", "cast"))
        assert (back.astype(int) + ground + rock <= 1).all()
        light = m._sun(i, j)
        if light is None:
            assert not (back | ground | rock | active).any()
            continue
        assert abs(np.linalg.norm(light)-1) < 1e-14
        front = np.einsum("ijk,k->ij", data["normal"], light) > 0
        assert np.array_equal(front, ~back)
        distance, _ = m._trace(i//2, p[front], light, m._EPS)
        assert np.array_equal((ground | rock)[front], np.isfinite(distance))
        assert np.array_equal(active, (ground | rock) & (i != 3))
        assert rock.any()
        if i != 7:
            assert (ground & (data["owner"] == 0)).any()


def _pair(g, a, b):
    """同一几何配对和同一随机流。只按设计检查变化范围。"""
    changed = np.any(a != b, axis=(1, 2))
    if g == 0:
        for j in range(3):
            rng = np.random.Generator(np.random.PCG64([311, 0, 1, j]))
            noise = rng.uniform(-.0015, .0015, (56, 104))
            np.testing.assert_allclose(b[j]-noise, .44, atol=5e-16, rtol=0)
            assert np.ptp(a[j]-noise) > .1
    if g == 1:
        assert (b >= a).all()
    assert np.array_equal(changed, [False, True, False] if g == 2 else [True]*3)


def _sha(**arrays):
    """按键名排序。统一小端、C 次序并记录名字、形状和类型。"""
    h = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        a = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
        h.update(f"{name}:{a.shape}:{a.dtype.str}\n".encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def _fingerprint(i, images, camera, truth, data):
    rig = np.asarray([camera[k] for k in ("f", "b", "cx", "cy")])
    return dict(scene=i, inputs_sha256=_sha(images=images, rig=rig),
                truth_sha256=_sha(**truth), extra_sha256=_sha(**{k: data[k] for k in _EXTRA}))


def _counts(i, data, clip):
    d = data["disparity"]
    both = data["in_frame"].all(axis=0)
    plus, minus = data["visible"]
    back, terrain, rock, cast = (data[key] for key in
                                 ("backlit", "terrain_blocked", "rock_only_blocked", "cast"))
    bins = [both & p & q for p, q in ((plus, minus), (plus, ~minus),
                                       (~plus, minus), (~plus, ~minus))]
    crop = (~both).sum()
    assert crop + sum(x.sum() for x in bins) == 56*104
    return dict(scene=i, group=i//2, min_d_px=f"{d.min():.6f}", max_d_px=f"{d.max():.6f}",
                rock_px=(data["owner"] > 0).sum(), edge_px=data["edge"].sum(),
                overhang_px=(data["slope_deg"] > 90).sum(), crop_px=crop,
                both_px=bins[0].sum(), plus_only_px=bins[1].sum(),
                minus_only_px=bins[2].sum(), neither_px=bins[3].sum(),
                occ_plus_px=data["occluded"][0].sum(), occ_minus_px=data["occluded"][1].sum(),
                back_px=back[0].sum(), terrain_block_px=terrain[0].sum(),
                rock_only_block_px=rock[0].sum(), self_terrain_px=(terrain[0] & (data["owner"] == 0)).sum(),
                cast_px=cast[0].sum(), cast_plus_px=cast[1].sum(), clipped_samples=clip)


def _scene(i):
    images, camera, truth = m.render(i)
    assert images.shape == (3, 56, 104) and images.dtype == np.float64
    assert 0 <= images.min() < images.max() <= 1
    assert set(camera) == {"cx", "cy", "f", "b"} and all(type(x) is float for x in camera.values())
    assert (camera["cx"], camera["cy"]) == (51.5, 27.5)
    assert 80 <= camera["f"] <= 120 and .11 <= camera["b"] <= .19
    assert set(truth) == {"disparity", "visible", "edge"}
    d, vis, edge = (truth[k] for k in ("disparity", "visible", "edge"))
    assert d.dtype == np.float64 and 2.5 <= d.min() < d.max() <= 13.5
    assert (abs(d-np.rint(d)) > .1).any()
    assert d.shape == edge.shape == (56, 104) and vis.shape == (2, 56, 104)
    assert edge.dtype == vis.dtype == bool
    clip = 0
    for j in range(3):
        image, hit = m._image(i, j)
        assert np.array_equal(image, images[j])
        clip += hit
    assert clip == 0
    data = m.truth_layers(i)
    assert set(data) == (set(_EXTRA) | set(truth))
    assert all(np.array_equal(a, data[k]) for k, a in truth.items())
    assert all(np.isfinite(a).all() for a in data.values())
    _illumination(i, data)
    return images, data, _fingerprint(i, images, camera, truth, data), _counts(i, data, clip)


def _csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main():
    if not __debug__:
        raise RuntimeError("必须启用 assert")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-tables", action="store_true", help="显示本次表格，不修改已冻结的表")
    args = parser.parse_args()
    _special()
    rows, hashes = [], []
    assert len(set(m._RIGS)) == 4
    for g in range(4):
        bound = _bounds(g)
        a, layers, sig, counts = _scene(2*g)
        rays, err = _geometry(g, layers)
        b, other, sig2, counts2 = _scene(2*g+1)
        _pair(g, a, b)
        assert sig["truth_sha256"] == sig2["truth_sha256"]
        for key in ("xyz", "normal", "slope_deg", "owner", "side_u", "in_frame",
                    "side_z", "side_owner", "occluded"):
            assert np.array_equal(layers[key], other[key])
        rows.extend([counts, counts2])
        hashes.extend([sig, sig2])
        print(f"group={g} monotonicity_bound={bound:.9f} rays={rays} max_abs_z_m={err:.9g}",
              flush=True)
    assert len({x["inputs_sha256"] for x in hashes}) == 8
    assert len({x["truth_sha256"] for x in hashes}) == 4
    for name, table in (("counts.csv", rows), ("fingerprints.csv", hashes)):
        if args.print_tables:
            print(name)
            print(_csv(table), end="")
        else:
            assert (_HERE/name).read_text(encoding="utf-8") == _csv(table), name
    print("R311 geometry and control checks passed" if args.print_tables
          else "R311 geometry, control and fingerprint checks passed")


if __name__ == "__main__":
    main()
