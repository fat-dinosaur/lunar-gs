"""可行同貌对与边界回归。仅生成开发样例，不读取结果表。"""

import json
from pathlib import Path

from finite import np, Camera, P, X, Y, SHAPES, columns, image, inverse, pixels, certify, orthogonal
from simulate import THETA
from scipy.spatial import cKDTree


def plateau():
    c = Camera(azimuth=45.0)
    d = c.lo * c.view()
    radius2 = 4.0

    def f(x, y):
        t = np.clip(np.hypot(x, y) - 2, 0.0, 1.0)
        return 1 - t**3 * (10 - 15 * t + 6 * t * t)

    def taper(r):
        t = np.clip((r - 1.0) * 2, 0.0, 1.0)
        return 1 - t**3 * (10 - 15 * t + 6 * t * t), -60 * t * t * (1 - t) ** 2

    def appearance(x, y):
        mask, _ = taper(np.hypot(x, y))
        return 0.4 + 0.15 * (1 - (x * x + y * y) / radius2) * mask

    def render(shift):
        qx, qy = X + shift[0], Y + shift[1]
        u, v = qx, qy
        for _ in range(16):
            z = f(u, v)
            u, v = qx - d[0] * z, qy - d[1] * z
        z = f(u, v)
        assert np.hypot((u - qx) + d[0] * z, (v - qy) + d[1] * z).max() < 1.0e-13
        return pixels(appearance(u, v))

    dist = np.hypot(X, Y)
    mask, slope = taper(dist)
    basis = 0.15 * (-2 * mask / radius2 + (1 - dist**2 / radius2) * slope / dist)
    trans = np.column_stack([pixels(basis * z) for z in (X, Y)])
    deriv = -pixels(f(X, Y) * basis * (X * c.view()[0] + Y * c.view()[1]))
    projected = np.linalg.norm(orthogonal(deriv, trans))
    gap = np.max(abs(render(d / 2) - pixels(appearance(X - d[0] / 2, Y - d[1] / 2))))
    short = d / 4
    one_gap = np.linalg.norm(render(short) - pixels(appearance(X - short[0], Y - short[1])))
    assert np.linalg.matrix_rank(trans) == 2 and np.linalg.norm(deriv) > 0
    assert projected < 1.0e-13 and gap < 1.0e-13 and one_gap > 1.0e-6

    # 只用中心与四邻像素，消去仿射曝光，恢复旋转到图像坐标的中心偏移。
    def recover(arr):
        mid = arr.reshape(25, 25)
        a = np.array([mid[12, 13], mid[13, 12]])
        b = np.array([mid[12, 11], mid[11, 12]])
        return 0.25 * (a - b) / (a + b - 2 * mid[12, 12])

    np.testing.assert_allclose(recover(1.004 * render(short) + 0.003), short - d, atol=1.0e-13)
    t = c.view() - c.tangent
    return dict(
        d_m=d.tolist(),
        p_required_m=max(abs(d)) / 2,
        p_box_m=c.lo * max(abs(t)) / 2,
        gradient_singular_values=np.linalg.svd(trans, compute_uv=False).tolist(),
        raw_derivative=np.linalg.norm(deriv),
        projected=projected,
        alias_max=gap,
        one_underbudget_pair_norm=one_gap,
    )


def field_alias(d):
    s = SHAPES[0]
    u, v, _ = inverse(np.r_[np.zeros(3), d / 2][None, :], s)
    z = np.exp(-0.5 * (u * u + v * v) / s[2] ** 2)
    field = np.array([t * (z - 0.5) / 2 for t in d])
    p = d / 4
    a = image(THETA, np.r_[-p, 0.0, 0.0, 0.0], None, -field)
    b = image(THETA, np.r_[p, 0.0, d], s, field)
    lim = np.linalg.norm(p)
    gap = np.max(abs(a - b))
    assert max(abs(p)) <= 0.08 and np.hypot(*field).max() <= lim and gap < 1.0e-13
    return dict(d_m=d.tolist(), sufficient_warp_m=lim, shift_m=p.tolist(), alias_max=gap)


def sampled_alias():
    c = Camera()
    p = np.array([0.02, -0.02])
    d = c.lo * c.view()
    # 固定同一非零平移，三套采样点互不重叠。
    a = inverse(np.r_[p, 0.0, 0.0, 0.0][None, :], None)[:2]
    b = inverse(np.r_[p, 0.0, d][None, :], SHAPES[0])[:2]
    pts = np.vstack([np.column_stack((x.ravel(), y.ravel())) for x, y in ((X, Y), a, b)])
    distance = cKDTree(pts).query(pts, k=2, workers=1)[0][:, 1].min()
    assert distance > 1.0e-10

    def clean(z):
        return sum(t * v for t, v in zip(THETA, columns(*z)))

    y0, y1 = clean(a), clean(b)
    corr = (pixels(y1) - pixels(y0)) / 2
    change = np.repeat(corr, 4)
    gap = np.max(abs(pixels(y0 + change) - pixels(y1 - change)))
    assert gap < 1.0e-13
    return dict(
        points=len(pts), min_distance_m=distance, min_eps=np.max(abs(corr)), corrected_max=gap
    )


def depth_alias():
    c = Camera()
    depths = [0.16, 0.166]
    rays = [c.view() * np.mean(depths) / a for a in depths]
    obs = [image(THETA, np.r_[np.zeros(3), a * t], SHAPES[0]) for a, t in zip(depths, rays)]
    gap = np.max(abs(obs[1] - obs[0]))
    assert np.max(abs(np.array(rays) - c.view())) <= c.tangent and gap < 1.0e-13
    return dict(depths_m=depths, t=np.array(rays).tolist(), alias_max=gap)


def main():
    c = Camera()
    t = c.view()
    out = dict(
        plateau=plateau(),
        gaussian_field=field_alias(c.lo * t),
        gaussian_field_low=field_alias(c.lo * (t - np.clip(t, -c.tangent, c.tangent))),
        diagonal_field=field_alias(c.lo * Camera(azimuth=45.0).view()),
        sampled=sampled_alias(),
        depth=depth_alias(),
    )
    const = certify(P @ [0.4, 0.0, 0.0, 0.0, 0.0], Camera(cuts=(1, 1, 1, 1, 1)))
    assert not const["active"] and const["power"] == 0 and np.isinf(const["cutoff"])
    assert not np.any(const["w"])
    text = json.dumps(out, indent=2, allow_nan=False) + "\n"
    (Path(__file__).parent / "aliases.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
