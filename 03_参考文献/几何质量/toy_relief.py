"""独立的逐行正交小算例。由解析表面画图，用固定核拟合高程，不是 3DGS。"""
import argparse
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

N, GSD, RADIUS = 33, 0.5, 4.0
AXIS = np.arange(N, dtype=float)
X = (AXIS - N // 2) * GSD
R = np.hypot(X[:, None], X[None, :]) / RADIUS
ROI = R <= 1.25
FLOOR = R <= 0.25
RIM = (0.86 <= R) & (R <= 1.10)
ZERO = np.zeros_like(R)
NOISE = 0.012
KERNEL = 0.65
STEPS = 16
ANGLES = (0, 2, 8, 16)
SEEDS = range(93001, 93013)
OFFSETS = np.arange(-4, 5)
SUPPORT = AXIS.astype(int)[:, None] + OFFSETS
VALID = (SUPPORT >= 0) & (SUPPORT < N)
INDEX = SUPPORT.clip(0, N - 1)
SCATTER = (INDEX + (N * AXIS.astype(int))[:, None, None]).ravel()


def depth(h):
    return np.median(h[RIM]) - np.median(h[FLOOR])


def draw(h, color, k):
    # 无遮挡、同一照明。把沿投影方向的行坐标除以 cos(角度)，使平面保持原网格。
    if not k or not h.any():
        return color.copy()
    u = AXIS - k * h
    assert np.all(np.diff(u, axis=1) > 0)
    return np.stack([np.interp(AXIS, pos, row) for pos, row in zip(u, color)])


def scenes(seed):
    rng = np.random.default_rng(seed)
    h = -0.85 * np.maximum(1 - R**2, 0)**2 + 0.10 * np.exp(-((R - 1) / 0.15)**2)
    albedo = 0.57 + 0.085 * np.tanh(2 * gaussian_filter(rng.normal(size=R.shape), 0.7))
    dy, dx = np.gradient(h, GSD)
    pit = albedo * (0.8 - 0.6 * dx) / np.sqrt(1 + dx**2 + dy**2)
    assert 0 < pit.min() and pit.max() < 0.8  # M 的反照率为 pit/0.8
    return (("P", h, pit), ("M", ZERO, pit), ("F", ZERO, 0.8 * albedo))


def sweep(center, sides, k):
    # 三视图平面扫描，代价相同时优先选择接近零的高度。
    cost = np.full_like(center, np.inf)
    h = np.zeros_like(center)
    for z in sorted(np.arange(-1.5, 1.501, 0.125), key=abs):
        err = np.zeros_like(center)
        for image, a in zip(sides, (-k, k)):
            u = np.clip(AXIS - a * z, 0, N - 1)
            j = np.minimum(u.astype(int), N - 2)
            sample = image[:, j] + (u - j) * (image[:, j+1] - image[:, j])
            err += (center - sample)**2
        local = uniform_filter(err, 5)
        take = local < cost
        h[take], cost[take] = z, local[take]
    return h


def splat(h, color, k, target=None):
    # 沿每条扫描行对固定颜色的核做归一化泼溅。返回图像或平方误差和的一半的梯度。
    dist = -OFFSETS + k * h[:, INDEX]
    w = np.exp(-0.5 * (dist / KERNEL)**2) * VALID
    w /= w.sum(axis=-1, keepdims=True)
    colors = color[:, INDEX]
    pred = (colors * w).sum(axis=-1)
    if target is None:
        return pred
    d = -k / KERNEL**2 * dist * w * (colors - pred[..., None])
    return np.bincount(SCATTER, weights=((pred-target)[..., None]*d).ravel(),
                       minlength=N*N).reshape(h.shape)


def refine(init, center, sides, k):
    h, m, v = init.copy(), 0.0, 0.0
    for step in range(1, STEPS+1):
        grad = splat(h, center, -k, sides[0]) + splat(h, center, k, sides[1])
        # 两种初始值用相同的一阶差分正则和固定步数，不用参考高度或验证图早停。
        for axis in (0, 1):
            delta = np.diff(h, axis=axis)
            pads = [(0, 0), (0, 0)]
            pads[axis] = (1, 1)
            grad -= 0.0002 * np.diff(np.pad(delta, pads), axis=axis)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        h -= 0.06 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        np.clip(h, -1.5, 1.5, out=h)
    return h


def fit(images, k):
    center, sides = images[0], images[1:]
    initial = sweep(center, sides, k)
    return (ZERO, initial, refine(ZERO, center, sides, k), refine(initial, center, sides, k))


def check_gradient():
    rng = np.random.default_rng(2703)
    h, direction, c, t = rng.normal(size=(4, N, N))
    k, eps = 0.48, 1e-6

    def loss(z):
        return 0.5 * np.square(splat(z, c, k) - t).sum()

    fd = (loss(h + eps*direction) - loss(h - eps*direction)) / (2*eps)
    analytic = (splat(h, c, k, t) * direction).sum()
    np.testing.assert_allclose(analytic, fd, rtol=1e-6, atol=1e-6)


def simulate(degrees):
    k = np.tan(np.deg2rad(degrees)) / GSD
    for seed in SEEDS:
        worlds = scenes(seed)
        noise = np.random.default_rng(seed+100000).normal(0, NOISE, (3, N, N))
        p, m, _ = worlds
        assert np.array_equal(draw(*p[1:], 0), draw(*m[1:], 0))
        for label, truth, color in worlds:
            inputs = np.stack([draw(truth, color, a) for a in (0, -k, k)]) + noise
            estimates = fit(inputs, k)
            if not k:
                assert all(np.array_equal(z, ZERO) for z in estimates)
            # 保留视角仅用于计分。零角度的图像重复，不计作新视图。
            psnrs = []
            for z in estimates:
                residuals = [(splat(z, inputs[0], a) - draw(truth, color, a))[ROI]
                             for a in (-0.6*k, 0.6*k)]
                psnrs.append(-10 * np.log10(np.mean(np.square(residuals))))
            d = np.array([depth(z) for z in estimates])
            mae = np.array([np.mean(np.abs(z - truth)[ROI]) for z in estimates])
            yield label, seed, d, mae, np.array(psnrs), depth(truth)


def half_weights(disagreement):
    # 同分按均匀抽样的期望权重分配，避免把样本顺序误当作置信度。
    limit = len(disagreement) / 2
    threshold = np.sort(disagreement)[int(limit)-1]
    w = (disagreement < threshold).astype(float)
    tied = disagreement == threshold
    w[tied] = (limit - w.sum()) / tied.sum()
    assert np.isclose(w.sum(), limit)
    return w


def report(degrees, details):
    rows = list(simulate(degrees))
    labels, seeds, d, mae, psnr, true = map(np.array, zip(*rows))
    assert len(rows) == 3 * len(SEEDS)
    print("angle", degrees, "true_P_depth", round(true[0], 4))
    for label in ("P", "M", "F"):
        take = labels == label
        print(label, "MAE", np.round(mae[take].mean(axis=0), 4),
              "depth", np.round(d[take].mean(axis=0), 4))
    if degrees:
        flips = valid = 0
        for i, j in combinations(range(4), 2):
            dp, de = psnr[:, i] - psnr[:, j], mae[:, i] - mae[:, j]
            keep = (np.abs(dp) >= 0.2) & (np.abs(de) >= 0.01)
            flips += np.count_nonzero(keep & (dp * de > 0))
            valid += keep.sum()
        print("NVS-vs-MAE flips (0.2 dB, 0.01 m)", flips, "/", valid)
    # 拒判只看两起点的深度差，测量对象为立体起点优化后输出。
    w = half_weights(np.abs(d[:, 2] - d[:, 3]))
    error = np.abs(d[:, 3] - true)
    print("depth_MAE full/half", round(error.mean(), 4), round(np.average(error, weights=w), 4))
    for label in ("P", "M", "F"):
        take = labels == label
        called = take & (d[:, 3] >= 0.30)
        print(label, "n, kept, calls, kept_calls", take.sum(), w[take].sum(),
              called.sum(), w[called].sum())
    if details:
        for i, tag in enumerate(labels):
            print("case", degrees, seeds[i], tag, "weight", w[i],
                  "depth", d[i], "MAE", mae[i], "PSNR", psnr[i] if degrees else "NA")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    check_gradient()
    print("flat, stereo, flat+fit, stereo+fit")
    for angle in ANGLES:
        report(angle, args.details)
