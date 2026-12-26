"""新版同光 null_audit。仅接收调用者显式给出的开发场景，不加载原批或保留组。"""

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent


def outcome(w, flat_minus_ref, observed_difference, sigma, alpha):
    """返回条件误报、抽样报坑、无方向拒判、条件抽样方差。"""
    w, mu, draw = [np.asarray(x, dtype=float) for x in (w, flat_minus_ref, observed_difference)]
    if not (
        w.shape == mu.shape == draw.shape
        and w.ndim == 1
        and 0 < alpha < 1
        and np.isfinite([w, mu, draw]).all()
        and np.isfinite(sigma)
        and sigma > 0
    ):
        raise ValueError("invalid audit inputs")
    norm = np.linalg.norm(w)
    # 原方向生成器只会给出全零或单位向量。沿用正式判决的活动阈值。
    if norm <= 0.5:
        return 0.0, 0, 1, 0.0
    if abs(norm - 1.0) > 1e-9:
        raise ValueError("active filter must have unit norm")
    threshold = ndtri(1 - alpha)
    prob = float(ndtr((w @ mu / sigma - threshold) / norm))
    hit = int(w @ draw > sigma * threshold)
    return prob, hit, 0, prob * (1 - prob)


def null_audit(scenes, cfg, prior):
    """s 为原开发生成器的 Scene，分母含拒判。固定场景和 guide 后积分。"""
    legacy = HERE.parent / "active_design"
    sys.path.insert(0, str(legacy))
    try:
        import ranking
        import synthetic
    finally:
        sys.path.pop(0)
    assert all(Path(m.__file__).resolve().parent == legacy for m in (ranking, synthetic))
    sigma = np.sqrt(2 * cfg["sigma_ref"] ** 2 + cfg["sigma_new"] ** 2)
    records = []
    for s in scenes:
        sun = np.zeros_like(s.sun_delta)
        rule = ranking.select(s.guide, s.cameras, sun, True, prior)
        k = rule.choices()["hull"]
        flat = synthetic.render(
            s.appearance,
            cfg["grid_half_m"],
            synthetic.bank(cfg)[:1],
            0.0,
            s.cameras[k : k + 1],
            np.array(cfg["reference_sun"]),
            sun[k : k + 1],
            s.pose,
        )
        mean = s.offset + s.gain * flat.ravel()
        ref = s.appearance(*ranking.grid(cfg["grid_half_m"])).ravel()
        anchor = ranking.crop(s.anchor, cfg["pad_m"]).ravel()
        records.append(
            outcome(
                rule.filters[k], mean - ref, mean + s.future_noise[k] - anchor, sigma, cfg["alpha"]
            )
        )
    if not records:
        raise ValueError("empty audit")
    probs, hits, abstain, var = np.asarray(records).T
    return dict(
        n=len(probs),
        expected=float(probs.mean()),
        hits=int(hits.sum()),
        direct=float(hits.mean()),
        reject_no_direction=int(abstain.sum()),
        direct_se=float(np.sqrt(var.sum()) / len(records)),
    )


def regression():
    """常量无噪 guide 与非零方向的回归，参数为新建手算例。"""
    legacy = HERE.parent / "active_design"
    sys.path.insert(0, str(legacy))
    try:
        from ranking import Prior, grid, select
        from synthetic import Scene
    finally:
        sys.path.pop(0)
    config = dict(
        grid_half_m=5,
        pad_m=3,
        guide_smoothing_m=1.0,
        sigma_new=0.013,
        sigma_ref=0.009,
        templates_xy_width_m=[[0.0, 0.0, 2.0]],
        reference_sun=[0.0, 0.0],
        alpha=0.05,
    )
    prior = Prior(5, 3, 1.0, ((0.0, 0.0, 2.0),))
    cams = np.array([[0.035, 0.0], [0.0, 0.07]])
    same = np.zeros_like(cams)

    def make(plain):
        def appearance(x, y):
            return 0.43 + np.zeros_like(x) if plain else 0.4 + 0.10 * np.sin(x + 0.4 * y)

        u = appearance(*grid(8))
        rule = select(u, cams, same, True, prior)
        v = rule.filters[rule.choices()["hull"]]
        assert (np.linalg.norm(v) <= 0.5) == plain
        # 确定性注入一次超阈值读数。无方向时无论输入多大均不得报坑。
        noise = np.full((2, 121), 1.0e3) if plain else 0.10 * rule.filters
        return Scene(
            appearance, u, u, cams, same, (0.0, 0.0, 0.0), 1.0, 0.0, np.zeros((1, 4)), 0, noise
        )

    zero, nonzero = make(True), make(False)
    result = {}
    for name, batch in (("zero", [zero]), ("active", [nonzero]), ("mixed", [zero, nonzero])):
        result[name] = null_audit(batch, config, prior)
    assert result["zero"] == dict(
        n=1, expected=0.0, hits=0, direct=0.0, reject_no_direction=1, direct_se=0.0
    )
    for name, n in (("active", 1), ("mixed", 2)):
        r = result[name]
        assert r["hits"] == 1 and r["reject_no_direction"] == n - 1 and r["direct"] == 1 / n
        np.testing.assert_allclose(
            [r["expected"], r["direct_se"]], [0.05 / n, np.sqrt(0.05 * 0.95) / n]
        )
    # 非零均值与非零抽样，公式与旧有效分支相同。
    for m in (-3.0, -0.1, 0.0, 0.1, 3.0):
        p, h, a, _ = outcome([1.0, 0.0], [m, 0.0], [m, 0.0], 1.0, 0.05)
        assert p == ndtr(m - ndtri(0.95)) and h == int(m > ndtri(0.95)) and a == 0
    return result


if __name__ == "__main__":
    print(regression())
