"""R325 独立计分。只依赖传入的数组，轴深单位米，视差单位像素。"""

import numpy as np


def verify(t, init, pred, at4, fb, terrain):
    """每行两列依次是中心与右移四像素的端点，at4 来自中心面片。"""
    t, init, pred, at4 = (np.asarray(x, dtype=float) for x in (t, init, pred, at4))
    terrain = np.asarray(terrain)
    if (t.ndim != 2 or t.shape[1] != 2 or init.shape != t.shape or
            pred.shape != t.shape or terrain.shape != t.shape or
            terrain.dtype != np.bool_ or at4.shape != (len(t),)):
        raise ValueError("端点应为 N×2，域为布尔型，外推为 N 维")
    if np.ndim(fb) or not np.isfinite(fb) or fb <= 0:
        raise ValueError("fb 应为有限正标量")
    fb = float(fb)

    def positive(x):
        return np.isfinite(x) & (x > 0)

    def depth(d):
        if not positive(d).all():
            raise ValueError("有效域预测视差有缺口")
        z = fb / d
        if not positive(z).all():
            raise ValueError("轴深超出数值范围")
        return z

    def mae(delta):
        return float(np.abs(delta).mean()) if delta.size else float("nan")

    # 掩膜完全由域、真值和初值确定。先冻结细层，再读取评分所需的预测。
    valid = terrain & positive(t) & positive(init)
    fine = np.zeros_like(valid)
    fine[valid] = ((np.abs(depth(init[valid]) - t[valid]) <= 1.0) &
                   (np.abs(init[valid] - fb / t[valid]) <= 1.0))
    center = valid[:, 0]
    ref = t[center, 0]
    old = np.abs(depth(init[center, 0]) - ref)
    new = np.abs(depth(pred[center, 0]) - ref)
    keep = fine[center, 0]

    # 高差按右减左。两个端点各自的带符号误差相减，最后才取绝对值。
    pair = fine.all(axis=1)
    residual = depth(pred[pair]) - t[pair]
    extrap = depth(at4[pair]) - t[pair, 1]
    return dict(n=len(ref), mae=mae(new), bad0=int((old > 1).sum()),
                bad=int((new > 1).sum()), into=int(((old <= 1) & (new > 1)).sum()),
                into_fine=int((new[keep] > 1).sum()), n_fine=int(keep.sum()),
                fine_mae=mae(new[keep]), n_pair=len(extrap),
                ind_mae=mae(residual[:, 1] - residual[:, 0]),
                same_mae=mae(extrap - residual[:, 0]))
