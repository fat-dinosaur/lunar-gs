# E017 · 屏幕矩法冻结接口

在 Python 搜索路径首位插入仓库的 `05_算法代码`。只依赖 NumPy 和标准库。

```python
from psf_quadrature import fit, METHODS, Rejected

for method in METHODS:
    try:
        k = fit(P, dP, q, h, area=area, method=method)
    except Rejected as error:
        # Record this rejection, without substituting another estimator.
        continue
    yarr, xarr = k.index
    value, response = k.apply(c)
```

- `METHODS` 是顺序固定的元组 `("positive2", "positive3", "positive5", "signed2", "signed3", "signed5")`。数字表示完整二元多项式总次数。前者为预留先验质量的正权熵投影，后者为允许负权的加权最小二乘。两类使用相同的候选、屏幕先验和矩。无静默降阶、补点或回退。
- `P,dP` 数组形状 `(ny,nx,2)`，末轴依次为屏幕 x、y，材料格第一轴为行。`dP` 是固定材料点随 t 的投影变化。`q` 为固定的二元屏幕坐标。`h` 为正标量，投影与 h 采用同一长度单位。`area` 只接受布尔值。`False` 对应每轴标准差 .75h、每轴在 ±8 标准差处截断后归一的像方高斯。`True` 再与边长 .9h、轴对齐、总质量一的方盒卷积，即输出像元**平均**。若上层明确需要未归一的面积积分，应将两个读数同乘 \((.9h)^2\)。
- 所有输入投影须有限，支撑为 \(\|(P_i-q)/h\|_2<6\)。要求其外有至少一圈未选点，即活跃点不得落在数组首末行列。单可见面、网格覆盖、无重叠与遮挡由调用方保障。核心不读交点、相机模型、连续雅可比、材质或邻接差分。面积模式每次只求一套权，盒矩直接参与等式。
- `index=(yarr,xarr)` 为 NumPy 高级索引，`w,dw` 为同长 float64 向量，分别为权与对 t 的导数。固定材料 `c` 的两个输出等价于 `w @ c[index]`、`dw @ c[index]`，`apply` 先扣一个共同样点降低常量相消。若材料随 t 变化，另加 `w @ dc[index]`。`q,h` 的变化不在本 JVP 内。
- `residual` 为包含常数的所有原始 z 单项式相对精确目标的最大绝对残差。`tangent_residual` 是这些残差导数的最大绝对值乘 h。`condition` 是未作基变换的非常数单项式协方差的谱条件数，正权取剩余熵分量，带符号取原始先验。`scaled_condition` 是相同协方差在目标正交基中的谱条件数。`steps` 为正权接受的牛顿步数，带符号固定 1。`Rejected(ValueError)` 表示输入、支撑、数值或诊断失败，不能仅据此声称数学不可行。
