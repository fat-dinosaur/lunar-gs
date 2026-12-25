# E007 径向高程支持算子

运行时只需 NumPy 与 SciPy。默认位置顺序为中心、东、东南、南、西南、西、西北、北、东北，八向位移的**模长**均为 50 m。以格网中心为原点，列向东、行向南。偏移与核尺度都定义在局部等距圆柱图面上。

```python
import sys
import numpy as np
sys.path.insert(0, "04_月球数据/laser_support")
from laser_support import Grid, Plan, eight_offsets, score_many

grid = Grid(97, lon_deg=359.999, lat_deg=12., step_m=2., radius_m=1737400.)
lon, lat = grid.lonlat()
east, south = grid.es()
height_m = 3. + .02*east - .03*south + .001*east**2
valid = np.ones((97, 97), dtype=bool)

plan = Plan(grid)                              # 直径 40、30、50 m
out = plan.apply(height_m, valid)
print(out["ok"], out["disc_m"][0, 0])
print(out["disc_m"][0, 1:])                   # 同直径八向
print(out["plane"]["amplitude_m"])

# 已给定连续直径时不舍入，支持一次查询多个直径或复用同一计划。
custom = Plan(grid, diameter_m=[38.73, 41.202], offsets_es_m=eight_offsets(50., 17.))
h_batch = np.stack([height_m, height_m])
m_batch = np.stack([valid, valid])
batch = custom.apply_many(h_batch, m_batch)     # 两幅各算两个直径
rows = score_many(grid, h_batch, m_batch, [38.73, 41.202])  # 每幅只算自己的直径
for row in rows:
    if row["ok"][0]:
        print(row["disc_m"][0, 0])
    else:
        print(row["reason"][0])
```

- `Grid(n, lon_deg, lat_deg, step_m=2., radius_m=1737400.)` 表示奇数方格网，中心为第 (n−1)/2 行和列的**格心**。输入是径向高程，不做切面高度或投影变换。支持从东向南量起的任意偏移方位角。外部若用北向正，将其取负再传入。
- `Plan(grid, diameter_m=(40.,30.,50.), *, offsets_es_m=None, guard_m=50., sigma_mode="moment")` 的额外偏移为 [K−1,2]，不含名义中心。传空列表只求名义中心。有效连续定位余量取请求余量和最大偏移模长两者的较大值。高斯标准差默认为直径的四分之一，可显式用 `"fwhm"` 切换。截断半径为三倍标准差。
- `apply(height_m, valid)` 要求形状 [N,N] 的预测和同形布尔掩膜。非有限或掩膜无效的节点不能贡献。输出 `diameter_m[D]`、`offsets_es_m[K,2]` 与 `ok[D]`。完整支持涵盖定位余量内的**所有连续平移**。失败直径的预报和极值一律 NaN，保留逐核完整性标记。禁止截核、补洞、按残差选择位移或把某档失败换成另一个直径。
- `center_m, disc_m, gaussian_m` 和逐核极值均为 [D,K]，单直径也保留该轴。整格网去平面指标由 `plane` 返回。使用完全相同的格网大小、步长和核时可跨曲面复用计划。`apply_many` 输入 [B,N,N] 的预测和布尔掩膜，返回 B 个同结构结果。每幅单独检查支持、拟合平面。
- 这里只定义图面算子。输入中没有测高字段，不包含挑选落区、传感器几何准入或评分筛选步骤。本次验证仅用合成格网。

## 评分阶段和批量

`score_many(grid, height_m, valid, diameter_m, *, offsets_es_m=None, guard_m=50., sigma_mode="moment")` 配对 [B,N,N] 与 [B]，返回长度 B 的列表，每项 D=1。仅合并浮点值完全相同的直径，按输入顺序返回。无需构造 B×B 的计划。多批重复使用相同直径组时，先建一次 `Plan` 后多次调用 `apply` 或 `apply_many`。大量不同直径在同一幅上求值时分批建计划可限制峰值内存。核权重仅在进程内缓存，最多 192 套，缓存不包含高程。

格网必须共享 N、步长、参考半径及东南约定。不同中心只改变等距圆柱图面到经纬的变换，同样的图面支持可共用计划。调用方按原记录保留每个中心的经纬和地块编号。用 `grid.to_es(lon_deg, lat_deg)` 把相邻经纬转换为东、南向米数，取跨经度缝的短差。经纬以度为单位，`lonlat()` 使用 [0,360) 东经、北纬为正。经纬度标定和投影变形见 [README](README.md)。

## 字段与失效

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `diameter_m`，`sigma_m`，`support_radius_m` | D | 直径、标准差、3σ 加连续余量，单位 m |
| `sigma_mode`，`effective_guard_m` | 标量 | 核定义、连续余量 m |
| `offsets_es_m`，`clearance_m` | K×2，K | 各中心 E、S 和至失效区最短距离 m，超出外框可为负 |
| `center_full`，`disc_full`，`gaussian_full` | D×K | 各位置单独完整与否，仅用于支持诊断 |
| `guarded_disc_full`，`guarded_gaussian_full` | D | 连续位移包络是否完整 |
| `ok`，`reason` | D | 整档可用与原因。通过为空串。无有效节点为 `empty`，外框不足为 `edge`，内部缺失为 `missing` |
| `center_m`，`disc_m`，`gaussian_m` | D×K | P1 中心点、均匀圆盘均值、截断后重新归一的高斯均值，径向高程 m |
| `disc_min_m`，`disc_max_m`，`gaussian_min_m`，`gaussian_max_m` | D×K | 各核支撑圆内连续曲面最小、最大高程 m |
| 上述四个字段加 `guarded_` 前缀 | D | 所有允许位移对应的支撑圆并集内曲面极值 m，可保守包围任意位移下的核均值 |
| `shifted_center_min_m`，`shifted_center_max_m` | D | 允许位移内的连续中心点极值 m |
| `disc_residual_amplitude_m`，`gaussian_residual_amplitude_m` | D×K | 先去同一个全图平面，再求核内连续曲面半极差 m |
| `plane` | 字典 | 与 D、K 无关，见下段 |

`plane` 使用所有有效且有限的节点等权最小二乘拟合。返回 `count`、`ok`、`intercept_m`、`slope_e`、`slope_s`，以及节点残差的 `ptp_m`、`amplitude_m=ptp_m/2`、`rms_m` 和 `p95_minus_p05_m`。斜率为 m/m。少于三个点或秩不足，`plane.ok` 为假，系数和指标为 NaN。外圈有效点影响去平面指标，掩膜变化时请同时记录计数和覆盖。全图指标可能在某档核失效时仍有值，不能替代该档预报。

非有限高度及遮罩数组中被屏蔽的节点等价于 `valid=False`。输入错误抛出 `ValueError`，权重守恒、非负性或均值范围自检失败抛出 `ArithmeticError`。这两类错误应记录并停止该次计算。对几何支持不足，按 `ok` 和 `reason` 逐档处理并保留失败分母。未指定额外中心时仍默认八向，显式传 `offsets_es_m=[]` 保留连续 50 m 保护。仅在协议明确取消定位余量时才同时指定 `guard_m=0.`。
