# E008 单次发射多光斑接口

使用 E007 同级的 `laser_support`。按下例把 `04_月球数据` 加入 Python 搜索路径。运行时只依赖 NumPy、SciPy 和这两个同级目录。所有几何量由调用方指定。以下五束和位姿均为人工示例。

```python
import sys
import numpy as np
sys.path.insert(0, "04_月球数据")
from beam_group import Grid, BeamPlan

grid = Grid(97, lon_deg=359.999, lat_deg=12., step_m=1.5, radius_m=1737400.)
e, s = grid.es()
height = 1. + .03*e - .02*s + .2*np.cos(e/7.)
valid = np.ones_like(height, dtype=bool)
centers = [[0.,0.], [36.,0.], [0.,36.], [-36.,0.], [0.,-36.]]
plan = BeamPlan(grid, centers, diameter_m=[4.,5.,6.,7.,8.],
                translation_m=10., rotation_deg=3., independent_m=.5)
o = plan.apply(height, valid)
print(o["ok"], o["value_m"], o["pairs"], o["delta_m"])
print(o["separate_m"], o["shared_m"])
w = plan.pose(height, valid, shift_es_m=[3.,-4.], angle_deg=2.)
print(w["delta_m"])
```

## 输入

`BeamPlan(grid, centers_es_m, diameter_m, *, translation_m=0., rotation_deg=0., independent_m=0., pivot_es_m=(0.,0.), kernel="disc", pairs=None, divisions=5, overlay=True)`

- `Grid` 复用 E007。奇数格心 N×N，列向东、行向南。经纬到米可用 `e,s = grid.to_es(lon_deg,lat_deg)`，经度向东，纬度向北。外部为东、北坐标时输入 (E,−N)。`height_m` 是月心距减参考半径的径向高程，单位 m，向外为正。
- `centers_es_m` 为 [M,2]，按光束编号提供相对格网中心的东、南坐标，允许亚格点和任意几何。至少两束。每个计划对应同一次发射。直径 `diameter_m` 为正数或 [M]，不做取整。4–8 m 仅为合成取值，未核定仪器直径。
- `kernel` 可选均匀圆盘 `disc`、截断高斯 `gaussian`、中心点 `center`。高斯 σ=D/4，截至 3σ 后归一。不同核各建一个计划，各自判定支持。
- `translation_m` 是共用平移向量模长上限 T。共用转角在 ±`rotation_deg` 内，正向从东转向南，绕 `pivot_es_m` 旋转后平移。每束另加模长不超过 `independent_m` 的独立位移，标量或 [M]。角度、定位余量均为确定性上限。默认全零。没有内置仪器假设。
- `pairs` 为 [P,2] 整数下标，可指定方向，默认按 i<j 枚举。差分固定为 **j 减 i**。按名义中心距标注 20–100 m 闭区间，无自动删选。`divisions` 是共同平移域每轴的细分数，1 可快速给出较宽的界。
- `plan.apply(height_m, valid)` 使用 [N,N] 预测和同形布尔掩膜，生成名义结果与连续位姿外界。`plan.apply_many(heights, masks)` 接收 [B,N,N] 并按原序返回结果列表。
- `plan.pose(height_m, valid, *, shift_es_m=(0.,0.), angle_deg=0., errors_es_m=None)` 返回给定可行共同姿态和 [M,2] 独立偏移下的点预测及差分。越出预设范围报错。保持整个包络的准入标记，不能借单个姿态挽救失败光束。
- `overlay=True` 同时构造两束 P1 网格的叠加顶点，收紧相关外界。批量计划很多或平移半径较大时，可选 `overlay=False` 仅使用分箱仿射包络。两种模式都保留同姿态约束。光束位置、直径、核、格距或位姿域改变须另建计划。

## 输出

下表中 M 为束数，P 为光束对数。所有区间最后一轴固定为 [下界, 上界]，单位 m。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `ok` | 标量 | 全部 M 束拥有完整支持 |
| `full`，`reason` | M | 各束几何准入和拒绝原因。成功为空串，`edge` 为外框不足，`missing` 为内部缺失，`empty` 为全图无有效节点 |
| `clearance_m`，`required_m` | M | 名义位置实际净空、完整包络所需半径。相切即拒绝 |
| `centers_es_m`，`diameter_m`，`kernel` | M×2，M，标量 | 当前预测位置、给定直径、核类型 |
| `pairs`，`baseline_m`，`in_band` | P×2，P，P | 有序 (i,j)、名义距离、名义距离是否落入 [20,100] m |
| `pair_ok` | P | i 与 j 均完整。和距离标记独立 |
| `value_m`，`delta_m` | M，P | 积分高程和高程差 hⱼ − hᵢ。这里的 `delta_m` 是预报量 |
| `mass_error` | 标量 | 本次所有预建核归一前最大质量偏差，中心点核为零 |
| `point_m` | M×2 | 每束单独允许完整位姿域的高程外界 |
| `separate_m` | P×2 | 两束高程外界交叉相减，可能同时使用不相容的两组姿态 |
| `shared_m` | P×2 | 共同平移和转角、各束独立余量下的差分外界 |
| `translation_point_m`，`translation_separate_m`，`translation_shared_m` | M×2，P×2，P×2 | 用相同全域准入和包络，仅保留共同平移自由度，转角和独立误差固定为零 |

`pose` 只返回表中到 `mass_error` 为止的字段，`value_m` 和 `delta_m` 对应该次真实可行的**合成模型姿态**。若只研究共同平移，使用 `shift_es_m` 且令另外两项为零。任一姿态的全部差分共享该姿态，逐对各取上界不一定能组成同一发射的结果。对不同姿态取样本最小值和最大值只能给出已达到的范围，不能当作连续域极值。

`valid` 必须是实际可用格心的布尔掩膜。非有限值和遮罩节点同样失效，不插补。失败束及涉及它的所有差分和区间输出 NaN，其余束保留供排查。若协议按完整发射评分，必须先检查 `ok`。若协议预先指定比较列表，逐对报告 `pair_ok` 与 `in_band`，保留失败记录。不能事后根据宽度或残差选择姿态、光束对或核。输入错误抛 `ValueError`，内部包络或数值自检失败抛 `ArithmeticError`。

数值上所有区间均留浮点余量。完全固定姿态时，区间围绕单次计算结果，仍带该余量。几何推导和误差条件见 [说明](README.md)。
