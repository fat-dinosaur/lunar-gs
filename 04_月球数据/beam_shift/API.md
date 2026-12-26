# E008 同轨位移接口

在工作树根目录运行。运行时使用 NumPy、SciPy 和同级 `laser_support`。小足迹入口复用 E007 格网方向和 P1 三角剖分。只接受预先指定的几何、方法、同帧有向边与权重。所有例子都是人工输入。

## 最小例子

```python
import sys
import numpy as np
sys.path.insert(0, "04_月球数据")
from beam_shift import ShiftTable

axis = [-1., 1.]
x, y = np.meshgrid(axis, axis)
pred = np.array([[3.+x, 3.+0*x], [3.-x, 3.+0*x]])
t = ShiftTable(axis, pred, reference_m=[0., 0.], weights=[.5, .5],
               track=[1, 1], frame=[10, 11], radius_m=1.)
for level in ("edge", "frame", "track"):
    o = t.compare(0, 1, mode=level, tolerance_m=1.e-5, max_splits=512)
    if o["ok"]:
        t.audit(o)
        print(level, o["outer_m"], o["witness_m"], o["gap_m"])
```

两条边处于同轨的不同帧，允许独立平移时差值可在 [−1,1] m 内变化，同轨共用后恒为零，打印的外界另含微小浮点余量。传 `radius_m=None` 使用整个方形表域。

## 由合成 P1 格网构表

```python
import sys
import numpy as np
sys.path.insert(0, "04_月球数据")
from beam_group import Grid
from beam_shift import ShiftTable, frame_offsets, hierarchical_weights

grid = Grid(97, lon_deg=0., lat_deg=0., step_m=1.5)
e, s = grid.es()
z = np.stack([.05*e+.12*np.sin(s/8.), .04*e+.08*np.cos(e/7.)])
mask = np.ones_like(z, dtype=bool)
axis = np.linspace(-6., 6., 17)
f = frame_offsets(grid, z, mask, [[0., 0.], [33., 3.], [0., 30.]],
                  [4., 6., 7.], [[0, 1], [0, 2]], axis, kernel="disc")
tracks, centers, frames, bins = [1, 1], [2, 2], [0, 0], [0, 6]
w = hierarchical_weights(tracks, centers, frames, bins)
t = ShiftTable(axis, f["pred_m"], [1.4, .1], w, tracks, frames,
               radius_m=6., valid=f["valid"], error_m=f["error_m"])
o = t.compare(mode="track")
if o["ok"]:
    print(o["source_outer_m"], o["source_gap_m"])
    print(t.mae(o["shifts_es_m"][1]))
else:
    print(o["coverage"], o["missing_edges"])
```

`frame_offsets(grid, height_m, valid, centers_es_m, diameter_m, pairs, axis_m, *, kernel="disc")` 每帧调用一次。多帧将 `pred_m`、`valid`、`error_m` 分别沿首轴拼接，标签、轨号、帧号、权重同步按原边顺序组织。

- `height_m[M,N,N]` 是径向高程，单位 m。N 为奇数，列东行南。参考球半径默认 1,737,400 m。掩膜为同形布尔数组或共用的 [N,N]。非有限或屏蔽格心失效。
- `centers_es_m[B,2]` 为 B 束相对格网中心的东、南米数。各帧须事先统一平移坐标基，外部坐标是东、北时改为 (E,−N)。`diameter_m` 为正数或 [B]。核支持 `disc` 均匀圆盘、`center` 中心点。未实现高斯核的连续源误差证明。
- `pairs[E,2]` 为从零开始的整数束号 i,j，差取 j 减 i。整帧各束统一平移，未引入单束额外位移或转角。返回 `pred_m[E,M,K,K]`、`valid[E,M]` 和同形误差界 `error_m = interpolation_m + numerical_m`。任一束的完整偏移方框加核外接框碰外边界或无效格元，该束相关边失效。这比只检查圆域更保守。

## 整帧表与固定比较

`ShiftTable(axis_m, pred_m, reference_m, weights, track, frame, *, radius_m=None, valid=None, error_m=0.)`

| 输入 | 定义 |
| --- | --- |
| `axis_m[K]` | 严格递增，首值负、末值正，东西和南北共用。可不等距。K ≥ 2。 |
| `pred_m[E,M,K,K]` | E 条边、M 种方法、南移行、东移列的预测高差 m。表内采用左上至右下 P1 插值，不是四邻双线性。 |
| `reference_m[E]` | 同一条边所有方法共用的参考高差 m。此处核验均为人工值。 |
| `weights[E]` | 冻结正权重，和为 1。禁止删除缺失项后重算。 |
| `track[E]`、`frame[E]` | 整数或非空字符串标识。帧按 (轨号,帧号) 分组，帧号必须能在本轨内唯一标识一次发射。 |
| `radius_m` | 以零为中心的闭圆盘，须完全位于表内。省略时使用整个闭方框。 |
| `valid[E,M]` | 可选的完整支持布尔矩阵。任何表节点或参考差非有限均拒绝对应比较。 |
| `error_m` | 非负标量或 [E,M]，每条预测高差从表到连续源的全域绝对误差上限。默认零仅适用于把 P1 表本身定义成目标。 |

`hierarchical_weights(track, center, frame, direction_bin)` 逐级按轨、中心、帧、预先给定的 15° 方向箱、边等分。传入原完整边表。不同方向箱的边数不必相同。跨帧边和同帧边不得合并。

## 求解、重放与失败

`t.compare(baseline=0, candidate=1, *, mode="track", tolerance_m=1.e-4, max_splits=512)` 求基准 MAE 减候选 MAE。正值有利于候选。按每轨一个平移求解，或以 `frame`、`edge` 放宽。每个独立组以组内归一权重控制容差，按原总质量聚合。`max_splits` 是每组最多细分的父三角形数量，初始网格不计入。

| 输出 | 含义 |
| --- | --- |
| `ok`、`coverage`、`missing_edges` | 两个方法所需数据完整与否、原权重覆盖、缺失边下标。缺数据返回 `reason="incomplete"`，仅给不重权的宽外界，可能无穷，不报告完整见证。 |
| `outer_m=[L,U]` | 表目标的外界。 |
| `witness_m=[l,u]` | 两个可行姿态组的实际表分数。L ≤ min ≤ l，u ≤ max ≤ U。 |
| `gap_m=[l−L,U−u]` | 表模型两端的剩余间隙。`converged` 仅指这两个间隙均达到容差。 |
| `shifts_es_m[2,E,2]` | 下、上见证，按边排列。相同组的向量严格相同。 |
| `mae_m[2,M]` | 所有方法在上述两组见证上的 MAE。其他方法若不完整相应列为 NaN。 |
| `groups`、`splits` | 每组键、质量、组内外界、见证位移、分裂批次、叶数及停止原因，另报总分裂数。停止原因包括 `tolerance`、`budget`、`depth`。 |
| `source_error_m`、`source_outer_m` | 总误差 η 和连续源目标的外界 [L−η,U+η]。 |
| `source_inner_endpoints_m`、`source_gap_m` | [l+η,u−η] 分别为源最小值的上界和最大值的下界，两数可能逆序。源两端最宽剩余间隙为表间隙加 2η。 |

`t.mae(shifts_es_m, mode="track")` 严格按给定的 [E,2] 位移统一重算各方法。`t.compare_all(baseline=0, mode="track")` 返回各候选对基准的单独敏感性分析。不同方法对的最坏位移可能不同，不得拼成一次共同结果。要比较同一个位移场上的全部方法，请看 `mae_m` 或调用 `mae`。

`t.audit(o)` 对完整结果按记录重建所有分裂和叶包络，绕过优先级选择，并从原表复算见证。不能用这项同代码重放替代独立几何验证。[测试](test_shift.py) 另用直线排列穷举。代码在前后两次运行间须保持相同输入、边顺序和数值实现。
