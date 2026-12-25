# 给 sparse 的公开几何接口

Git 分支 `topic/12-tiles`，文件 `04_月球数据/next_orbit/station_windows.csv` 及同级 `support.py`。只读取已提交的两份公开几何文件即可。读取器只用 Python 标准库，不加载相机，不需要任何缓存。表按 E014 原始 436 窗顺序，主键 `site` 对应位置表 `window`，轨号 `orbit`。经度向东、纬度向北，径向米相对 1,737,400 m。读入后验算六字段顺序散列、计数、区间包含关系、零高状态与掩膜。

```python
from next_orbit.support import read_windows, supported_nodes, node_runs

windows = read_windows()                 # 也可传文本流或 CSV 路径
for key, w in windows.items():
    center_intervals = w.windows_64_m    # 仅中心，可能有多段或为空
    center_nodes = supported_nodes(w, box=False)
    if w.interpolated != "checked":
        continue                         # 下游须将该窗记为未核，保留原分母
    box_nodes = supported_nodes(w)        # 中心与四角共同通过的离散高度
    box_runs = node_runs(w)               # 同一串连续 250 m 节点的首尾
```

- `windows_64_m` 为 JSON 数组。每对数字是双景中心通过的高度段两端，切换只在相邻 250 m 异号节点之间二分到 0.1 m，保留通过一侧。`stable_64` 为 500 m 子网格与 250 m 网格得到的段数及端点是否在 0.1 m 内一致。即使一致也可能漏掉小于步长的空洞或孤立支持段。不得据此把整段视为已验证。
- `center_mask_64` 与 `box_mask_64` 是 **89 位文本**，左到右为 −11000、−10750、…、+11000 m，字符 1 表示该层通过。不要按数字导入，不得吞掉前导零。后一列要求在同一高度上，中心和东南各 ±87 m 的四个球面指数映射角点在两景都通过。网格是固定检查，不代表整块连续域。空字符串代表未核，`supported_nodes` 默认抛错。89 个零代表已检但无通过节点。
- 科学列和行用原生零基坐标，支持域分别为 [23.5, 5023.5) 与 [−0.5, 52223.5)。正边距要求距四边严格大于 64 px。`center_zero_64`、`box_zero_64` 对应零高，`center_n_64`、`box_n_64` 是通过的节点数。后缀 0 的同名字段采用无收缩半开域。`ok1`、`ok2` 只描述零高中心在相应相机内。
- 这些是名义光线检查，无地形、遮挡、亮度、影像质量、测高或姿轨真值。插值误差是已查点的经验值。临界层及自定义步长应逐点重新投影。不得丢弃失败窗、重排、重选位置或据此授权任何盲测数据访问。
