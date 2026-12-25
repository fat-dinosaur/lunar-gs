# 影像粗定位 · 冻结的输入和接口

当前运行版本为 [v2](README.md)，沿用 v1 的块和搜索判据，另应用冻结的开发区相对行偏移。

只依赖原生 NAC CDR 与 GRAIL 推扫相机。按 [计划](plan.json) 顺序仅验证开发区。中心取规则经纬度，依据条带名义范围覆盖两侧相机和边缘失败情况。无地物锚点、初始地形、测高、已有配准量或质量表。所有格和失败都进入分母。

```python
import sys
from pathlib import Path
sys.path.insert(0, "04_月球数据/coarse")
from a11_coarse import open_coarse

# 专题工作树下的路径。合并后分别传 Path("local") 和 Path(".")
with open_coarse(Path("../.."), policy_root=Path("../../..")) as reader:
    result = reader.block(23.414, 0.655, camera="LC", side_m=80)
    for cell in result["cells"]:
        print(cell["lon_deg"], cell["lat_deg"], cell["status"])
        if cell["status"] == "ok":
            pair, images, model = cell["pair"], cell["images"], cell["model"]
            print(cell["height_m"], model["radius_m"], images.shape)
```

- `reader.block(lon_deg, lat_deg, *, camera, side_m, context_m=0)` 输入 DE421 ME 东经、月心北纬（度），20–200 m 正方形，2011 年固定轨序双 LC 或双 RC。每轴均分为 ceil(边长/40 m) 格，按南向行、东向列返回。每格估计中心半径。无效格无高度，不填洞。大块输出为带掩膜的粗表面采样，不能将一个零面外推到整块。
- `status` 为 `ok`、`partial`、`no_confident_cells` 或明确拒绝原因。块级拒绝不读无关数据。每个成功格含相对 1737400 m 的 `height_m`、以该半径为切面原点的 `model`（含两景中心行位姿）、E002 约定的 `pair` 和 `images[2,64,64]`，0.6 m 格距。后续局部拟合限 ±12 m，须使用各自原点与剪切基，独立复核拟合覆盖。
- 从 −1900 m 开始，全范围 [−2100, −1700] m，预检整块另加 32 m 读窗外延，原图再加 4 px。两景整个窗口按两端半径反投后再加定位余量和额外 `context_m`。缺一景、越界或覆盖不完整即拒绝，不缩区、不混用左右相机。默认只允许 fit。未来由总控以独立冻结清单指定单个保留角色，西带限双左，定位余量至少 50 m，南带至少 10 m。当前不对保留区做任何读图或投影。
- 匹配在每格中心周围 ±9.6 m 的 33×33 地面样本上做零均值归一化相关。三层按 [半搜索宽度 m、步长 m、图像高斯标准差 px] 给出，保持最多三个相隔至少 8 m 的候选峰。逐行几何须与精确推扫投影交叉核验。最终两景纹理变异系数、相关系数及相隔至少 8 m 的次峰差需同时过线。落在边界、细搜被截断、无足够 ±12 m 支撑、退化纹理、多解或几何失败时返回原因。所有阈值均为预设工程筛查，未用目标真值调参。

## 输出和单位

`result["n_axis"]` 为方阵边长，`n_ok` 为有效格数。`windows` 列出全幅原图半开窗口、含余量的地理范围及已读窗口的散列。先看块状态。分区预检失败时格列表可以为空，仍按 `n_axis**2` 计缺失。数据身份、内核或策略不符直接终止，禁止带病继续。

- 只有 `cell["status"] == "ok"` 才输出 `height_m` 和局部影像。每格的 `row, col` 是块内粗网格零基索引。`zncc, margin, min_cv` 为相关系数、次峰差和两景中较小的纹理变异系数。`candidate_m` 仅供诊断。不得从候选恢复拒绝格。
- `model["origin_m"]` 是月固米制原点，`model["axes"]` 的列依次为东、南、上。整正格 `(c,r,h)` 在 ME 系对应 `origin_m + axes @ pair.ground([(c-31.5)*.6,(r-31.5)*.6,h])`。局部切面高度 h 不等于相对参考球的高程。
- `pair.b` 是全幅实际 CDR 像点，已含 v2 行偏移。`model["poses"][i]` 的 `line` 是观测行，`sensor_line = line - line_offset_px` 才能交给原始推扫模型求行时和位姿。原始模型的 `project` 返回行再加一次偏移才是 CDR 坐标。直接使用返回的 `pair` 和 `images` 时不要再加。

## 未来独立前向调用的约束

本次仅运行 fit。总控后续如另行授权保留区重建，可向 `open_coarse` 传单个 `role`、`seal`（预先封存的 JSON 路径）和 `seal_sha256`（该文件原字节的 SHA-256）。清单恰含 `role`、`bundle_sha256`、`blocks`。实现散列由 `a11_coarse.bundle_sha256()` 返回，并应与 [版本记录](verification.json) 相同。`blocks` 是有序列表，每行依次为相机侧、东经、北纬、边长 m、额外上下文 m。清单不含任何测高字段、目标质量或原图同名点。块必须按序且完整调用，读不到也要保留失败。

角色仅可单独选择 `west_lalt`（双左、50 m）或 `south_lola`（双左或双右、10 m），不能复用开发批次。清单锁定是复算机制，独立授权、清单来源审查及预测文件封存由总控负责。不要通过开发脚本切换测试角色。
