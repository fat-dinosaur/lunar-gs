# TR01　E007 三过境评分端的敏感性接口

**只在评分端调用** [track_sensitivity.py](track_sensitivity.py) 的 `sensitivity(records)`。返回普通字典，可用 `json.dumps(result, allow_nan=False)`。函数不读外部数据，不保存文件，不返回逐点预测、标签或位置。输入预测与资格必须预先冻结。仅作描述和敏感性检查，不能用此函数选择候选、反校准或调整预测。

原[预登记](plan.md) `9155956`。总控后加的[边资格登记](amendment.md) `dd4f8f5` 优先。本目录未使用真实影像、测高或预测输出。只验证合成阵列和指定公开位置上的人工高度。

## 1　调用

在本目录下可直接执行以下示例。调用方也可用 `importlib.util.spec_from_file_location` 按绝对路径导入单一入口，无需额外加入其他专题的模块搜索路径。

~~~python
import json
from track_sensitivity import sensitivity
from demo import example

result = sensitivity(example())  # 只生成演示记录
main = result["comparisons"]["inverse"]
points = main["point"]["equal_pass"]
edges = main["edge"]["by_day"]["20080312"]
shape = main["chord_6km"]["equal_pass"]
if points["status"] == "ok":
    print(points["gap_m"], points["quantization_m"]["0.5"], points["affine_m"]["20,5"])
text = json.dumps(result, ensure_ascii=False, allow_nan=False)
~~~

输入为 154 个字典组成的列表。每轨在原始顺序中连续成块，行号严格递增。三日为 20080312、20080629、20080326，各 53、53、48 个槽位。允许日期块顺序不同。程序按已登记的自然顺序计算邻差，不按数值排序。调用方负责核实每行的登记身份，评分器不查外部位置表。

|字段|含义|
|---|---|
|`day`、`row`|日期字符串 YYYYMMDD，兼容 YYYY-MM-DD。行号为整数|
|`lat`、`lon`|有限经纬度，单位度|
|`reference`、`gs`、`inverse`、`stereo`、`prior`、`joint`|各列为 m，有限数值或 `None`。拒绝 NaN、无穷大、布尔值和缺字段|
|`edge_ok`|必填布尔，指向同轨**下一原始点**。时距、角距、状态资格由上游在比较前决定。每轨末行须为 `False`|

**不能删点重连。** 对某个对照，令 $v_i$ 表示该点的参考、gs 和此对照三者均有效。绝对 MAE 及其敏感性只用 $v_i$。名义、QP01、SN01 的邻差统一采用

$$
e_i=\mathrm{edge\_ok}_i\ \land\ (\mathrm{row}_{i+1}=\mathrm{row}_i+1)\ \land\ v_i\ \land\ v_{i+1}
$$

并严格限同日。缺一端即断开，不跨日、不跨缺口。计算后一高度减前一高度，单位 m，不除边长。**CT01 的弦独立于 `edge_ok`**，只检查预定的三点是否均有效，再检查整轨覆盖。某个次对照缺失不改变主对照支撑。

## 2　统计口径

`comparisons` 的键为 `inverse`（主）、`stereo`、`prior`、`joint`。每项含 `point` 与 `edge`，主对照另有 `chord_6km`。每个指标含 `by_day` 和 `equal_pass`。三日先各自平均，再各占 1/3。`n` 和 `total` 仍按项数相加，不用于跨轨加权。差值均为**对照损失减 gs 损失**，正值利于 gs。

- `status="ok"` 才有分数。`n` 是共同有效项数，`total` 是原登记点槽数、原始邻边槽数或几何可用弦数。邻差另给 `eligible`，即满足上游资格和行号连续的边数，尚未检查三列值。点和边的 `gs_mae_m`、`control_mae_m`、`gap_m` 均以 m 计。
- `quantization_m` 以 `"0.5"`、`"1"` 为键，值为 `[下界, 上界]`。QP01 的每点标签扰动分别在 ±0.5 m、±1 m 内，比较双方共享同一扰动，相邻边也共享端点。每项按原始掩膜独立求配对差的可达区间。仅是假设情景，未推断实际量化器。
- 只有主对照的点、边含 `affine_m`。键 `"5,1"`、`"5,5"`、`"20,1"`、`"20,5"` 依次表示零位上限与漂移半幅上限，均为 m。每轨按半径 1737.4 km 的球面累计原始弧长 $d_i$，固定 $x_i=2d_i/d_{\rm end}-1$，加性参考偏差为 $c+s x_i$。例如 `"20,5"` 在每轨分别允许 $|c|\le20$ m、$|s|\le5$ m，首尾因漂移最多相差 10 m。两方法共享这条线，不在删点后重新归一化。SN01 在同一矩形内联合求极值。邻差完全消去常量，故复用相同半幅的结果。量化与仿射为分列情景，没有把两种界相加。
- QP01 和 SN01 对相同的十进制数值做有理运算，逐轨核对两者与直接求得的名义差、项数相符。沿轨坐标先由双精度球面距离算出。跨日均值先按分数求，再把边界向外舍入到双精度。上下端在不同指标之间不必由同一组改正实现。
- `chord_6km` 按 CT01 的北坐标规则，以 $1737.4\cdot\Delta\mathrm{lat}$（弧度换 km）在完整位置集找两端，半跨 6 km、容差 0.9 km。弦高为端点线性内插减中心。要求每轨至少 8 条、至少保留原弦 75%、中心覆盖不少于 12 km。`gs_mse_m2`、`control_mse_m2`、`gap_m2` 为弦高残差均方和配对均方差值，单位 m²。`gs_rmse_m`、`control_rmse_m` 为对应均方开方，单位 m。这里仅调用 CT01 的弦设计，不估计横移或高阶漂移。对北坐标的线性偏差严格抵消，不能直接推广到非直线轨迹的累计弧长。
- 任何指标缺一整轨时，`equal_pass.status="missing"`，附 `reason` 和 `missing_days`，不删日重算。该日无可用点或边、CT01 覆盖不足时返回对应原因。若整轨记录未提供，也会标 `absent_pass`，无几何时该轨弦分母记 0。部分缺行会抛错，须用原位置与 `None` 占位。弧长为零的输入不能定义沿轨漂移，直接拒绝。

## 3　复算和依赖

入口按主仓 `01_基础知识/` 的文件路径加载 `quantized_paths/paired.py`、`shift_nuisance/shift.py`、`cross_track/geometry.py` 与 `cross_track/score.py`，已在主仓 `538a4fc` 上核验。源码在统一换行后校验 SHA-256，版本改变会显式报错。仅 CT01 的局部导入器将 `geometry` 指向已校验对象，不修改进程级 `sys.path`、`sys.modules` 或内置导入函数。无动态安装。工作树位于主仓 `local/worktrees/10` 时自动找到主仓，合并后也可在主仓直接调用。

PowerShell 7，在本目录使用现有 conda `py312`。测试只用人工数组，演示只取主仓 Git 对象 `de4c065:04_月球数据/lalt_orbit/track_windows.csv` 的日期、行号和经纬度，所有高度和边资格由 [demo.py](demo.py) 人造。

~~~powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
foreach ($file in @('test_track_sensitivity.py', 'demo.py')) {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 python -B $file
    if ($LASTEXITCODE -ne 0) { throw "TR01 failed in $file" }
}
~~~

[6 项集成测试](test_track_sensitivity.py) 通过。测试包括原始序列不变、同名模块预占、共享端点、整轨缺失、不重连、禁用全部边时绝对点及弦不变、等轨方向和严格 JSON。初次测试要求两个理论等长边在球面计算后逐位相等，差约 $3\times10^{-14}$ m。已改为两组都独立对照解析步长至小数点后 11 位，另核验改变被断开的点不会改变有效邻差。未改评分阈值。

**演示自检**　人工边资格每 17 行按固定位置断边，三轨共 154 点，151 个边槽内有 142 条合格边，几何弦 43、43、35 条。主对照等轨平均的人工点差约 0.195505 m，邻差约 0.038902 m，弦高均方差值约 0.040239 m²。完整评分一次约 3.72 s，连续两次字典相等，默认 JSON 约 12 kB。6 项测试一次约 7.48 s，均不计 conda 启动。这些数字仅用于接口回归，不是实际地形或预测表现。
