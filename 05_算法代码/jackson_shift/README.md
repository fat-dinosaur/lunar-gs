# E014　同轨共同水平偏移压力

[事前选择](PLAN.md) · [计分](score.py) · [连续界](bounds.py) · [读入](inputs.py) · [人工结果](synthetic.json)

本模块实现 [E014 协议](../../06_实验与结果/protocols/E014_实施.md) 预定的两档水平压力。使用十法 `common` 的 D5 均匀盘、同帧、原权，统一截断 5 m。原表没有 `common6` 的平移读数，故第一项是 prior 对 gs 在十法域的压力诊断，**不能替代正式的 common6 主判据**。没有用实景、测高、真实预测、盲门控或私人输入做测试。

## 调用

```python
from pathlib import Path
from jackson_shift import shift_summary  # 将 05_算法代码 加到 Python 搜索路径

report = shift_summary(Path(package), rows, refs)
d = report["radii"]["6"]["orbit_disk"]
lower, upper = d["service_outer_m"]
before = report["nominal"]["gain_m"][0]
minimum = d["service_nodes"]["min"]
codes = minimum["index"][0]               # 第一项比较，顺序同 report["orbits"]
moves_es = [(.75*(k%17-8), .75*(k//17-8)) for k in codes]
```

- `package` 为预测作业根，只读 `out/NNN/pressure.npz`。直接传 `out` 或 `NNN` 的压力根也可。优先使用给定目录的 `out` 子目录。不得传 `sealed`。不导入相机、预测器、原始数据模块或评分器，不读 maps、影像、清单和外部位置表。无网络、无写入。部署只需本包的 `__init__.py`、`inputs.py`、`bounds.py`、`score.py`，标准库及 NumPy。
- `rows` 是 [contract.read_seal](../jackson_image/contract.py) 第二项，列表中每条是回执字典，`binding.position` 给窗序和轨号，`spots[].key` 为 local_id，`same_edges[]` 用 `key_a,key_b,inv_weight`。`refs` 必须覆盖全部键，值只能是整数相对毫米或 None，先整数相减再换米。调用者先独立签收作业、位置、原边权、发布承诺与相对量。本包校验所需绑定、尺寸、全量身份计数、同帧方向、分数权、文件及逐数组 SHA-256、类型、NaN、盘支持、零位一致性和单斑界，无法独立证明传入的回执和参考确实来自已签收来源。错误直接拒绝，不跳窗、不补值。
- `report` 是可直接编码的普通字典。按 UTF-8、两格缩进、禁止非有限数、末尾换行自检小于 90,000 字节。输出不含单斑参考、单边残差、逐站预测或求解中间表。

## 目标与支持

原定 4,202 条边按 b 减 a，\(w_e=1/\mathrm{inv\_weight}\)，每轨恰为 1/16。参考 \(y_e=(q_b-q_a)/1000\) m。方法 m 在同一位移 t 的残差为 \(r_{em}=h_{bm}(t)-h_{am}(t)-y_e\)。记 \(c(x)=\min(|x|,5)\)。有参考且两端同位完整时服务损失为 c，否则两法同付 5 m。收益为对照服务损失减候选服务损失，正值有利候选。任何子集都保留原权。零位锚定回执，不用极值更新名义分数。

`methods` 是十法顺序。`contrasts` 给七个有序方法对，先 prior−gs，再依次是 prior、p_direct、p_inverse、gs、traditional、stereo 各减 p_gs。`nominal` 给十法服务风险 `risk_m`、七个 `gain_m`、名义可评原权 `coverage` 及真实未观测损失的 `latent_outer_m`。所有上下界数组第一行是下界、第二行是上界，列按比较顺序。名义潜在量按 ±5 × 未提供服务原权外扩，截在 [−5,5]。

`radii["3"]` 和 `radii["6"]` 独立报告。`weight_fields` 对应 `support_counts, weights, weight_exact, track_weights` 的列，依次是边数、原权、分数原权、逐轨原权矩阵。下列集合有交叠，不可相加。

| 字段 | 端点条件 |
|---|---|
| all、reference | 全边、双端参考存在 |
| common6、common、lost_6_to_10 | 名义六法盘、十法盘、由六到十损失的盘支持，均未要求参考 |
| nominal | 十法名义双盘且有参考 |
| circle、circle_reference | 两端连续圆域完整、再要求参考 |
| box、core | 两端扫掠方框有界、再要求参考。core 是固定可证子集 |
| lost_nominal_to_core | 名义可评却不入 core |
| missing_reference | 至少一个参考缺失，所有位移下服务净贡献为零 |
| uncertified_service | 有参考但无双端方框，排除共同域整窗为空的必拒绝窗 |

`nominal_core_m` 和 `nominal_excluded_m` 原权相加等于名义收益。`interpolation_m`、`numerical_m` 是 core 上两端两法累计余量，后者包含回执与中心节点的小差异。即便圆内节点全部通过，或 `circle_full` 通过，若缺 `box_full` 对应梯度界，仍不能将其作为连续可证盘。

## 连续证书

`orbit_disk` 允许各轨独立选择半径内的一个东南向量。同轨所有帧、窗、斑、边及十个方法都用该向量。`single_disk` 更严格，16 轨共用一个向量。局部坐标按列东行南解释。同一个数值向量在每站局部坐标中施加，不建模轨迹曲率、旋转、通道偏置或逐斑误差。

在压力节点表上按西北到东南对角线三角剖分。依 [单斑 P1 来源界](../../04_月球数据/beam_shift/README.md)，同一位移先对带符号高差插值，再求截断损失。不能直接插值已截断绝对误差。设 I 为顶点重心插值，顶点残差范围 [l,h]，对折点 q 定义

\[
B_q=\frac{(h-q)_+(q-l)_+}{(h-q)_++(q-l)_+},\qquad 0/0:=0.
\]

凸函数正部的割线与折线在 q 处差最大，故 \(0\le I(r-q)_+-(Ir-q)_+\le B_q\)。由
\(c(r)=|r|-(r-5)_+-(-r-5)_+\)，有

\[
-N_r\le Ic(r)-c(Ir)\le P_r,\quad N_r=B_{-5}+B_5,\quad P_r=2B_0 .
\]

同边两法残差 a、b，顶点收益的插值为 F。真实表收益下偏至多 \(P_a+N_b\)，上偏至多 \(N_a+P_b\)。c 是偶函数且 1-Lipschitz。令 \(d=\min(\max_k|a_k-b_k|,\max_k|a_k+b_k|)\)，则三角形中表收益及 F 的绝对值都不超过 d。两侧偏差还可各截在 2d。两法相等或相反时，表内这项缺口为零。源面相对表的盘均值误差由每端每法的插值界、数值界和中心一致性差相加，记为 η。两侧再各外扩 η，另与逐边 \(\pm\min(5,d+\eta)\) 的原权和求交。

每轨对同一三角形的 F 和上述误差先分别原权求和。仿射和 \(F(t)=g^\top t+b\) 在三角形与半径 R 圆盘交集中的值同时受顶点范围与 \([b-R\|g\|,b+R\|g\|]\) 约束。保留所有与闭圆相交的网格单元及其两个三角形。多保留空交三角形至多放宽结果。先对各轨分别取外界再相加，依据是各轨可行域构成直积，无需统计独立。全轨同移时先合并各轨的三角形项，再取外界并与直积界求交。各项比较分别求界，不代表七项极值同时可达。

- `core_outer_m` 是已证子集真实盘收益外界。`service_outer_m` 另扩 ±5 × uncertified_service，未交付参考的服务贡献恒零。整窗共同域为空时也恒零。`latent_outer_m` 另从 core 扩 ±5 × (1−core 原权)，给缺失真实潜在损失最坏界。空批服务为零，潜在量仍允许 [−5,5]。不报告重新归一化的子集 MAE。
- 表内证明使用实数运算。实现采用双精度，逐轨加 \(10^{-10}(1+\max(|h|,|y|))\) m 乘轨权的计算余量，汇总为 `roundoff_m`。未做逐指令向外舍入。界依赖上游 P1 插值余量和数值保护可靠，不能涵盖地形预测误差、传感器系统误差或参考偏差。

## 有限见证和反例

闭圆分别有 49、197 个格点。`service_nodes` 用每个节点实际双端支持与参考，容许名义失效边在平移后有交付。`core_nodes` 固定只看可证集合。两者均按原权，零位优先，其他并列按南行东列排序。`min/max` 内含七项 `gain_m`、见证可评原权 `weight`、位移 `index[比较][轨]`。全轨同移时后一维长度为 1。编码是完整 17×17 表的行优先零基下标，中心为 144。两个极端和不同方法对通常需要不同的位移，禁止重计为正式成绩。

`service_node_reversal` 与 `core_node_reversal` 分别对照自身名义值，双方都越过浮点余量且异号才为真。前者只说明交付表格点上可反向。`service_reversal_via_core` 更严格，在 core 的见证加上数值余量及未证服务部分最坏反向贡献后，仍可相对全体名义服务收益反号。节点处无插值截断。`service_extremum_gaps_m` 为用这些见证包围服务最小、最大值时各侧的剩余宽度上界。`service_weight_range_nodes` 给真实节点可评权重范围，`max_lost_weight_nodes, max_recovered_weight_nodes` 分别汇总相对零位的最大丢失和恢复，取值位置可以不同。没有反转见证不等于证明连续域不反转。

1. 两端高度误差都随东移按 0.2 m/m 线性变动，端间差始终 0.15 m。若允许两斑独立移动 0 与 0.75 m，可虚构零高差并翻转相对 0.10 m 的比较。同轨共移做不到。两条等权边的净收益为 \(0.2\pm0.2x\) 且 \(|x|\le3\) 时，共移恒 0.2 m，独立移动允许 [−0.4,0.8] m。
2. 令 \(d=x-0.21,\ a=5+d,\ b=2.2+0.5d\)。半径 3 m 内 \(c(a)-c(b)=2.8-0.5|d|\)。真最大值为 2.8 m，0.75 m 节点至多 2.695 m。只查零点而遗漏 ±5 折点会产生错误的连续上界。

## 人工测试与耗时

`synthetic.py` 自造 436 窗、1,015 帧、3,148 斑、4,202 边。只有形状、轨号标签和权重规则沿用协议。帧号、边、站名、参考、平面及支持全为构造，不能代表任何实际区域。随机种子 14012。下表为一次单线程 py312 实测，含校验、读表、计算与内部 JSON 大小检查，排除人工造包和进程启动。每档只列第一项比较在 6 m 轨内共享位移下的结果，单位 m。

| 人工批 | 名义原权 → core | 名义净收益 | 节点最小、最大 | 连续服务外界，向外取整 | 秒 | 输出字节 |
|---|---|---:|---|---|---:|---:|
| 全支持 | 1 → 1 | 0.20214 | −2.59947，0.48287 | [−2.809,0.702] | 2.452 | 56,816 |
| 混合 | 0.83576 → 0.73095 | 0.16842 | −2.27179，0.44310 | [−2.982,1.441] | 2.308 | 64,349 |
| 空域 | 0 → 0 | 0 | 0，0 | [0,0] | 1.264 | 49,715 |

混合例中，3 m 节点没有丢失名义可评边，6 m 最大丢失约 0.06137 原权。初次测试误将人工条件 south ≥ −3 的等号当作不通过，修正了测试断言，输入、计分和判据未改。另有 9,600 个人工连续位置及随机端点余量检查，逐边独立回放节点收益与权重，验证异常拒绝和全缺参考。复算比较本机完整输出摘要，跨平台浮点末位或版本变化可能改变散列。

在工作树根运行，临时人工包只在本目录创建和清理。

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = '1'
$env:PYTHONPATH = (Join-Path (Get-Location) '05_算法代码')
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run --no-capture-output -n py312 python -B -m jackson_shift.test_shift
& $conda run --no-capture-output -n py312 python -B -m jackson_shift.synthetic
```
