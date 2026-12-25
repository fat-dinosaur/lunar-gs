# E008 双右相机高程求解器

[适配登记](PROTOCOL.md) · [求解接口](solver.py) · [锁定依赖](sources.json) · [开发预测](development_prediction.json) · [开发评分](development_score.json)

本目录提供内存调用接口。单个模拟开发例检查两台右相机、两级竞争峰否决、六个共用支持的表面以及稀疏旁证。没有读入实景影像、激光、其他模拟例或正式结果。正式封存和评分留给上层。

## 调用

在仓库根目录启动全新单线程进程。将 `05_算法代码` 放入 Python 搜索路径。下例中 images 是原方向的 2×400×5064 浮点 I/F，line0 是两个原始图带首行号，lon 和 lat 分别是东经度和月心北纬度。进入相机上下文前 CSPICE 内核池必须为空。

```python
from double_right import ROOT, PIDS, Strip, rt, solve_pair, independent_route

strips = tuple(Strip(data, int(top)) for data, top in zip(images, line0))
with rt.pair(shared=ROOT, solution="grail", timing="pds3", bus="v02") as cams:
    result, maps = solve_pair(cams, lon, lat, strips)
    result = independent_route(cams, lon, lat, strips, result)
if result["status"] == "ok":
    support = maps["common"]
    gs_on_common = maps["gs"][support]
```

- PIDS 固定为 M1113965174RC、M1113986482RC。调用方在构造图带前检查产品顺序。零基像元中心，保留全部列，左偏移必须为 0。科学列 24 至 5023。未观测用 NaN 表示。代码把边缘非科学列及非有限值在卷积前掩去。原始第二图的测量行等于名义投影行加 bias_px。
- `result` 保留 guarded 的 status、modes 和 chosen，满足前级条件才有 raw_challengers、refined_challengers 和 competitor_gap。另列 distinct_challengers 供审计，同组保留得分最高者，绝不改变原否决。只有 status 为 ok 才可使用 maps。即使搜索已找到主峰，局部阶段失败仍只返回空 maps。不要将失败填零。
- `maps` 含 plane、stereo、prior、gs、inverse、joint，均为相对 MOON_ME_DE421 参考球半径 1737400 m 的径向高度，单位米。129×129，中心 (64,64)，列向东、行向南。fixed 是立体初始有效且通过初始投影支持检查的区域。common 依照原版将立体有效、四种更新 usable 与五个 inside 掩膜取交。对应计数在 `result["counts"]`。全部更新保持缺测与 ±2.5 m 信赖区。定向掩膜能发现离开网格和双线性单元反转，不能证明无遮挡。
- `sparse_witness(cams,lon,lat,strips,bounds,chosen=None)` 独立调用 [双右稀疏方法](../../04_月球数据/lunokhod_sparse/lunokhod_sparse.py)。`station_bounds(lon,lat)` 严格匹配公开几何表中的唯一站点并取稳定的 windows_64_m。无对应窗返回空列表，由稀疏端拒判。也可显式传入由独立几何计算的区间。稀疏计算仅在估计后核查区间，主路完全不读取该窗。
- `independent_route` 把结果附到 `result["sparse"]`。status、height_m、bias_px、support、comparison 与原旁证键一致，另保留 row_bias_px、diagnostics，成功时含 plane_fit 和 strip_xy。主峰与稀疏估计相差 >30 m 或 >1.5 行记 conflict，无有效比较记 unavailable。旁证永远不能改变主路判决。

## 何处改变，何处保留

[依赖绑定](bindings.py)对 3af72a8 的 25 个文件按 LF 归一化校验。运行时读取锁定源码中的指定函数和类，通过独立命名空间绑定，不导入裸名 runtime 或旧站点表，不改写已有模块的 PIDS。使用 [双右相机](../../04_月球数据/lunokhod_orbit/runtime.py)的 pair、build 和原 Grid、Lines。查表半宽至少 245 行，并覆盖条带及完整行差假设，不为越界像点夹取边界值。该独立工作树在尚无依赖源码时按既定目录层级解析主仓，合并后直接用当前仓库。

- [原版两级否决](../external/guarded.py)和粗、精查函数原样绑定。先搜索完整 ±11000 m 与 ±36 行，第一层须有可比次峰，若灰度解也有支持则比较两种主峰。第二层在 120 m/12 行抑制前重取三项局部最大值，精查后排除与主解相距不超过 20 m 且不超过 3 行的重复解。没有异峰就拒判，异峰差须 ≥.075。
- [局部计算](../wide_stereo/dense.py)在函数定义时绑定 129 节点与 1.5 m 网距，仍覆盖 ±96 m。梯度单位是 m/m。高度序列仍为 ±80 m、2 m 一步。保留 9/17 节点窗口和 8 节点扩边，故小窗和大窗的地面半宽分别是 6 m、12 m。平面支撑半径仍为 90 m。强度阈值、局部竞争峰和缺测策略不变。更新及定向检查显式使用 1.5 m，四次优化 CPU 各 40 步。
- 绑定的完整主算法和选项见 [登记](PROTOCOL.md)。[数值检查](diagnostics.py)另将斜面坐标一阶移动与物理重投影比较。它只输出诊断，不再筛点。

## 唯一开发例

0edfc36 登记，440d6c1 冻结，7a2c541 先提交预测及 32 个数组的类型、形状和内容摘要。随后逐项重算比对通过，才读取该开发例的真值。[评分器](dev_score.py)每次先验证已提交预测。六项解析测试、独立的命名空间占用与全缺测检查、预测及评分重算均通过。

在全部 1377×25 个粗假设中，两种代价都仅有 21425 个获得完整有效支持，涉及 857 个高度级。实际首末有效高度 −9632 与 +4064 m 是视场与图带范围造成的结果。两台相机 54 次直接求根检查均与快速投影同域，最大坐标差 .000061 px。五张非平面表面在共同域上的一阶移动相对物理投影最大差 .000033 px。这些是同一几何模型的内部数值检查。

主峰高程与行差误差为 −.82531 m、+.00654 行，稀疏旁证为 −.80035 m、−.00134 行，支持点 8 个。stereo 有效 16129 点，fixed 和 common 均 15494 点。第一遍单线程主路约 13.6 秒，稀疏约 10.2 秒。以下误差均按预测减真值，在同一 common 上计算，单位米。

| 表面 | 带符号均值 | 绝对均值 | 均方根 | 绝对误差 P95 |
|---|---:|---:|---:|---:|
| plane | +.01259 | .53981 | .75345 | 1.39871 |
| stereo | −.00952 | .17082 | .21925 | .43101 |
| prior | −.01007 | .15241 | .19432 | .38388 |
| gs | −.00445 | .17028 | .21541 | .42101 |
| inverse | −.00509 | .17334 | .21863 | .42499 |
| joint | −.00476 | .17176 | .21679 | .42169 |

该例仅先验更新的绝对均值最低。不能据一个开发例推断跨区性能或高斯法优势。

## 本地复算

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$conda='D:\conda\miniconda3\Scripts\conda.exe'
$dir='05_算法代码/double_right'
& $conda run --no-capture-output -n py312 python -B -m pytest -q -p no:cacheprovider "$dir/test_solver.py"
& $conda run --no-capture-output -n py312 python -B "$dir/check_camera.py"
& $conda run --no-capture-output -n py312 python -B "$dir/dev_case.py" --verify
& $conda run --no-capture-output -n py312 python -B "$dir/dev_score.py" --verify
```
