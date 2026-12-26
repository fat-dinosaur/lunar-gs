# Apollo 11 实景分块与双射线交会

**2011 年两景 RC 在预选的 25 个开发中心都可读出双视图。** [逐块记录](geometry.csv)含 8,725 个几何检查点的分块极值，[50 个原始窗口](windows.csv)均包含完整插值支撑，所有窗内 DN 有效。此结论适用于冻结的 LRRR 小网格、GRAIL 相机和 ±12 m 高度范围。没有做地形拟合、真实同名点匹配、目标值配准或独立测高精度评价。

[批量调用与冻结约定](API.md) · [输入中心](centres.csv) · [读取器](a11_tiles.py) · [几何检查](tile_checks.py) · [数据与代码散列](verification.json)

## 交给实验代码

`open_tiles(local, pids=..., radius_m=...)` 每批核验 16 个内核，装载一次 GRAIL 解和共享内核，不混入另一套常规轨道解。每个 `reader.read(lon_deg, lat_deg)` 重新计算两景中心投影和雅可比，返回 `pair, images, model, diag`。与 [E002 整正](../../05_算法代码/src/lunargs/rectify.py) 共用同一组函数。配对顺序决定整正坐标朝向，不能按景交换图像而保留原相机。

| 量 | 本次约定与用法 |
| --- | --- |
| `model["radius_m"]` | 固定为 LRRR 月心半径 1735472.732069897 m。各块取本中心该半径上的切平面，不能用目标实测半径重置零面。 |
| `grid_to_moon(pair, model, crh)` | 将末轴为列、行、切面上方高度（m）的坐标转成月固 ME 米制三维点。`moon_to_grid` 反变换。两函数只变换坐标，不判可见性。 |
| `native_from_esu(pair, model, diag, esu_m)` | 东、南、上米制坐标转两景 CDR 全幅零基列、行，返回 `(...,2,2)`。越出验证半径、±12 m 或科学画幅即拒绝。使用同一块的三个返回对象。 |
| `diag["radius_m"]` | 地面棱柱和两视图角点射线在高度区间所需的最大水平半径，实测范围 35.071–35.190 m。验证外圈 `validation_radius_m` 均为 36 m。 |
| `diag["sources"][pid]` | 含 `window_sl`（左列、顶行、右列开界、底行开界）、外延支撑半径、I/F 分位数和原生小端有符号 16 位窗的 SHA-256。窗口为行优先。 |

输出 `images` 是各景独立归一化的 64×64 阵列。0.6 m 是格距。各块的切平面和剪切方向不同，跨块应在月固坐标或同一月心方向上比较，不直接拼接局部高度。对固定经纬度求预测半径可用 `rectify.surface_radius` 并保留返回掩膜。不要把逐块强度标准化后的数值当作绝对 I/F。

## 试运行证据

从 [冻结参数](plan.json) 出发，每块 349 点，无随机抽样或按结果删点。两景都使用 [推扫模型](../orbit/pushbroom.py) 和未翻转 CDR。每块内部 40×40 个目标格点在两个高度端点都投进双视图，整正图最小剩余边距 4.389 px。仿射投影对高度线性，端点可限定中间高度的画幅。精确推扫残差只在预定样点上核验。

| [几何字段](geometry.csv) | 所有块中的最大值 | 判读 |
| --- | ---: | --- |
| `affine_px` | 0.037218 px | 原图仿射预测与精确投影的二维距离 |
| `inverse_dz_m` | 0.031744 m | 精确像点送入双景仿射最小二乘的上分量误差 |
| `ray_dz_m` | 0.031755 m | 整正模型给出的像点经精确两射线交会，上分量误差 |
| `ray_gap_m` | 0.003196 m | 上述两射线的最近间距 |
| `closure_gap_m` | 0.00009665 m | 精确投影生成的两射线间距 |
| `closure_3d_m` | 0.00004811 m | 这两射线交会中点与输入三维点的距离 |
| `reproject_px` | 0.00017575 px | 精确交会中点回投差 |
| `pixel_cycle_px` | 0.00017370 px | 原图整数像元投向三个切面后回投差 |

前四项乘以安全系数 1.25 后分别须在 0.1 px 或 0.1 m 内，后四项直接限 0.001 m 或 0.001 px。几何不合格时抛出 `TileRejected`，保留失败分母，不按残差另挑中心。两种交会计算路径共享推扫模型，实测影像只参与覆盖、读窗与整正检查。邻块的读窗可能重叠，25 个中心不能视为独立精度样本。

- 两景各自有 5、10 个窗口超出 [旧条带](../imagery/strips.csv) 范围。程序按行定位完整 IMG，只读已批准的矩形。先核对内嵌头、独立标签和布局，记录每个实读窗的散列。没有为校验而扫描整景。
- 中心 g13 另以 E002 的预计算系数和缓存条带内相同窗口交叉检查。两份 DN 窗均逐字节一致，归一化后每景最大绝对差为 5.96×10⁻⁸。其余中心不沿用 LRRR 的相机系数。
- [分区规则](../../06_实验与结果/protocols/A11_holdout.json) 在投影前检查 128 m 加调用方额外上下文的球面包围框，要求整框严格处于开发区。读取任一景前，两景插值外延窗均须通过行中心和半行边界、列外缘及两端高度的精确射线检查，最大支撑半径实测 50.263 m 以内。128 m 是保守隔离范围，不扩大仿射模型有效域。没有读取测高点或成品地形。
- 对 2011 LC、2013 RC 可复用 `open_tiles` 指定已登记的异轨产品，覆盖、交会和高度敏感性须重新通过检查。本次没有运行这两组，不能从 RC 成功推断 LC 在同一位置有覆盖，也没有校正跨年偏移。不同开发中心可用同一读取器。跨到其他分区须先冻结新实验并单独审查分区权限。当前接口对诊断区、缓冲区、留出区及未分配地带一律拒绝，协议变动会使散列检查失败。

## PowerShell 7 复算

在专题工作树根运行。合并后从项目根执行时，将首行的 `../..` 改为 `local`。需要已有的公开 `orbit` 内核与 `imagery` 下两景 IMG、同名 lbl 和 g13 复核用的原始缓存条带。程序没有网络获取步骤。

```powershell
$cache = (Resolve-Path -LiteralPath '../..').Path
$env:PYTHONPATH = Join-Path $cache 'pkg/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python '04_月球数据/tiles/test_tiles.py' -v
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python '04_月球数据/tiles/verify.py' --local $cache --check
```

[七项测试](test_tiles.py) 用内存构造边界、坏像元、超限和坐标反例。[复算程序](verify.py) 校验冻结输入，完整重跑并逐字节比较两张 CSV 和版本记录。环境、源文件或浮点库变动可能造成严格重放差异。只有 `--write` 会重写本目录三份记录。
