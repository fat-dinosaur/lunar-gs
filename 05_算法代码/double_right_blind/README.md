# E008 双右人工场景的预测封包和准入

[预案](PROTOCOL.md) 在 f8104fb 冻结，[正式命令](predict.py) 与 [评分](score.py) 在 622ddad 冻结。只在已开放的人工开发例 1 验证。没有生成、运行或查看五例测试，也没有使用实际影像、激光高度或量程。测试顺序、内容、摘要的独立保管和真值放行由总控管理。

## 要判定的事

**五例固定顺序，至少四例合格且危险误接纳为零。** 一例必须同时有通过双重否决及局部求解的宽域主峰，首峰高程误差绝对值 ≤20 m、次景行偏误差绝对值 ≤1 行，共同域覆盖至少 13,313 / 16,641 格，中心和本站所有同帧光斑满足严格 5 m 直径圆盘名义支持。任一已接受的主峰误差绝对值 >40 m 或 >4 行即危险，即使后续平面估计失败。恰为 40 m 或 4 行只构成普通不合格。完全拒判保留分母。开发模式只报告单例是否符合条件，`proceed` 固定为空。

程序顺序执行 [双右求解器](../double_right/README.md) 的 `solve_pair` 和 `independent_route`。第一幅为 M1113965174RC，第二幅为 M1113986482RC，固定 ES04、GRAIL、PDS3、v02。宽域高度 ±11,000 m，行偏为次景观测行减名义行。高程为半径 1,737,400 m 参考球上的径向米。额外稀疏解只作旁证。六路顺序为 `plane, stereo, prior, gs, inverse, joint`，两套域下全部列出。任何一路的中心值、表面 MAE 或差分成绩都不用于替换首峰、切换方法、改动窗口或挑选四例。

## 正式交接

工作目录为仓库根，使用 PowerShell 7、`py312`、单 CPU 线程。依赖上游只读公开代码、水平几何和已备相机内核。[依赖摘要](dependencies.json) 固定 14 项，[求解器依赖](../double_right/sources.json) 再固定 25 项。源文件按 LF 核对，所有运行工件按原始字节核对。运行工件放在忽略目录，以下路径仅为总控获准后使用的示例。`images`、`package`、`truth`、`report` 四个目录相互独立，摘要文件放在这些目录外。

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$job = '05_算法代码/double_right_blind'
$run = 'local/e008_batch'
$images = Join-Path $run 'images'
$package = Join-Path $run 'package'
$commitment = Join-Path $run 'independent.sha256'
$truth = Join-Path $run 'truth'
$report = Join-Path $run 'report'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
```

1. 匿名输入目录下恰有 `1` 至 `5` 五个子目录，每个只放 `image.npz`，不附带站名、配置、真值、辅助表或链接。`if_image` 是浮点 `(2,400,5064)`，允许 NaN 缺测，保持原生列序，科学列为 `[24,5024)`。`line0` 为两个从零起算的整数首行，`pid` 为两个有序 Unicode 产品号，`lon_E,lat_N` 为有限标量，按 10⁻⁹ 度唯一匹配已授权水平中心。图带能比较的高度层受实际成像支持限制。预测前记录两景科学列有限占比、亮度 5/50/95 分位数和行列相邻有效灰度绝对差中位数，供对照开发条件，不用于调参。
2. 在任何真值交付之前仅运行预测。退出码必须为 0。回执和图件写完、相机上下文关闭、依赖复核通过后才写总清单。已有输出不覆盖。把最后一行与清单文件字节交叉核对，将摘要单独保管并登记时间、操作角色和代码提交。不要等看过真值后再从包内补算摘要。

```powershell
if (Test-Path -LiteralPath $commitment) { throw '摘要已存在' }
$output = & $conda run --no-capture-output -n py312 python -B "$job/predict.py" test --images $images --out $package
if ($LASTEXITCODE -ne 0) { throw '预测未完成' }
$pin = @($output)[-1]
$actual = (Get-FileHash -LiteralPath (Join-Path $package 'prediction.json') -Algorithm SHA256).Hash.ToLowerInvariant()
if ($pin -cne $actual) { throw '清单摘要不匹配' }
New-Item -ItemType File -Path $commitment -Value $pin -ErrorAction Stop
```

3. 摘要由独立保管者确认后才放行 `truth`。结构同上，每目录只含 `truth.npz`。其中 `lon_E,lat_N` 与对应影像标量完全一致，`spacing_m=1.5`，`row_bias_px` 有限，`height_m` 为完整有限浮点 `129×129`，东向列增、南向行增，中心在 `[64,64]`。外部承诺文件为 `.sha256` 或 `.txt`，仅一行 64 个 ASCII 小写十六进制字符，可有一个 LF 或 CRLF，无 BOM。

```powershell
& $conda run --no-capture-output -n py312 python -B "$job/score.py" test --package $package --commitment $commitment --truth $truth --out $report
if ($LASTEXITCODE -ne 0) { throw '评分未完成' }
```

4. 两条命令的 `dev` 模式分别把 `--images` 和 `--truth` 指向同一已开放开发例目录本身，只读相应的指定文件。原文件摘要固定。测试模式拒绝原开发影像、重复图带对、重复参考地形、遗漏或调换编号、重叠路径、软链接和连接点。图带身份含数据类型、形状与 C 序字节，重压缩同一数组不会产生新样本。标签只含坐标和参考量，如主办方把同坐标的不同试验对调，单靠坐标无法识别，必须另行管理五例角色对应。读取清单及每条回执时核对独立摘要、输入签名、方法序列、源码、图件原始摘要与逐数组摘要、掩膜关系和名义积分重算值。全部通过才检查真值路径。技术异常停止全批，应记录异常并保留原包。缺少算法输出按拒判编码，不能改用备用案例。

这条摘要链可以发现封存后的工件变化，无法证明谁在何时保管摘要，不能抵御能改写程序和全部外部承诺的一方。经纬度及多斑键可以反查站点，匿名编号只用来隔离输入角色，不构成隐私保护。禁止依据中间输出寻找真实资料。

## 输出与核验

|位置|内容与解释|
|---|---|
|包内 `prediction.json`|顺序、分母、六路清单、协议及代码摘要、逐例签名与回执摘要。|
|包内 `k/receipt.json`、`k/maps.npz`|输入身份与成像诊断、搜索峰和原始拒因、稀疏诊断、共同域各斑及同帧差分预测。成功含 32 个数组，拒判的 NPZ 为空。|
|报告 `locations.csv`|每例一行，中心高程与行偏真值、主峰误差、危险与合格判据、比较层数及范围、初始缺格、定向损失和稀疏误差。|
|报告 `methods.csv`|每例 12 行，`common` 与 `fixed` 各六路。保留域覆盖、中心点及圆盘误差、MAE、均值偏差、RMSE、P95 与最大绝对误差、可用斑和边数。拒判和空域的误差留空。|
|报告 `edges.csv`|每域每方法逐条记录原同帧边，固定 B 减 A，列真值、预测、带符号误差、支持和原权重分母。|
|报告 `sectors.csv`、`bearings.csv`|前者按从北顺时针 45° 分八扇区，中心单列 −1，统计共同域缺格与定向损失。后者按原同帧边自北顺时针模 180° 的 15° 箱计计划和不支持的边，各物理边只计一次。无计划与有计划但全失效分列。|
|报告 `summary.json`|唯一整批结论、预测承诺及五份 CSV 的原字节摘要。|

`fixed` 用有限立体格与四路共同的初始有效掩膜。`common` 用有限立体格与四路可用掩膜并求交，再与立体和四种更新各自的定向掩膜求交。`orientation_failed_finite` 是该表面原有限域中被定向检查剔除的格数，在两域表中重复列示，平面不单独做这一步。`orientation_lost` 是四路均可用后再被定向检查排除的格数。定向检查识别越界和局部反转，不保证所有遮挡均已排除。

[预检](geometry_preflight.json)用全部 219 个公开水平中心，215 个有多帧。612 帧共 1,266 个斑、696 条同帧边，全部端点均可容纳。`Grid.to_es` 按各站经纬网格重投影。圆盘作用于每格西北至东南对角剖分的分片线性高度场，要求相交格四角均有效，接触缺失邻格即拒判。按公开原键每个发射帧独立积分。对边 `(A,B)` 比较预测和真值的两端圆盘积分之差，误差为预测减真值。仅全部端点完整时用本站归一的 `1/inv_weight` 汇总绝对误差。共同偏移可能被差分消去，必须同时看中心与全域偏差。边共享端点，且多数方向接近北北东，不能按独立、各向均匀观测解释。这是合成真值的名义 5 m 核测试，未估计真实发射束响应、姿轨不确定性或真实外部精度。

## 已验证的范围

```powershell
& $conda run --no-capture-output -n py312 python -B "$job/nominal.py"
& $conda run --no-capture-output -n py312 python -B "$job/test_seals.py" -v
& $conda run --no-capture-output -n py312 python -B "$job/development.py"
```

[12 项单元检查](test_seals.py)包括阈值临界、后续局部失败仍计危险、分母、中心与端点缺失、差分方向与权重、空表面、角域、路径和摘要误用，使用禁止访问的路径对象验证失败时不会预读标签。[开发回放](development.py)固定 dev/1，在临时目录执行两条 CLI，中间单独保存并校验摘要，先复核原 32 个数组和完整求解记录，再调用评分。退出清理临时包。二次回放与[保存记录](development_demo.json)逐字节核对清单和五张表的散列，计时不参与散列。

开发例两次预测分别 26.73 和 25.85 秒，评分约 0.5–0.6 秒，五例仅按此预估 2–3 分钟。共同域 15,494 格，覆盖 93.11%，全部名义支持。首峰误差 −0.8253 m，次景行偏误差 +0.00654 行。开发例仅 857 个高度层具有可比较证据，不能假定五例拥有相同的光照、纹理、支持和搜索难度。

|固定方法|共同域 MAE，m|同帧高差加权 MAE，m|
|---|---:|---:|
|plane|0.53981|0.52539|
|stereo|0.17082|0.26906|
|prior|0.15241|0.25019|
|gs|0.17028|0.23103|
|inverse|0.17334|0.24490|
|joint|0.17176|0.23668|

同一开发例的格点误差与同帧差分误差排序不同。该例只验证交接工具可运行。五例门槛用于判断本轮流程能否继续，不能据此声称方法优越、推断总体通过率或证明真实地形精度。
