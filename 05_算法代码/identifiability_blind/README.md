# E010 匿名预测、签发与开封复算

[事前登记](PROTOCOL.md) · [分母更正](AMENDMENT.md) · [固定开发方法](../identifiability/README.md) · [源码摘要](sources.json)

**正式分母为 96 个独立种子。** 每个种子三方向、三类材质、平面及真坑两侧，合计 1,728 个乱序编号，864 对。三个初值是对同一个物理样本的重复求解。2b3a5da 曾把优化初值计入生成分母，正式生成前以 1656220 更正。只接受 cf841bb 版生成代码对应的公开清单。本文档和开发演练不含任何正式输入、种子、分组或结论。

## 总控的正式接口

从合并后的仓库根目录执行 PowerShell 7。`$public` 只放生成方 `export_public` 的导出物，恰含 `input.json` 与 `inbox/0001.npz` 至 `inbox/1728.npz`。`$inputSha` 是由生成方另外保管的输入清单原字节 SHA-256，小写十六进制。预测进程无需导入生成器，也不接收持有分组的原根。正式命令不要传 `--demo`。

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$code = '05_算法代码/identifiability_blind'
$work = 'local/e010_run'
$public = Join-Path $work 'public'
$package = Join-Path $work 'package'
$commitment = Join-Path $work 'prediction.sha256'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
```

每进程一条 CPU 线程。一次执行整批可省略 `--worker 0 --workers 1`。若分为 W 份，W 取 2 至 4，在独立进程中分别用 `$i=0` 至 `$W-1`、同一个 `$W`，同一时刻每个编号只能有一个写入者。下例为串行起点。每进程以 `(int(ID)−1) % W == i` 取号。

```powershell
$i = 0
$W = 1
& $conda run --no-capture-output -n py312 python -B "$code/predict.py" $inputSha predict --public $public --out $package --worker $i --workers $W
if ($LASTEXITCODE -ne 0) { throw '预测进程未完成' }
```

续跑原命令时对每个已完成编号重查输入原文件、NPY 成员与数组身份、配置、方法、掩膜、曝光、有效域、更新范围和预测数组摘要。中断的未完成件只接受匹配内容的前缀，技术故障停止整片。已写完整的程序输出绝不覆盖。时间记录与签发分离，因故中断时可能缺少局部计时。禁止以失败、拒判或结果不好替换编号。

全部工作进程结束且退出成功后，单进程核验并签发。签发不读分组，重签要求相同字节。完整包将包括约 1.5 GB 的原始数组、独立回执与一份小于 1.8 MB 的总清单。建议为每份预测预留至少 2 GB。单机耗时随处理器和并发负载变化。

```powershell
if (Test-Path -LiteralPath $commitment) { throw '外部承诺已存在' }
$result = & $conda run --no-capture-output -n py312 python -B "$code/predict.py" $inputSha seal --public $public --out $package
if ($LASTEXITCODE -ne 0) { throw '签发未通过' }
$hash = @($result)[-1]
$actual = (Get-FileHash -LiteralPath (Join-Path $package 'prediction.json') -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -cne $actual) { throw '签发摘要不匹配' }
New-Item -ItemType File -Path $commitment -Value $hash -ErrorAction Stop
```

将承诺和配置提交身份独立存档。摘要文件必须在包外，`.sha256` 或 `.txt`，无 BOM，64 位小写 ASCII，可带一个换行。摘要链能发现事后更改，不能证明保管人身份、签发时刻或抵御同步改写程序和独立承诺。匿名保护依赖将私有生成根与预测执行环境隔离，重复样本可由等字节识别，不能据此选解或跳过独立运算。

## 开封和报告

只有承诺独立登记完成后才交付 `$released`，其为生成方原根，包含同一份输入清单与原始私有材料。预测包、承诺、原根、输出目录相互独立。`replay.py` 在核验外部摘要、总清单、所有回执、原始数组和跨编号等字节检查通过前，不查询原根路径，不导入 physical_holdout。之后由 `iter_pairs` 严格复算原场景，并逐项再次读取已签预测，验证对应关系。

```powershell
$report = Join-Path $work 'report'
& $conda run --no-capture-output -n py312 python -B "$code/replay.py" --package $package --commitment $commitment --root $released --out $report
if ($LASTEXITCODE -ne 0) { throw '复算未完成' }
```

评分通过私有函数绑定把旧版 `measure_pair` 内的求解调用替换为严格索引的只读取数。检查请求图像、斜率、顺序、初值与 40 步，一律不重新求解。任何缺件、来源变化、重复编号、漏组、角色或计数不符都停止。报告目录须不存在，最后写入 `summary.json`，含来源与七个 CSV 的原始字节摘要。字段均在 [统一评分定义](../identifiability/metrics.py) 基础上增加 `seed,angle_deg,kind,flat_id,pit_id`，编号按四位字符串读入。`kind=pit` 指强纹理，`side=pit` 才表示真坑；另一侧为 `side=plane`。

|CSV|正式行数|主要用途|
|---|---:|---|
|cases|32,832|各侧、三初值、全部可用方法及两种解析基线。保留输入、初值和估计摘要，中心域 RMS、去均值 RMS、MAE、中心格、坑深代理、初值改变量和两种图像残差。|
|pairs|16,416|坑侧减平面侧的响应、误差、深度差及两侧平均和最坏误差。等亮对另列三角不等式下界。|
|signed_initial|10,944|各侧正负初值解之差的中心 RMS 的一半。|
|physical|864|独立生成器影像差 RMS、解析导数最大绝对值及射线求交残差。|
|phase_cases|2,304|水平图、零初、gs、四相位各侧指标。|
|phase_pairs|1,152|水平图、零初、gs、四相位的两侧对照，含默认 0.5。|
|phase_contrasts|576|每个水平输入列整层 0.5→1.5 和三对非整数层解差 RMS。最大非整层差超过 10⁻⁵ m 且超过整层差的 10 倍才记 distinguishable。|

实际求解使用 `gs, normalized, inverse, joint`，仅原生水平附加 `line`。每个编号三初值 `zero,plus,minus`，默认截距 0.5，共 22,464 个主解。仅水平零初始 gs 再用 0.125、0.875、1.5，共 1,728 个额外解。`keep_init,always_zero` 是开封后计算的解析基线。中心区半径 12 m，197 格，内域除 4 格边带后 49²。反向算法的自带拟合图是分层前向回放诊断。等亮域不可只按平面 RMS 评优，还须看真坑侧和有信息条件下的配对响应。
## 包结构和跨机核验

- `prediction.json` 只含作业信息、拟合总数和逐份 `key,status,receipt_sha256`。`job` 记录输入摘要、软件、配置、当前代码及上游源码摘要。任一签发件改动都会破坏对应承诺。
- `cases/NNNN/receipt.json` 绑定作业、编号、匿名输入记录、物理斜率方向、原解 NPZ 以及按行排列的配置和数组摘要。`fits[i]` 对应 NPZ 第一轴的 i 行，含 `init,method,layer_intercept,init_sha256,n_valid,arrays`。不从文件名推测真值角色。
- `cases/NNNN/solutions.npz` 按确定顺序无压缩保存完整数组。`initial_m[3,57,57]` 按 zero、plus、minus 保存实际输入初值。`height_m[F,57,57]` 为 float64，`valid[F,57,57]` 为布尔值，`fitted[F,2,57,57]`、`gain[F,2]`、`bias[F,2]` 为 float32。F 在水平是 18，其他为 12。相同数值输入跨编号对应的整份 NPZ 必须相同。每个编号独立求解。时间在 `timing/NNNN.json`，不进入签名和评分，转交时可省略整个 timing 子目录。
- 匿名输入逐成员核对原始 NPY v1.0 字节，含 NPY 文件头。预测端内部数值身份承接开发版，散列输入为 `f"{a.dtype.str}/{a.shape}/".encode("ascii")` 后接 C 序原始内存字节。整个 JSON、NPZ 和所有 CSV 按实际文件字节核对。勿在签发后改变编码、换行或压缩。

```powershell
& $conda run --no-capture-output -n py312 python -B "$code/compare.py" --left $package --left-commitment $commitment --right $reproduced --right-commitment $otherPin
if ($LASTEXITCODE -ne 0) { throw '包核验失败或存在超差' }
```

[独立比较](compare.py)分别验证两份承诺和全部工件，不需要生成根。软件环境记录不同可能改变回执摘要，故同时列出总承诺相同、逐份回执相同、整份 NPZ 相同三种精确计数，以及逐字段最大绝对差和超差数。浮点容差为 `atol + 10⁻⁶ max(|x|,|y|)`。高程和初值为 2×10⁻⁵ m 绝对项，拟合灰度和两类曝光量为各自单位的 2×10⁻⁶，掩膜逐格精确。容差通过不表示字节相同，不替代原始预测承诺。主评分保留严格验证。此处只在同一机器上做对照，未在不同架构实测。

## 开发验证

[6 项检查](test_contract.py)覆盖分母与分桶、非法输入、非对称掩膜和曝光、错误末件阻断真值读取、断点与重复输入、精确和数值比较的区别。测试中的虚拟包只用恒定合成数组，不含正式场景。实际开发流程只以独立源的 `build_demo` 生成 1701。以下命令不接收种子或正式路径。演练顺序执行两个工作分片，随后逐份续验、重复签发、两次离线复算。回放时只导入三份锁定的公开源文件，未合入当前工作树时从本地 git 对象 cf841bb 读取，不联网。

```powershell
& $conda run --no-capture-output -n py312 python -B "$code/test_contract.py" -v
& $conda run --no-capture-output -n py312 python -B "$code/demo.py"
```

更正后开发演练的 18 个编号含 15 种不同输入字节。独立生成的清单与生成端承诺一致。两分片单线程顺序运行约 177 秒，包括程序启动，耗时随机器负载变化。18 份总清单长 4,281 字节。两次签发字节相同，两次七表报告及 [summary 摘要记录](development_summary.json) 一致。另在已开放开发例水平、强纹理、零初值条件下将离线结果与直接 `run_pair` 逐字段复核，14 行逐侧与 7 行配对的全部非计时字段一致。开发目录的两份本地调试缓存通过仅本目录的 .gitignore 排除，未纳入提交。

|开发工件|SHA-256|
|---|---|
|cf841bb 的 input.json|`57d1877206f580345751d4b0adf2793dfedabe652b7bacdedea7a86d620379db`|
|更正后 prediction.json|`5edd808d0eb6527f9f643fc1182b527415571957bda7b86ca474cdbb961a733b`|
|更正后 summary.json|`c11640c6aa4f5766768effd75f48f98c5611189d0413bca042090297f31550e5`|
|已作废的 5eda579 开发清单|`5c17e832af19965e2d1e6ee3ab5207415e338a4b7701a6369ed30f090ab54c78`|

正式运行及评分由总控另行登记。不能以同一开发材质的重复验证推断总体表现或跨机精度。
