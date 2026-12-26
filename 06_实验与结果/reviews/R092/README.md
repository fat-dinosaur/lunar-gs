# R092　v0.7 公开文件离线复算核查

**统一入口的结论是两项通过，一项因缺证书包停止。** E024 能全量重拟合。E022 能复核已发布的汇总与签收链。E021 的快速入口在无外置 ZIP 时不能完成。三个层次应在发布说明中分别列出。

本次审查的基线为 `07ee83999a3c0ad6580e78f2146a13e55db34870`。相对初始指定的 `9c710b4` 仅增加了 E022 的三件标准记录。以下计数均指该基线。这里的独立性限于重新建立副本、单独执行和另写表级核对算法。审查者曾参与 E024 原程序，E024 的端到端复算仍由冻结实现执行。

|从空输出开始运行 `tools/lunar.py reproduce`|退出码|墙钟时间|复核到的层次|
|---|---:|---:|---|
|E021|1|2.8 s|索引、记录和 CSV 分片校验后，在打开证明包前停止|
|E022|0|7.9 s|364 窗签收、支撑与授权链，13 轨汇总复核，10 行比较与汇总逐字节一致|
|E024|0|470.8 s|512 景全部重拟合和重演，64 组，五件评分文件逐字节一致|

耗时含 conda 启动，仅代表这一台机器的一次串行执行。另做[补充核验](复算附录.md)，避免把入口能否执行与公开信息能否支持独立重算混为一谈。

## 副本与执行环境

- 在原专题树下新建 `local/replay092/clean`，用 `git -c core.quotepath=false ls-files --stage` 仅复制索引列出的 5,432 个普通文件，共 188,881,280 字节，最长文件绝对路径 122 个字符。无 .git、既有 local、链接、外部附件和额外下载。三个原入口各自从无 local 开始，前一项的输出移至临时目录内的同级位置。用 `GIT_CEILING_DIRECTORIES` 隔断上层 Git 查找，副本内 `git rev-parse` 如期报非仓库。
- Windows 工作区的 `core.autocrlf=true`。逐文件核对 Git 对象，5,400 个文件原字节吻合，另 32 个仅在 CRLF 还原 LF 后吻合。保留工作区原换行执行。三份 manifest 分别列 36、545、42 项输入，共 623 项引用，全部存在且散列一致，无一落在这 32 个文件中。输出六个标准文件也全数验签。
- PowerShell 7.6.9、Windows AMD64、CPython 3.12.13、NumPy 1.26.4、SciPy 1.17.1、threadpoolctl 3.6.0。每次一个实验，CPU 单线程。使用既有 py312，仅隔离项目文件及模块搜索路径。没有新建系统、重装依赖、断开主机网络或修改系统代码页。未使用网络、工作树外项目资源、实际保管材料、原始观测或其他树的数据。
- 主进程用 `-I -B -X utf8=0`，实测 `utf8_mode=0`、区域编码 cp936、管道 stdout 为 gbk、文件系统编码 utf-8。中文错误栈及成功路径在本次日志捕获端出现乱码，实际文件名和内容一致。E024 子进程由原实现显式指定 `-X utf8`。另一次 E022 用 `-X utf8=1` 能正确显示路径。此测试不能替代英文系统、非中文 ANSI 代码页、非 Windows 操作系统或超长路径测试。

## E021　标准校验通过仍缺必要文件

[archive21.py](../../replication/E021/archive21.py) 第 15、206 行固定检查 `local/replication/E021/proofs21.zip`。离线无附件时实测异常为 `ValueError: missing or linked E021 proof asset`。外层收到 CalledProcessError。它发生在逐条核验和评分前，不能解释为证书本身无效。标准清单绑定 [proofs.json](../../replication/E021/proofs.json) 及请求分片，没有包含 ZIP 字节。原[复演说明](../../replication/E021/REPLAY21.md)已说明外置约定。

|资源|声明字节数|声明 SHA-256|
|---|---:|---|
|proofs21.zip|15,001,293|`915abaaa628c6c1dd2043315401b0c0a7bfa8cb6f22e1c6e1005e004fb7f7215`|
|内部 predictions.jsonl|40,022,347|`8bb28b542bab1292b22883e71a1e7d97590fd76176a5695c117a0d5a955e10ec`|

**独立表级复算。** 仅用标准库拼接 5 片，共 6,278,826 字节。13,824 行对应 11,904 个不同的输入摘要。同输入的封盘摘要、证书摘要和区间一致。重新推导匿名顺序，核对层、窗、偏移、覆盖、嵌套、交集和截步。用 CSV 中往返的二进制浮点端点转精确有理数，按每组每路 24 个主窗判门，只对角点和随机两路取交集。32 行 groups.csv、trials.csv 和 summary.json 字节均复原。此处汇总的 hard_gate 字段照录，不能仅凭列出的区间或摘要独立证明B 的逐窗对偶证书。

|票数（分母 32 组）|H1|H2|H3|
|---|---:|---:|---:|
|控制|32|32|28|
|角点|32|27|27|
|随机|32|31|29|
|角点与随机同时满足|32|26|26|

**无附件的额外重拟合。** 按附录第三段用公开披露和冻结代码在内存中重建 13,824 个窗口，输入指纹全部吻合。在独立求解目录按匿名序串行重拟合并复核，收到收尾指令后已停止进程。最后完整进度为 2,560/13,824 窗，至该点累计 337.9 s。前 2,560 窗的预测和 B 证书摘要均一致，差异数为 0。其余 11,264 窗没有完成确认。未验证整条 JSONL 长度和摘要、完整证书链或从新预测重建的全批评分。无法据前缀推断全批一致。附录列出完整核验逻辑，后续步骤未执行完。

## E022　无压力包的验收上限

[archive22.py](../../replication/E022/archive22.py) 第 130–163 行在没有 `pressure22.zip` 时明确打印 `Committed array identities only` 与 `Aggregate verification only`。核对了公开支撑、签收和汇总，没有核验 364 份压力数组的实际字节，也没有重新投影实拍数据或从逐斑高程重算损失。输出是原核定比较表及汇总的副本。两件被复制工件的字节吻合只证明交接正确，另须查聚合逻辑。

另从 1,352 行 strata.csv 取同帧盘读出，检查 10 对各 13 轨的支撑和计数，用显示的十进制数转分数独立计算等轨平均、1/5/20 m 服务损失、留一轨极值，并查核有理结算及双向严格门槛。全轨平均与登记值最大差小于 $2.71\times10^{-16}$ m，留一轨极值最大差 $6.55\times10^{-17}$ m 以内。主比较覆盖 $2453/2912$，5 m 口径 prior 减 gs 为 $+0.001140624$ m，主判、反主判和六对联合均未通过，局部平面四项联合通过。这些都是公开汇总层面的复核。

## E024　独立目录全量重拟合

[archive24.py](../../replication/E024/archive24.py) 用公开揭示从零重建输入。两个预测清单摘要均为 `16cf8ea639e1c5885d006fee4335dabe288c0dbe16185c05ff2ba23ecfd6e70e`。512 景、2,048 条方法记录和 512 条传播诊断全部复算。将五件输出按[原约定](../../replication/E024/REPLAY24.md)反查逐件散列，均与 [receipts](../../replication/E024/receipts/) 一致。评分清单 SHA-256 为 `3bc66961f35a2d6124c9910484298708565734eaf2ab7e0cd071c55bf89e9e01`。

另将逐景格高和有向差的 MAE 改善量各乘 `1089×256` 和 `198×256`，确认距整数小于 $10^{-8}$ 个刻度和单位，再恢复精确分数。结合恢复和证书分子分母独立重构实际、证书、联合逐景门槛和逐组四强票。核对 9 个成对胜平负、组号、净差及传播合计。

|方法|实际|证书|联合|
|---|---:|---:|---:|
|soft|59|40|40|
|shift_fixed|59|44|44|
|shift|64|63|63|

H1 为 63，H2 净增 23，H3 净增 19。三项通过。相对原初始值的保护全部成立，但新旧动作间有 17 项有向高差的改善变小。此结果限于人工分布。

## 发布前建议

1. **明确 E021 需要的资源。** 将“标准记录可验证”“区间表可重算”“逐窗证书可复演”“预测可重拟合”分开列。统一入口启动前显示 ZIP 的期望路径、大小和摘要。缺包时保留快速入口的非零返回。若希望纯仓库运行，可在冻结外增加明确的重新求解模式，仍须逐条重算、验签并复核证书，禁止把表级复算当作证书验收。
2. **补齐环境描述。** [cpu.txt](../../../05_算法代码/environments/cpu.txt) 和 [research.txt](../../../05_算法代码/environments/research.txt) 没有显式列出 threadpoolctl。当前 SciPy 元数据仅将其列为 test extra。在一次性解释器中屏蔽该模块后，[common21.environment](../../replication/E021/common21.py) 触发 ModuleNotFoundError。相同隔离下再屏蔽地理、绘图、深度学习等扩展，E022 仍通过。建议为归档单列精确版本并在入口预检。E021 比对 Windows、AMD64 和精确软件版本，E024 绑定系统与 Python、NumPy、SciPy 版本。不能据此宣称任意 Python 3.12 或 Linux 都能通过原字节门。
3. **写清命令与覆盖范围。** 将 [统一入口](../../../tools/lunar.py) 的三个命令、缺包行为、Windows 编码开关和 E024 的耗时放到发布说明。E021 开发示例中的固定 conda 路径可改用当前环境的可执行文件。不要把 [pressure22.py](../../replication/E022/pressure22.py) 当作离线复算入口，直接执行它会走打包逻辑。现有 [CI](../../../.github/workflows/check.yml) 用 Ubuntu 轻量检查并重算 E000，不能替代本轮三条离线复算。建议保留单独的 Windows 归档作业，或把跨平台的只读核账与精确环境重演分别测试。
4. **保留结果边界。** E022 在没有附件时应明确标为公开汇总及支撑核验。E021 的 ZIP 外层散列无法从成员内容唯一推定。重建出的成员内容一致也不证明原 ZIP 本体、历史发布时间或保管权限。

## 复跑命令

在指定基线的干净树上，用 PowerShell 7 建空目录副本。以下假设临时父目录尚不存在，运行于一次性 PowerShell 进程。每次运行前核对当前目录与返回码。下列正常命令显式关闭主进程 UTF-8 模式以复现问题，通常展示中文路径时可用 `utf8=1`。

```powershell
$C = $env:CONDA_EXE
if (-not $C) { $C = (Get-Command conda.exe -ErrorAction Stop).Source }
if ((git rev-parse HEAD) -ne '07ee83999a3c0ad6580e78f2146a13e55db34870' -or (git status --porcelain)) { throw '基线不符' }
$base = (Get-Location).Path
$parent = Join-Path $base 'local/replay092'
$copy = Join-Path $parent 'clean'
if (Test-Path -LiteralPath $parent) { throw '临时目录已存在' }
$paths = @(git -c core.quotepath=false ls-files)
if ($LASTEXITCODE -ne 0 -or $paths.Count -ne 5432) { throw '清单不符' }
foreach ($name in $paths) {
    $to = Join-Path $copy $name
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($to))
    [IO.File]::Copy((Join-Path $base $name), $to, $false)
}
$env:GIT_CEILING_DIRECTORIES = $parent
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = $env:VECLIB_MAXIMUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$py = @('run','--no-capture-output','-n','py312','python','-I','-B','-X','utf8=0','-u')
Push-Location -LiteralPath $copy
try {
    foreach ($id in 'E021','E022','E024') {
        if (Test-Path -LiteralPath 'local') { throw '存在旧输出' }
        & $C @py tools/lunar.py reproduce $id
        Write-Output "$id exit $LASTEXITCODE"
        $from = [IO.Path]::GetFullPath((Join-Path $copy 'local'))
        $to = [IO.Path]::GetFullPath((Join-Path $parent "output$id"))
        if ((Test-Path -LiteralPath $from) -and $from -eq "$copy\local" -and
            $to -eq "$parent\output$id" -and -not (Test-Path -LiteralPath $to)) {
            Move-Item -LiteralPath $from -Destination $to
        }
    }
} finally { Pop-Location }
```

附加核验用[复算附录](复算附录.md)中列出的三个临时文件。在 `$copy` 中以同一 `& $C @py` 后接脚本路径，逐个串行执行。第二项使用 `utf8=1`。这些核验只依赖已提交的公开文件，不生成或替代官方回执。
