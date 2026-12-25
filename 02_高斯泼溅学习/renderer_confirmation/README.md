# E009 渲染器确认的操作手册

这里交付抽样前的确认工具。主问题、失效规则和统计口径见[冻结协议](protocol.md)，版本及参数见[配置](protocol.json)，代码摘要见[清单](freeze.json)。既有方案来自 `c73734b` 的[确认方案](../factorial/confirmation.md)。准备阶段仅允许开发编号 3、9。以下正式命令分别供后续授权阶段使用，不能连成自动流水线。

## 共同准备

在仓库根目录用 PowerShell 7 执行。各角色都先核对 00 公开的提交和清单摘要。若在专题工作树且尚未合并，先把下面的 `$repo` 赋值改为 `$repo = (Resolve-Path -LiteralPath '../../..').Path`，只供生成和评分读取固定生成器。若终端未激活 py312 且没有设置 `CONDA_EXE`，把下面的 `$conda` 赋值改为本机已安装的 conda 可执行文件路径。命令不安装依赖。

```powershell
$ErrorActionPreference = 'Stop'
$repo = (Get-Location).Path
Set-Location -LiteralPath '02_高斯泼溅学习/renderer_confirmation'
$conda = $env:CONDA_EXE
function Invoke-E009Py {
    if ($env:CONDA_DEFAULT_ENV -eq 'py312') {
        & python -B @args
    } elseif ($conda) {
        & $conda run -n py312 --no-capture-output python -B @args
    } else {
        throw '请先指定 conda 可执行文件'
    }
    if ($LASTEXITCODE -ne 0) { throw 'E009 阶段失败，停止并保留现场' }
}
Invoke-E009Py -c "from common import locked; print(locked())"
Invoke-E009Py test_e009.py
```

清单 SHA-256（LF）为 `771457a17cf3542c9c4f72f55cd066a7b7e149f6e38f4e2ca2eb29c08021bea7`。不要为通过校验重新制作清单。所有大文件、保管账和密钥只存于忽略的 `runs/` 下，各角色使用各自隔离的本地目录。下文统一用同名相对路径，按职责传递必要文件。私账绝不能放进匿名输入或预测目录。

## 仅开发验证

开发使用固定的公开测试密钥。以下示例特意分两次预测以检查恢复。若复测，请换用全新的开发目录，或略过已完成的限量步骤。`--dev-limit` 在正式模式禁用。

```powershell
$d = 'runs/dev39'
$shared = @('--phase','development','--inbox',"$d/inbox")
$made = Invoke-E009Py custody.py @shared --repo $repo --private "$d/private" --signing "$d/signing" | ConvertFrom-Json
$blind = $shared + @('--pred',"$d/pred",'--input-release',$made.input_release)
Invoke-E009Py predict.py @blind --signing "$d/signing" --dev-limit 2
Invoke-E009Py predict.py @blind --signing "$d/signing"
$checked = Invoke-E009Py verify.py @blind | ConvertFrom-Json
Invoke-E009Py score.py @blind --repo $repo --private "$d/private" --accepted-root $checked.prediction_root --out "$d/metrics"
```

## 开发自检与资源预算

[开发记录](development.json)仅涉及 3、9。7 项单测通过。限量完成 2 条后续算 46 条，核验了 960 条轨迹和 1,920 幅图，数值失败为零，两块内窗及缘底均完整。另从包中按小端格式取出每幅图，调用生成器 `measure` 复算高差误差，直接切片复算 MAE，并从表中重算两块默认和边际共 24 个主要对比，差异均小于 10⁻¹² m。使用错误根摘要时在开私账前拒绝，重启已封存的预测任务没有重新拟合。开发记录中的签名根包含本次时间和内存，重跑会变化。

开发生成耗时 9.07 s，预测两次合计 396.34 s，核验 2.98 s，评分 8.95 s，均含环境启动。两个工作进程各自记录的峰值约 238 和 236 MiB。按相同机器、相近负载和 20 倍输入规模线性估算，正式预测约 132 分钟，四阶段计算合计约 139 分钟，建议预留 3 小时，另计保管验收时间。建议留出至少 2 GiB 可用内存供调度、计算进程和运行库使用。预测含清单约 604 MiB，全套单副本约 642 MiB，按每份副本至少 1 GiB 留磁盘空间。以上属于开发外推，未实测正式吞吐、长时间峰值或跨机传输。

## 正式阶段一 · 00 保管者生成

须先完成公开冻结、审核、抽样授权和唯一一次独立抽样。以下各阶段的放行文件由 00 分别提供，为 UTF-8 无 BOM 的 JSON 对象，只允许表列字段。摘要均为 64 位小写十六进制字符串。禁止预测人自行构造许可。

| 文件 | 必填字段 | 时机 |
|---|---|---|
| `generate.json` | `study` 为 E009，`action` 为 generate，`freeze` 为已公开的清单摘要，`seeds` 为原顺序的 40 个整数数组 | 00 在独立抽样后保管，不传给预测程序 |
| `predict.json` | `study` 为 E009，`action` 为 predict，`input_release` 为已封存输入摘要 | 另行通知预测后交付 |
| `score.json` | `study` 为 E009，`action` 为 score，`input_release`、`prediction_root` 为 00 验收封存值 | 核验通过且另行通知评分后才交付 |

```powershell
$r = 'runs/E009'
Invoke-E009Py custody.py --phase formal --repo $repo --authority "$r/generate.json" --private "$r/private" --signing "$r/signing" --inbox "$r/inbox"
```

00 在独立位置封存 `input_release`、`public_key`、`private_commit`，应有 960 项。保留 `private/ledger.json`、生成许可与随机状态。只向预测端交付 `inbox/`、`signing/prediction.key` 和预测许可。密钥是专用 32 字节私钥，需安全传递，不能进入版本库。脚本不会判断编号是否参与过其他试验，须由 00 事先核对。

## 正式阶段二 · 收到预测通知后

```powershell
$r = 'runs/E009'
$release = Read-Host '输入 00 独立封存的 input_release'
Invoke-E009Py predict.py --phase formal --authority "$r/predict.json" --input-release $release --inbox "$r/inbox" --signing "$r/signing" --pred "$r/pred"
```

一次仅启动一个调度器，内部固定两个单线程 CPU 工作进程。不要并行启动第二个调度器。中断后确认两个子进程均退出，记录中断，使用完全相同命令。按分片的完整前缀恢复，禁止手动删包或替换已提交包。正常结束后只移交 `pred/`，内含 960 个签名包及 `seal.json`。不得在此阶段打开私账或计算得分。

## 正式阶段三 · 00 只读验收

```powershell
$r = 'runs/E009'
$release = Read-Host '输入 00 独立封存的 input_release'
Invoke-E009Py verify.py --phase formal --input-release $release --inbox "$r/inbox" --pred "$r/pred"
```

核验端无需密钥、私账或生成器，不做拟合和计分。逐项核验影像、输入绑定、签名、每幅预测、数值状态、初值负控、全清单及目录成员。确认 `jobs=960` 和 `signed_arms=19200`，记录数值失败数和资源用量，单独封存输出 `prediction_root`。复核时可追加 `--expected-root $root`，其中 `$root` 取封存值。验收不自动触发评分。

## 正式阶段四 · 单独通知后的独立评分

```powershell
$r = 'runs/E009'
$release = Read-Host '输入 00 独立封存的 input_release'
$root = Read-Host '输入 00 验收封存的 prediction_root'
Invoke-E009Py score.py --phase formal --authority "$r/score.json" --repo $repo --input-release $release --accepted-root $root --inbox "$r/inbox" --pred "$r/pred" --private "$r/private" --out "$r/metrics"
```

[评分器](score.py)不调用预测器或求解器。先验证两项授权摘要及全包，再开私账、逐条复现输入、独立计算真值与差值。输出含标签，仅交付获准的评分方。`summary.json` 最后写入，封存终端输出的 `summary_sha`。完整输出如下。

| 文件 | 正式行数 | 内容 |
|---|---:|---|
| `jobs.csv` | 960 | 块号、条件、世界、匿名条目与包摘要、初始化用时和进程峰值 |
| `cells.csv` | 12,800 | 每格每臂每步的三世界参考和预测 D、带符号误差、MAE、覆盖、状态和拟合时间 |
| `contrasts.csv` | 5,120 | 每格同因子的 pull 减 gs 差和两种高程的 RMS 差异 |
| `blocks.csv` | 40 | 每块默认点、边际、交互、严格改善格数及失败原因 |
| `summary.json` | 1 份 | 输入和预测摘要、表摘要、整块比例与区间、描述性汇总、最小差值与块号 |

表中 `block` 从零开始，按原抽样位置编号。`fit_ns` 是整条轨迹耗时，在两次检查点重复列示，统计总时间时只累加第 100 步。`peak_bytes` 是单个进程当时的历史峰值，不能按行相加。连续量空格表示该项不可测，不能填零。`summary.json` 中的 `confirmation` 只会在正式评分时出现非空值。

完整性错误与数值失败分开处理。前者停止流程，后者保留已签记录并将相应整块计失败。角色隔离和许可来源由 00 负责，软件无法单独验证抽样无偏、保管人身份或同机文件访问权限。
