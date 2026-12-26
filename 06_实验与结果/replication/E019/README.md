# E019 · 隐藏中心的事前恢复证书

只适用于 [E016 人工相机与地形](../../../04_月球数据/paired_relief/PLAN.md)。沿用旧生成与洗牌域，正式批另抽一个独立的 32 字节主种。开发四组已经见过，固定使用 `bytes(range(32))`。正式冻结需要总控另行提交 `06_实验与结果/protocols/E019_实施.md`，缺失时只开放开发流程。程序不读取历史实验成绩。

## 测什么

- [同一紧外包](../../../01_基础知识/shape_evidence/outer.py)由两幅水平相机码反演并联动扫描。四法都只取每格最小到最大端点，不利用区间孔洞。初始图为共同的倾斜平面。预测器每次仅接收 `codes, initial_m`。
- 主法 [soft](../../../01_基础知识/shape_continuum/EXTRA.md) 与 [trend](../../../01_基础知识/shape_continuum/PLAN.md) 均枚举两符号、25 个候选中心，约束单一同号起伏、支撑、双向坡限和向外回升。D4 对称点的允许偏差在 trend 为 24/64 m，soft 在切比雪夫半径 d 处为 `clip(36−4d,8,24)/64` m。外部地形不自动满足这些假设。
- [direct1](../../../05_算法代码/guarded_relief/plan.md) 用独立盒的一倍最远动作。共同可行的逐格最远解使原目标每格到目标距离都最小，逐景用原 `verify_optimum` 复核。盒没有隐藏中心承诺，证书列留空。额外先验诊断 [registered](../../../01_基础知识/shape_evidence/proof.md) 限于每个有向中心的 5,292 个模板。模板包含真实形状时，逐格位移及可保证幅值有序，198 项改善或联合组数不保证同序。四法均不用 GS。
- 每个存活的符号与中心分支分别给出 13 格内盘真实起伏绝对和的上限。用该符号乘内盘动作和除以上限，取所有正上限分支的最小分数。零上限分支的动作必须为零，恢复比例只对非零起伏定义。216 格外环的动作全零，平面在内外均值之差为零。真实中心不得参与预测。对半径 ≤2 的欧氏内盘和切比雪夫 13、14 环，一律用精确整数或有理数判门。
- 每景必须覆盖真值、符合模型且沿行相邻差不超 1/4 m、绝对高度不超 4 m。对 1,089 个格和 198 个有向高差，逐项动作必须介于零和真实残差之间。列下标从 0 起，以 x=16 为锚，逐行取左右 4、8、12 格。另报未保护的 99 个双侧平均差。等亮反号对同像同初值，必须同输出、零动作、无正证书。任何损害、缺行或复核失败都中止，无删景、补抽或降门槛。
- `actual` 要求每景高度 MAE 降幅 ≥0.02 m、移动 ≥5%（至少 55 格）、有向差 MAE 降幅 ≥0.01 m、真中心同向恢复 ≥1/4。`certified` 要求事前最坏恢复 ≥1/4。`joint` 要求二者同时通过。组级每项都要求 A、B 两材质各自的坑、丘四景全过。主判据为 soft 联合通过 ≥48/64 组，另一判据为 soft 证书通过组数减 trend 证书通过组数 ≥8。同时报告三种口径的净差、胜平负。开发的两个决定均为 null。八景不是八次独立重复。

## 开发复算

从仓库根目录使用 PowerShell 7。若终端无法定位 conda，请先将 `$C` 设为本机约定的 conda.exe 路径。每进程单线程，各阶段串行。预测时仅给独立进程 `work/` 和单独核对的 job 摘要，使用 `-I -B`。工作目录内仅有白名单代码、匿名输入和任务说明，输出按清单追加。目录检查和 Python 隔离模式不能代替主机权限隔离，正式移交宜只挂载该目录。

```powershell
$E = '06_实验与结果/replication/E019'
if (-not $C) { $C = $env:CONDA_EXE }
if (-not $C) { $C = (Get-Command conda.exe -ErrorAction Stop).Source }
$PSNativeCommandUseErrorActionPreference = $true
$ErrorActionPreference = 'Stop'
& $C run -n py312 python -I -B "$E/test19.py"
& $C run -n py312 python -I -B "$E/custodian19.py" dev
$run = 'local/external/E019/dev'
$job = (Get-Content -Raw "$run/input.json" | ConvertFrom-Json).job
Push-Location "$run/work"
try {
    & $C run -n py312 python -I -B code/predict19.py $job predict
    & $C run -n py312 python -I -B code/predict19.py $job seal
    & $C run -n py312 python -I -B code/predict19.py $job verify
} finally { Pop-Location }
$pin = (Get-FileHash "$run/work/prediction.json" -Algorithm SHA256).Hash.ToLowerInvariant()
& $C run -n py312 python -I -B "$E/score19.py" dev $pin
```

首次执行后同一冻结下可重放 `dev`、`verify` 和评分。封存前中断可重新执行 `predict`，逐景全量重算并比对已写字节。封存后不允许重写。落盘只接受相同内容或一致的中断前缀，生成器自身中断导致的残缺批次需保留现场。源码改变时不得沿用原冻结目录。

## 正式交接

只有总控获得正式授权后才按下表逐步操作。入口为 `& $C run -n py312 python -I -B "$E/custodian19.py"`。每次带 `--published` 都要给上一步发布后包含相应文件的完整 40 位提交号，程序只查询远端 main 并核对祖先、文件和摘要，不负责提交或推送。正式原件仅在 `local/external/E019/formal/`。

| 参数 | 输出及下一步 |
| --- | --- |
| `freeze` | `freeze.json` 覆盖总控协议、本文、测试、生成、预测、审查、评分和运行版本。发布后才可抽取 |
| `draw --published REV0` | 仅一次生成本地 `draw.bin`，公开 `commitment.json` 的主种承诺及冻结绑定 |
| `prepare --published REV1` | 复核承诺后生成 64×8，逐字节重放。公开 `input.json`，含保管、匿名输入和 job 摘要 |
| 独立预测 | 仅移交 `formal/work/`，从已公开的 `$E/input.json` 单独取 job，执行上面三个预测命令。只交还 `output/` 及 `prediction.json` |
| `commit --published REV2` | 复核 512 个输出及同输入一致性，公开 `prediction.json`。逐景摘要同时覆盖四法、初值、外包与证书 |
| `disclose --published REV3` | 先核验公开预测、重新生成保管材料及承诺，再写 `reveal.json`。披露后才可正式评分 |
| 评分 | 用已发布 `$E/prediction.json` 的 SHA-256 作 PIN，调用 `& $C run -n py312 python -I -B "$E/score19.py" formal $pin` |

公开复算者取得含揭示文件的冻结版本后，可离线运行 `custodian19.py replay`，在 `local/external/E019/replay/work/` 用同一 job 重新预测、封存和核验，再用 `score19.py replay PIN` 逐字节核对公开预测并复算评分。离线复算验证内容，发布时间顺序另靠提交历史。新种独立性取决于总控独立抽取和保管，摘要本身不能证明随机性。

## 审计与输出

- 每景 `output/NNNN.npz` 内 `cert` 为规范 JSON 的 uint8 字节，含分支上限、最小分数、符号与中心、支持端点和模板掩码摘要。上限单位为 2⁻⁴⁰ m 刻度和。封存前逐分支重算位移比，评分先验证全批已封存，重放预测，独立稀疏最短路审查连续分支，另行枚举绝对坐标构造的模板并核对所有候选位，用全对最短路核验四法动作。每景再核对真实分支、逐项无损及保证比例。
- `scores/trials.csv` 保留匿名键、组、层、五行方法（含初值）、误差、移动、精确分子分母及门槛。`groups.csv` 每组一行。`summary.json` 记录冻结、输入和预测摘要以及按层、坑丘、强层与全量的统计。`manifest.json` 绑定三文件的 SHA-256。分数空值表示没有对应保证，不能计作通过。仅在全部审查通过时写完整清单。
