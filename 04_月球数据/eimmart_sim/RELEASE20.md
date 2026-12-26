# E020 正式人工样例的所有者接口

[release20.py](release20.py) 供 00 在主树独立执行。此页是未来的交接说明，当前未生成种子、抽取处方或渲染正式批。仅差异化适配 EIMMARTA 母表、双右相机和承诺来源。沿用 [E014 的封存与续跑](../next_sim/release14.py)中的 `render_native, batch, receipt, public_layout, disclose`，保持原工件格式。

## 运行前

1. 核实 00 的 `06_实验与结果/protocols/E020.json`、生成程序、`eimmart_orbit/runtime.py`、原生轨道姿态依赖及 `eimmart_orbit/station_windows.csv` 均已完备。先通过原生开发例，确认 64 px 内缩的站表与 364 窗母表逐行一致，五带各可选而且能取五条互异轨道。原程序沿用的几何、窗口、配方、渲染和检查点函数与 `160d60a` 对应源码一致，母表对照 `b7c22a4`。已按 `122d5a8` 的接口改用 `cspice`，仅允许 `grail/pds3/v02/v07`。相机不要求提供 `plan.json`、`lock.json` 或 `index.csv`。输入清单的 LF 规范摘要为 `3cfceabfe66f7a20c9121eb679b54e7cd4ec915a781feaa52189610302e616b7`，4 个标签不入核池，12 个核由原生上下文打开并在退出时清理。`simulate.pair()` 同时用于开发与正式入口。不可在已有核池中嵌套运行。
2. 等所有程序和姿态内核完成后，00 独立抽取 32 字节种子，隔离保存。登记种子原字节的 SHA-256 和窗口文件原字节的 SHA-256。不要把种子、处方、真值或诊断放入预测端。不同于 E014，种子承诺通过 `--seed-sha` 传入，`plan.json` 故意保持空承诺。程序不负责抽种或上传。
3. 事先固定完整 Git 提交号，须包含上列公开工件且为当前 HEAD 的祖先。或沿用 E014 文件方式，传 `--freeze` 和该文件原字节 SHA-256，此时以 HEAD 检验已提交文件。程序只校验文件身份，不推断冻结记录是否已经适当登记。窗口、种子承诺和放行权限由 00 核对。命令在主树根运行，空白交付目录与私库分离，种子放在这两个目录之外。只用一个写进程。
4. 此处不设置默认种子、默认承诺或真实输出路径。以下变量均由 00 提供既定值。`$WindowSHA` 指相机支持表，不是 `centers.csv`。生成和验证沿用同一套参数。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$Program = '04_月球数据/eimmart_sim/release20.py'
$WindowSHA = '3b1a2b0ba60d60e918ba1c5877079493eba73f2f4e13979befc5b90fc7ea8fac'
$Common = @('--root',(Get-Location).Path,
            '--images',$Images,'--private',$Vault,'--seed',$Seed,
            '--seed-sha',$SeedSHA,'--windows-sha',$WindowSHA,
            '--freeze-sha',$FreezeCommit)
conda run -n py312 python -B $Program generate @Common --confirm-release
conda run -n py312 python -B $Program verify @Common
```

若用冻结文件，改以该文件的 SHA-256 代替 `$FreezeCommit`，两次调用前均加 `$Common += @('--freeze',$FreezeFile)`。程序对锁定程序与相机代码清单的 Git 对象和本机文件进行校验。`verify` 不读取种子内容、不开姿态核、不抽样。它只核对既有绑定和检查点，不是重新渲染。生成程序输出 `manifest_sha256`，供 00 独立记录。

## 中断、交付与披露

生成前核对授权及承诺。按确定性的原 `draw` 重新得到相同处方，绑定种子摘要、窗口摘要、冻结标识、源码摘要及五例处方摘要。已完成索引的三个私有文件逐字节核验，仅重跑未完成索引。临时文件只接受目标工件的确定性前缀。五个私有检查点齐备才封存清单，随后复制独立的 `1/image.npz` 至 `5/image.npz`。仅在生成及复核成功后移交整套图像目录。任何缺失、指纹漂移、无支持或中断须保留记录，不另抽新种子覆盖原失败。

评分完结后，只有 00 可以确认并披露复算种子。`$ScoreFile` 是已封存的人工五例评分记录或其承诺文件，程序只验证字节摘要，不解读其业务字段。`$Disclosure` 位于图像目录、私库、种子和评分文件之外，属于隔离复算材料。

```powershell
conda run -n py312 python -B $Program disclose @Common --confirm-scored --manifest-sha $ManifestSHA --score-file $ScoreFile --score-sha $ScoreSHA --disclose-to $Disclosure
```

程序不能证明真实的审批、操作先后及目录访问权限。事先登记、独立评分和外部访问控制由总控维护。禁止把交付图像以外的任何文件暴露给预测算法。
