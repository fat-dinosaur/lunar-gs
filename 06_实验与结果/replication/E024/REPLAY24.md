# E024　披露后的离线归档复算

[archive24.py](archive24.py) 是冻结后的归档适配器。原[实施方案](../../protocols/E024_实施.md)、[生成预测与评分程序](README.md)和冻结清单保持原样。只在公开揭示、评分及归档完成后调用正式接口。复算不联网，不读保管端运行目录，不取新种，不需存量预测数组。

## 给归档方的接口

在仓库根目录用 py312，将本目录加入模块搜索路径。与 [archive19.py](../E019/archive19.py) 相同，提供以下两个接口。

- `archive24.nameplate()` 从公开 reveal.json 建立事后索引字典，供总控用 `lunargs.records.write_json` 写入 protocols/E024.json。角色 ID 直接沿用地形流。把 ASCII 前缀 `E016/paired_relief/v1/relief/`、从 0 起的八字节大端组号、主种后 16 字节顺次拼接，取 SHA-256 的无符号大端十进制数并加 `texture-` 前缀。开发 4 组、评价 64 组。每组八景和三臂共用一个 ID。字段 `joint_min=48`、`joint_vs_soft_min=8`、`joint_vs_shift_fixed_min=4` 依次对应 H1、H2、H3，均按联合组数。
- `groups, summary = archive24.replay(cfg, target)` 接收 `lunargs.records.config("E024")` 和独立输出目录，返回 64 行分组字典列表及汇总字典。传入的配置、公开配置及按揭示重建的索引必须一致。目标目录不得与归档源重叠。工具只向目标目录写复算件，不代写协议、正式记录或回执。统一入口由总控另接。

请将下表五件评分输出按原文件名、原字节复制至本目录下的 receipts/，仅放这五件。records/E024/ 只放下表两件指定副本和独立的标准 manifest.json。使用独立普通文件，不能通过链接共享原件。保留原换行、浮点序列化和行序。

|原 scores/ 与 receipts/|records/E024/|复算输出 target/|
|---|---|---|
|manifest.json|另建标准清单|receipt.json|
|trials.csv（2,048 条逐景方法记录）|不放|scenes.csv|
|groups.csv（64 个独立组）|trials.csv|trials.csv|
|propagation.csv（512 景）|不放|propagation.csv|
|summary.json|summary.json|summary.json|

标准清单按 `lunargs.records.verify_record` 规则登记 64 行、公开输入版本与摘要及两个输出摘要。标准层使用原始 groups.csv 和 summary.json，不要重新序列化。原评分 manifest.json 仍按其四个原文件名验收。不要用标准清单覆盖评分清单。

## 验收顺序

1. 校验组流角色、公开索引与标准记录。调用原披露校验，绑定环境、源码、承诺、输入清单、预测封盘与同一主种。
2. 每次在 target 下新建独立临时目录。重生原 64×8 输入并逐字节核对 input.json。只用隔离 work 和作业摘要，单线程顺次运行原预测器的 predict、seal、verify。整份 prediction.json 必须字节一致。即使 target 已有结果也要重拟合。
3. 原 score24 再重演单景预测、核验未知中心和真实分支并评分。完整五件评分产物逐字节对 receipts，逐组表和汇总还要逐字节对标准记录。再次验证公开绑定。任一差异均报错，不接受数值近似。
4. 比对成功后才向 target 写五件副本，最后写 receipt.json。原有同名文件只接受相同字节或一致的中断前缀。中断后重新运行会从头重拟合。临时目录退出时清理。离线核对内容一致性，发布先后及主种保管另查历史。

## 开发替身自检

在仓库根目录使用 PowerShell 7。此命令只跑公开开发第 0 至 3 组，在本目录下建立临时替身，不访问正式归档或原始存储。

```powershell
$C = $env:CONDA_EXE
if (-not $C) { $C = (Get-Command conda.exe -ErrorAction Stop).Source }
$E = '06_实验与结果/replication/E024'
& $C run --no-capture-output -n py312 python -I -B -X utf8 -u "$E/archive24.py" --dev-check
```

自检先生成开发回执和一次性四行标准记录替身，再从另一空目录全量重新拟合、重演核验、计分，对照所有字节，并分别注入五件回执及两件标准结果的单字节错误。开发替身仅供测试格式，无正式组标记或计票效力。

本次仅执行开发替身自检。两次各 32 景均完成，七处单字节改动全部拒绝。另用原生成器核对四个组 ID 对应的 PCG64 地形初始状态，全部匹配。预测清单和评分清单的 SHA-256 与[原开发记录](DEV.md)一致。

- prediction.json 为 `8d09c7bca810402133ae86b804ac40f3b7061d2961d8a03f7ec339ee945994f8`。
- scores/manifest.json 为 `de16a53dbefb76e4a2cc78c9fa94e40f43a05e7c049064f0d5dd65f9e3b2a2b9`。

正式揭示、512 景复算和正式归档均未在本次开发中读取或执行。
