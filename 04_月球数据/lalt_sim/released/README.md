# E007 三组人工场景解封记录

三组参数在 630743f 承诺，生成器固定于 8b04521。两版求解器及准入规则固定于 cfbae92。确认 [两版预测联合回执](../../../06_实验与结果/replication/E007_phantoms/test/receipt.json) 已进入 9b85b59 并得到交接授权后，才将真值交给主控。本次仅交接 E007 人工数据，生成器核验不代表求解器得分。

- [held.json](held.json) 是原始承诺的完整字节副本，保留文件末尾形式。其 SHA-256 与 [协议](../protocol.json) 的 held_sha256 一致。请勿格式化或重写换行。
- [清单](manifest.json) 包括完整版本号、联合回执摘要、三组 image.npz 与 truth.npz 的大小和 SHA-256，以及原始检查记录摘要。路径相对于生成工作树根。三份影像均逐份与交接副本、原始生成检查和联合回执中的影像摘要比对。真值与原始生成检查比对。NPZ 均不加入 Git。
- [第 1 组](checks_1.json)、[第 2 组](checks_2.json)、[第 3 组](checks_3.json) 保留初次生成时的检查值。行号为原生零基坐标。每景检测器判定、太阳照明、真值坐标和行偏正号见 [接口说明](../README.md)。
- 在本地已有六份 NPZ 的情况下，从仓库根运行下列命令。独立工作树可追加 --shared 指向公共内核所在的主仓。--verify 复算所有数组并检查键、类型、形状及原始字节，不改写现有数组。原始 checks.json 的文件摘要另在交接清单中核对。

```powershell
$d = '04_月球数据/lalt_sim'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$d/simulate.py" --released "$d/released/held.json" --verify
```

## 原生成器重放

在解封提交 7103f3c 后，使用未改动的 8b04521 生成器对三个算例统一执行 --verify。进程退出码 0。所有 6 个 NPZ 共 30 个数组的键、形状、数据类型与按 C 顺序展开的内容字节一致。原始文件摘要复核通过，逐景几何、I/F 统计、起始行及双景最小余量也与初次记录逐值相同。详见 [重放记录](replay.json)。每个字段的 array_bytes_sha256 只覆盖按 C 顺序展开的数组字节，数据类型与形状另列。

首次解封时生成器在 Windows 写出的 checks.json 使用 CRLF 换行，Git 文本归档按 LF 保存。初次清单中的检查摘要对应本地 CRLF 原件，重放清单用 source_checks_sha256 保留它，checks_sha256 对应已提交的 LF 文件。逐字节确认两者仅换行不同。held.json、联合回执、全部影像和真值的摘要保持不变。
