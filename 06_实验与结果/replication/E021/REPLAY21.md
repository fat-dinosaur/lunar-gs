# E021 公开证书复演

[archive21.py](archive21.py) 位于正式冻结范围之外，仅重建已披露的人工输入、核验证书并重评分。保管侧的完整重新拟合仍按 [运行说明](RUN21.md) 独立执行。这里不读 HOME、原始作业目录、预测原件树、暂存树或任何实测数据。归档不存在或不匹配会停止。

## 总控接入

- `archive21.nameplate()` 在公开揭示后生成模拟实验登记字典，交给总控写入 `06_实验与结果/protocols/E021.json`。32 组共 13824 个匿名窗。每组每路 24 个强纹理长窗高噪声主条件，主判两条非控制路合计 1536 窗，控制路另有 768 窗。独立单位仍为纹理组。源 ID 使用与 E018 相同的 `E018/psf_pairs/v1/` 域、8 字节大端组号及主值的 SHA-256 十进制表示，保留四组开发纹理的共同身份。
- `archive21.replay(cfg, target)` 返回 `(rows, stats)`，rows 为从 trials.csv 解析的 32 个字符串字典，stats 为 summary.json 对象。target 使用单独的复演输出目录。成功后写出 requests.csv、groups.csv、trials.csv、summary.json、receipt.json，已有文件仅接受相同字节。启动方可按 E018 方式导入模块。复演自动启动一个当前解释器的 `-I -B` 串行子进程以满足冻结模块要求，原进程等待，不开进程池。需要 py312 及匹配原冻结环境的依赖版本。
- 总控独立登记 `records/E021/manifest.json`，采用 `lunargs.records.verify_record` 现有模式，outputs 仅为 summary.json 与 trials.csv，rows=32。建议 inputs 覆盖 E021.json、实施协议、冻结代码、冻结与披露全链、proofs.json、raw_tables/tables.json、groups.csv、receipt.json 和本验证器。不能引用非公开运行目录。当前验证器同时要求源文件和环境重新生成的 freeze.json 与公开字节严格相同。

## 精确归档约定

1. 本目录下原样保留 freeze.json、commitment.json、input.json、prediction.json、reveal.json。`records/E021/` 原样保留评分产物 groups.csv、summary.json、receipt.json，另将 groups.csv **逐字节复制**为 trials.csv，避免重排或再次格式化浮点数。
2. `tabular.release(score_folder, HERE/"raw_tables", {"requests.csv": receipt["files"]["requests.csv"]})` 只发布 requests.csv。恢复时核验分片散列、表头、行数、原始摘要和目录清单。
3. 外置 `local/replication/E021/proofs21.zip`。ZIP 内唯一成员 `predictions.jsonl`，由 `00001.json` 至 `13824.json` 的原始文件内容顺序直接拼接。每条为单行 ASCII JSON，末尾恰有一个 LF，不另加分隔符、ID、空行或 BOM。成员按行读取，不解压到磁盘。每行最多 65536 字节，ZIP 和 JSONL 各最多 256 MiB。
4. 本目录 `proofs.json` 保存 asset、zip_sha256、bytes、jsonl_bytes、jsonl_sha256。两个长度均为整数字节数，两个散列均为小写 SHA-256。asset 建议 `proofs21.zip`，同时接受 `E021/proofs21.zip` 与 `local/replication/E021/proofs21.zip`。固定按上述外置路径读取，asset 仅核对标识。ZIP 重新打包会改变外层摘要。

## 复演路径与边界

先核对配置、正式登记、主值承诺、精确输入及预测清单和公开揭示间的绑定，再按披露值从冻结生成器逐组恢复 17 点世界。复演独立构建匿名排序、映射、私有序列化摘要、两档裁窗、小端二进制和输入清单，复算的 input.json 必须逐字节相同。整个过程在内存中完成，不生成新的盲批。

随后检查 ZIP 原字节、JSONL 总摘要和逐条封盘摘要。按每窗重建的原始观测调用 `predict21.recheck`，重算 A 三路并独立核验 B 全部切分和交集，同输入必须同输出。调用冻结的 `score21.assess/group_result/summary` 全量重评分，核对 requests、groups、trials、summary 和 receipt 五个文件的全部字节，最后才写复演目录。快速路径没有调用 B 的优化器去寻找另一份证书。有效证书可以不唯一，优化过程的确定性要靠另一次完整拟合与封盘比较确认。

## 仅开发替身自测

从工作树根执行以下命令。仅用 `bytes(range(32))` 的第 0 组。自测的原始数据、替身归档、评分文件均在内存生成，不需要正式登记、正式披露、原件或外置 ZIP。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -I -B '06_实验与结果/replication/E021/archive21.py' dev-test
```

本次开发自测复原 432 窗，JSONL 共 1247306 字节。包含开发拟合的总耗时约 119.21 s，不代表正式快速复演耗时。封盘 SHA-256 为 `3eecaefe55dad35cc6a070a835d7150bf3135a2ab9c11246f9ec09fd16913e07`，与 [此前隔离演练](RUN21.md) 相同。开发评分收据 SHA-256 为 `0e6b690a6f3e55e5bbe7b79a3f6ea96c6fc5a51e709fc91611f1ea3f08c85994`。自测还拒绝错误资产名、长度、摘要、计数、缺失 ID、错误私有摘要以及 A、B 篡改。另以人工标量表在内存中将分片上限临时设为 1024 字节，6 片恢复后与原表相同，损坏片被拒绝。额外成员、错误成员名、CRLF、缺末尾 LF 四个反例也均被拒绝。未读取正式披露、评分原件或暂存，正式配置、外置资产和文件系统全链由总控登记后另验。
