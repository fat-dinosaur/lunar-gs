# E020 EIMMARTA　独立 RDR 查号与原件保管

**阶段状态　已核齐全部 13 轨实号，并按 364 个连续范围完成原件隔离。** 364 窗全部连续，209 个双帧窗、155 个三帧窗，共 883 帧。3374 个提名键与实号、位置、许可质量字段均匹配，未保留混合段。整件保管只校验版本、范围、长度和 SHA-256。没有开封或评分授权，不涉及高程或预测精度结论。

- [预登记](protocol.md) `b0b82d6`，[13 轨提名与传输界](nomination.md) `591fa8b`。公开几何 `b7c22a4` 的 364 窗、883 帧、3374 点、5648 同帧与 8179 跨帧边已核齐。7601 全轨禁开发。没有修改筛选或计分规则。
- [账本和人工响应验证](ledger.py) `57fb711`，随后只取 [PDS LOLA 官方 FMT](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/label/lolardr.fmt)。1 次 200，26,916 B，无失败。长度、摘要和 18 个许可字段的偏移、宽度、类型、单位、缺测码均核准，见 [format.json](format.json) `f6ffcf6`。元数据与正式测高记录完全分开。
- [交接函数](handoff.py) `5a137a5`，总控使用已有许可元数据生成[四份文本](../eimmart_clock/README.md) `0264d10`，新增网络字节为零。现已[绑定](binding.json) `15e09fc`。对照核验完整有序键和提交摘要。全索引唯一性与 GDS 八列到三列的抽取由持有方核定，本工作树仅复查交接字段与 13 个标签，未访问其缓存。
- [产品范围](scans.csv) 与[元数据锁](metadata_lock.json) `5eca196`。14 次官方文本 200，包括格式表与 13 个标签，共 104,895 B。[短窗收据](scan_requests.csv) 13 次 206，每轨查询一段，合计 16,421 帧、4,203,776 B。两阶段共 4,308,671 B，最小间隔 1590 ms，无重试。查号收据只记许可投影摘要。[逐键表](matches.csv)、[窗口表](windows.csv) 与[查号锁](scan_lock.json) 已由 [pipeline.py](pipeline.py) 离线重新生成并核对一致。
- [整件计划](archive_plan.csv) SHA-256 `c9f0551d3b90a9d257da46e933cde8c037b45885e32aeceb94ae421b8b4e6724`，每窗一个原始连续范围，合计 226,048 B。原件使用同 URL、强 ETag、If-Match、Last-Modified 以及精确闭范围和总长核准，无字段解码。
- [人工单元测试](test_eimmart.py) 7 项和[全规模合成测试](test_batch.py) 1 项通过。后者构造 13 个假产品、883 个自造时钟与 3374 个虚构槽位，模拟 13 次单段查号和 364 次独立取件。全量连接、重新启动、目录精确集合、摘要及无请求重放通过。人工 364 份模拟件共 226,048 B，日志在父层。把日志置入模拟 packets 后验收拒绝。临时文件仅限本树受忽略目录的本次临时子目录，演练结束即清理。没有将虚构字段赋给真实提名。

## 原件锁与公有复查

[整件清单](archive.csv) 与[保管摘要](archive.json) 提交 `5954b7021d2d39a39b1c01fee380a2941a0a0131`。在 `2fdaa9e` 提交查号结果和逐窗精确范围后，`00e741a` 将执行绑定到该提交。[原件请求清单](archive_requests.csv) 364 次 206，共 226,048 B，低于 5,000,000 B。全部阶段累计 391 次响应，14 次 200、377 次 206，390 个相邻间隔最小值 1590 ms，响应体合计 4,534,719 B。没有失败或重复请求。原件仅留在保管树受忽略的 `local/eimmart_rdr/packets/`，集合恰好为登记的 364 个普通 .bin 文件，逐件长度及 SHA-256 全部相符。父层 `local/eimmart_rdr/journal.jsonl` 不在包目录内。不得将父层当成交付根。

[公开复核程序](verify_public.py) 已通过。只核指定 Git 文本、许可投影、版本与精确范围、各级摘要、账本计数和相邻间隔。复核可重建所有权属关系，不能独立证明远端原件内容、已丢弃的混合流或同机历史访问。它不打开保管目录，跨树可单独执行。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B '04_月球数据/eimmart_rdr/verify_public.py'
```

## 人工复查和保管树格式复核

从本工作树根用 PowerShell 7。前两项只需 Git 公开库和 py312。`identity.py` 另需能解析指定几何提交。`official.py` 无参数只核保管树已有的格式表文本及日志，不发请求。所有运行串行。

```powershell
foreach ($file in 'test_eimmart.py','test_batch.py','identity.py','official.py') {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "04_月球数据/eimmart_rdr/$file"
    if ($LASTEXITCODE) { throw $file }
}
```

查号阶段只允许逐帧时钟与命中槽的经纬、FLAG、离轴角。整件阶段只做对象版本、长度与散列。正式包目录固定为本树 `local/eimmart_rdr/packets/`，只接受与计划逐名相同的 364 份 `.bin`。`journal.jsonl`、临时写入和投影文件均在该目录外。查号、保管不授权相对量解码或评分。
