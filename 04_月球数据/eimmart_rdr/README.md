# E020 EIMMARTA　独立 RDR 查号与原件保管

**阶段状态　仅提名、格式表及全流程人工演练完成。** 实际数据段请求 0 次，真实查号 0 轨，真实原件 0 份。不能用本阶段认定任何 RDR 质量、记录号、预测或地形结果。后续需补齐[交接条件](handoff.md)。

- [预登记](protocol.md) `b0b82d6`，[13 轨提名与传输界](nomination.md) `591fa8b`。公开几何 `b7c22a4` 的 364 窗、883 帧、3374 点、5648 同帧与 8179 跨帧边已核齐。7601 全轨禁开发。没有修改筛选或计分规则。
- [账本和人工响应验证](ledger.py) `57fb711`，随后只取 [PDS LOLA 官方 FMT](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/label/lolardr.fmt)。1 次 200，26,916 B，无失败。长度、摘要和 18 个许可字段的偏移、宽度、类型、单位、缺测码均核准，见 [format.json](format.json) `f6ffcf6`。元数据与正式测高记录完全分开。
- [交接函数](handoff.py) `5a137a5`。上游六列位置表不含逐键 GDS flag/off。全量索引加最短查号需 30,801,284 B，超过合计 30 MB。等待有权持有方交接绑定原来源的有序质量表、官方定位表和对应证明，或核准等价来源。不得自行读取其他 local。未补齐前 [pipeline.py](pipeline.py) 的 `SOURCE` 为空，正式绑定及传输会停止。各级重放需绑定前级公开提交和摘要，`PRECEDING` 暂无真实条目。
- [人工单元测试](test_eimmart.py) 7 项和[全规模合成测试](test_batch.py) 1 项通过。后者构造 13 个假产品、883 个自造时钟与 3374 个虚构槽位，模拟 13 次单段查号和 364 次独立取件。全量连接、重新启动、目录精确集合、摘要及无请求重放通过。人工 364 份模拟件共 226,048 B，日志在父层。把日志置入模拟 packets 后验收拒绝。临时文件仅限本树受忽略目录的本次临时子目录，演练结束即清理。没有将虚构字段赋给真实提名。

## 复查

从本工作树根用 PowerShell 7。前两项只需 Git 公开库和 py312。`identity.py` 另需能解析指定几何提交。`official.py` 无参数只核保管树已有的格式表文本及日志，不发请求。所有运行串行。

```powershell
foreach ($file in 'test_eimmart.py','test_batch.py','identity.py','official.py') {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "04_月球数据/eimmart_rdr/$file"
    if ($LASTEXITCODE) { throw $file }
}
```

查号阶段只允许逐帧时钟与命中槽的经纬、FLAG、离轴角。整件阶段只做对象版本、长度与散列。正式包目录固定为本树 `local/eimmart_rdr/packets/`，只接受与计划逐名相同的 364 份 `.bin`。`journal.jsonl`、临时写入和投影文件均在该目录外。查号、保管不授权相对量解码或评分。
