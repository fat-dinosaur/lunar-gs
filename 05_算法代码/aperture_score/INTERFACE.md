# E022 实测评分交接

整合树把 `05_算法代码` 放入模块搜索路径。包名 `aperture_score`，单进程单 CPU 线程。只消费经总控独立核定的 E022 新臂回执、压力表和 09 的内存相对量。无文件夹扫描或数据入口，不调用交付器，不负责签收、授权、占用及最终写盘。公开固定输入只有 E022 协议和 EIMMARTA 水平设计。依赖同树 `eimmart_score`、`jackson_channel`、`jackson_shift` 与 NumPy。本包并非实测放行。

```python
import aperture_score as score

score.validate_protocol(spec)  # E022.json 解析对象
eligible = score.eligibility(rows)
check = score.rehearse(rows, tables_by_station, extension=extension)
# 总控另行签收并保证人工主门通过、身份、审批和本批唯一占用。
# records 为 09 的一次性交付返回值。以下步骤不再访问交付器。
files = score.evaluate(rows, records, tables_by_station,
                       primary_pass=primary_pass, extension=extension)
manifest = score.audit(files)
# 下游只落盘核验后的 files，不保存 records 或压力原数组。
```

- `rows` 为 364 个已签回执的 list，按公开 centers.csv 原序。沿用 E020 的 binding、result、center、spots、same_edges 和 files，目标试验为 E022，来源身份 E020。由外层保证封盘、独立审查、作业摘要及门禁摘要绑定，评分器重验计量字段、原序和压力摘要。不得以旧实拍或人工五例替换。若新影像层另有字段约定，以整合前双方确认的公开接口说明为准。
- `eligibility(rows)` 返回原点序 3374 键的 `dict[local_id,bool]`，仅取 fixed.point_full。接收 `aperture_delivery.extract` 的原序四字段列表 `window,local_id,relative_mm,reason`。也接收完整 `local_id` 映射，值为相对 int 毫米或 None，或含 `relative_mm,reason` 的记录。优先保留原因。禁读点只能为空，已允许的空读数保留缺失。每窗首个有效值须为整数 0。禁止绝对半径、丢键、补读或附加私有字段。
- `tables_by_station` 是键为 `"001"..."364"` 的内存映射。每个值为四项 NumPy 数组映射 `key,axis_m,disc_m,full`，与回执 pressure.npz 数组摘要相符。顺序为斑、十法、南、东。原包字节、签收与摘要由外层先核，评分侧不读文件。支持按站只读映射，不许可评分时改变内容。零位、节点计数、嵌套和边界误差额同时核对。
- `primary_pass` 与 `extension` 必须为外部独立核验后的 Python bool，分别是原六法和十法的 E022 人工准入。前者非真拒绝正式报告。后者为假时十法全部降为诊断，不改变六法结论。预演调用不产生放行凭据，空参照与全部允许人工参照均走完整计算。
- `evaluate` 返回 `dict[str,bytes]`。固定文件为 `summary.json,channel.json,horizontal.json,contrasts.csv,strata.csv,report.md,audit.json`，仅有汇总、轨级统计、敏感性和报告审计，不写逐点读数、逐边参照、误差或原数组。返回前先作内部一致性与完整性复核。`audit(files)` 再查项目、计数、数值、交叉表和摘要，返回审计清单。外层负责独立锚定清单、落盘及防覆盖。
- 低层核对可用 `score(rows,records,extension)`，仅返回 E022 的 `(summary,strata)` 两项，另有 `channel_summary(rows,records)`、`shift_summary(rows,records,tables_by_station)`。这些数学接口不授予正式发布资格。主分为同帧 D5 的 common6 上 R(prior)−R(gs)。水平压力的十项全部在 common 上计算，包括 prior 对 gs，严禁把这个零位改写为主分。
