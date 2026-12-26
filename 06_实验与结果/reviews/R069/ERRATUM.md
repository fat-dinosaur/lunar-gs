# R069 勘误　NAC CDR 的 `UNIT = "Scaled I/F"`

**范围。** `6fc087c` 的 [只读头部审查](sensor_recheck.py) 在 `unresolved PDS3 units` 停止。总控报告两景已签头均为上述单位，`SCALING_FACTOR=3.05185094759972e-05`，无 `OFFSET`，小端有符号整数。通道 A、B 另有指令值 39、77。本次只据总控提供的字段、公开规范和人工替身复核，未打开原件或作业。

**结论。** 原审查漏列了 NAC 月面标定产品的存储单位。此组合对应已经校准、按比例存储的 I/F。沿用先剔无效码、再乘现有系数一次、最后转 binary32 的原算法。没有更改 [正式读取器](../../../05_算法代码/aperture_stage/sensor.py)、求解器、准入、冻结或既有结果。不得再除一次 32767 或另加通道指令值。

## 依据与历史差异

1. LROC 团队 [EDR/CDR Data Product SIS v1.18](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DOCUMENT/LROCSIS.PDF#page=23)（2010-06-09，查阅 LROC 归档卷所附接口文档）§2.2 印刷页 3–4 说明月面 I/F 先乘 32767 再转有符号整数。§3.3 页 21–22 的 `UNIT` 说明把两字节 `Scaled I/F` 与四字节辐亮度区分开。[PDS Geosciences Node 的 CDRNAC 说明](https://ode.rsl.wustl.edu/moon/pagehelp/Content/Missions_Instruments/Lunar%20Reconnaissance%20Orbiter%20%28LRO%29/LROC/Calibrated/CDRNAC.htm) 对同一数据集 `LRO-L-LROC-3-CDR-V1.0` 同样列明该编码方向，二者可能同源。未用 RDR 地形产品的标量定义替代 NAC CDR。
2. 同一 SIS §3.2.2 页 9–11 的旧 **v1.1** 示例把 `SCALING_FACTOR` 写作 **32767**，与所报 v1.9 字段相反。没有核得此次变动的逐版勘误历史。[PDS3 数据字典 Rev F](https://pds.nasa.gov/data/pds4/documents/document_pds3_standards/psdd_rev_F_20080611.pdf) 的 `SCALING_FACTOR`、`OFFSET` 条目给解码关系 `物理值 = 存储值 × 比例 + 偏置`。本次只接受所报 v1.9 的倒数比例，仍拒绝旧示例的 32767。仅凭单位名称无法判定比例方向。
3. 零加项依据本产品明确给出的纯乘编码及无加项的示例。未将这一处理推广为所有 PDS3 影像缺省规则。SIS §3.3 页 20 和 NASA PDS [A 通道](https://pds.nasa.gov/datastandards/documents/dd/all/current/ch67s26.html)、[B 通道](https://pds.nasa.gov/datastandards/documents/dd/all/current/ch67s27.html) 将这两个带前缀的字段定义为 NAC 通道指令设置。它们不进入归档像元解码公式。若另有 `OFFSET` 或 `VALUE_OFFSET` 非零仍须停机。

## 最小修订与验证

- 新增分支只认 `UNIT` 的双引号字符串 `"Scaled I/F"`，大小写及内空格固定，不接受多重单位字段。该分支同时要求比例的十进制数值精确匹配，既有浮点、版本、时间、格式、有效码、原头摘要和正式 `_header` 校验全部保留。旧入口的缺省及原单位分支未改，输出结构和命令不变。
- 报告比例记为 `k`。十进制精确乘积 `32767 × k = 1.0000000000000002524`。`float(k)` 与 `1/32767` 相差一个 binary64 相邻数间距。这里证明的是**当前转换输出逐字节等价**，不主张两个常数在实数或 binary64 下相等，也不消除归档量化误差。
- [回归测试](test_recheck.py) 先在旧版用人工头复现同一停机，再用两景替身核对成功和每景 19 组拒绝项。把 65,536 种有符号 16 位码逐个置于科学列。原实现的 65,520 个有效码（−32752…32767）全部与 `float32(float64(DN)/32767)` 字节相同，其余 16 个均为 NaN。七项测试通过。仓根、PowerShell 7、已激活 conda py312 时运行 `python -I -B -X utf8 06_实验与结果/reviews/R069/test_recheck.py`。
- 原停机保留。总控核准本次外部审查脚本版本后，按[已有命令](README.md#只读回查命令)重验同一作业的两份头部。`explicit_offset=false` 仍如实输出，适用理由仅限上述组合。若仍有不一致立即停机。此次回归未验证真实头部、像元或姿轨，也没有签发实拍许可。
