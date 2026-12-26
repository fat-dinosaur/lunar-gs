# E007　向独立评分入口交付激光状态

[入口](__init__.py)提供 `flags(ts_tables, rd_tables, rd_labels)`。只在总控完成预测签收、TS 全表身份核验及一次评分占用后调用。该层没有文件、网络、日志、环境开关或授权入口。开发和测试只用人造字节，没有打开真实日表、影像或预测档。

## 调用契约

将 `04_月球数据` 加入模块搜索根。依赖同级 [lalt_flags](../lalt_flags/README.md) 的 `b4e6070` 版本。主仓核对至 `cfbae92`，该依赖内容相同。

```python
from lalt_delivery import SourceError, flags

pulses, pairs = flags(ts_tables, rd_tables, rd_labels)
```

三份输入都是原生 `dict[str, bytes]`，依次为完整 TS v2 日表、完整 RD v1 日表、对应 RD 原文标签。键和插入顺序须均为 `"20080312"`、`"20080629"`、`"20080326"`，不能在一侧按日期排序。不原地修改任何输入。返回两个可直接 JSON 序列化的字典列表。每个列表均按日、按原始 TS 数据行号排列。

|日|TS 行号，含首末|光斑数|原始相邻对数|
|---|---|---:|---:|
|20080312|47475–47527|53|52|
|20080629|70366–70418|53|52|
|20080326|16923–16970|48|47|
|总计||154|151|

- `pulses` 每项含 `day, row, ti, rd_row, pps, start_mode, threshold, notices`。`row` 为一基 TS 数据行，`ti` 是整数计数，不能解析则为 `None`。`rd_row` 是唯一命中的一基 RD 数据行，不能确认则为 `None`。仅明示 `NON`、`NML`、`LO` 或 `HI`，其余状态输出 `None` 与原因码。没有回传未识别的原始字串、其他字段或字节。
- `pairs` 每项含 `day, row, next_row, status_ok, notices`。用 `(day,row,next_row)` 对齐，永不跨日、跳行或按结果重排。两个 `notices` 均为字符串列表。`status_ok` 为三态，调用端请分别用 `is True`、`is False` 和 `is None`，不得把未知并入已知异常。

## 核验、配对与失败

1. [适配器](_adapter.py)先核完三天来源，再提取第一项 TI。用[固定目录](../lalt_flags/catalog.py)中的接收长度与 SHA-256 检查 RD 全表，核对当日 RD 标签原字节的长度和 SHA-256。摘要计算只将 RD 视为不透明字节。TS 只检查当日预期长度与头记录格式，**TS 全表摘要、日期归属、UTC 和经纬身份仍由外层负责**。两种头记录要求 160 个可打印 ASCII 字节及 CRLF，含字母且不含数据时间戳样式。未在实表验证列名或行尾。身份、类型、长度、头格式或指纹失败抛 `SourceError`，不返回部分结果。拒绝后不允许放松检查或重新占用评分。
2. 每行 162 B，第一条为头记录，数据行 `r` 的零基起点为 `162*r`。仅向 [align](../lalt_flags/flags.py) 交付两表全日按原序的行内 `[0:10]`。以整日为单段作保守的计数一致性检验，两条计数序列必须各自非递减且可解析。仅在两侧同日 TI 均唯一时匹配。无计数重置证据时也不认定生产轨道弧或姿态段连续。日内倒退或坏 TI 可能掩盖重复，整日状态记未知，不猜测子段，不影响其他日。重复计数只影响有关命中。缺少命中不取最近行。
3. 仅在命中的 RD 行重核 `[0:10]` 并读取 `[55:67]`，按 4 B 分解为伪秒脉冲、起计、门限。严格采用已登记码。原连续 TS 对同时满足两端 NON、NML、已知门限相同及 RD 行相邻时记 `True`。同段两端明确 LO/HI 不同时记 `False` 并报告 `threshold_changed`。其他不能确认的情况为 `None`，包括相同门限之间出现额外 RD 发射的 `rd_gap`。该层不判断姿轨连续性，不删点、不修改高程评分。
4. 日期、计数或状态异常通过对应记录报告。重复或缺失计数可见 `ts_duplicate_ti`、`rd_duplicate_ti`、`rd_no_match`。不能核实状态可见 `pps_unverified`、`start_unverified`、`threshold_unverified`。受影响的点对保留左右端原因，整段异常附带具体计数诊断。仅日期键或顺序不符等来源错误才使整个来源批次失败。

## 自测

从专属工作树根执行。无需缓存。测试进程中短时替换人造对象的预期摘要，调用结束自动恢复。正式函数只有三个参数，不能传入替代散列。

```powershell
Push-Location '04_月球数据'
try {
    & 'D:/conda/miniconda3/Scripts/conda.exe' run -n py312 python -B -m unittest -v lalt_delivery.test_delivery
    if ($LASTEXITCODE) { throw 'delivery tests failed' }
} finally { Pop-Location }
```

[10 项反例与接口测试](test_delivery.py)核对全长人造日表的顺序和 JSON、摘要与头格式错误、末日错误提前拒绝、等长错位、缺失和重复 TI、计数复位、未知码、门限切换、未授权列哨兵，以及不输出字段内容。没有真实匹配率或可用率结果。
