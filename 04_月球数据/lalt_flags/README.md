# E007　同日 TI 与激光状态诊断

**封存已完成，未开盲。** [事先约定](PLAN.md) 已先提交为 `c7ec9e7`。本专题只核了三份 RD v1.0 标签文字、接收长度与摘要，状态逻辑仅用自造字节测试。未重新打开 RD 表体，连首条表头也未查看。未接触实际 TS、影像、高程、量程、TI 或发射状态。下文没有真实匹配率、正常率或可用点对数。

## 封存交接

[目录与摘要](catalog.py)保存产品卷、标签 SHA-256、接收字节数、接收流 SHA-256、日表行数和目标范围。日期沿用 E007 顺序。参考主仓 `7a802c1` 的 `03_参考文献/LALT多日控制/标签核查.md` 第 9–27、71–73 行及 `README.md` 第 28–30 行。三份 7,079 B 标签的摘要均与已有登记一致。

|JAXA 原标签|卷号|RD 数据行|TS 登记行数|RD 接收字节数|TS 目标行，含两端|
|---|---|---:|---:|---:|---|
|[20080312](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-3-range-v1.0/0000/data/LALT_RD_20080312.lbl)|0000|77,887|77,885|12,617,856|47475–47527|
|[20080629](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-3-range-v1.0/0001/data/LALT_RD_20080629.lbl)|0001|79,235|79,235|12,836,232|70366–70418|
|[20080326](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-3-range-v1.0/0000/data/LALT_RD_20080326.lbl)|0000|78,738|78,737|12,755,718|16923–16970|

本机交接位置是 **09 专属工作树根** 下忽略的 `local/lalt_flags_raw`。正式对象名为 `LALT_RD_日期.lbl` 与 `LALT_RD_日期.TAB`。只认以上白名单，不扫描目录或取部分文件。原件不随 Git 进入主仓，也没有复制到共享目录。预测端不得挂载该目录。

三次首次标签请求因客户端流不支持读超时属性而在应用接收 0 B 时停止，空的 `.lbl.part1` 不作输入。改为可取消的顺序读取后，三份标签各重试一次。关闭重定向和自动解压，核对标签后才接收三个表体，每个只请求一次，接收时按块累加长度、计算 SHA-256 并原样写入新文件。表体共 **38,209,806 B**，成功正文含标签共 **38,231,043 B**。连首次标签请求按每次 64 KiB 计，正文预算占用上界为 38,427,651 B，未计量传输层开销。未执行落盘后内容复查。接收流摘要是本地身份记录，不能代替独立的发布方表体校验。

## 字节规则与边界

三份标签第 1–38 行均指向同日产品，数据集 `SLN-L-LALT-3-RANGE-V1.0`，`PDS3` 和定长 ASCII，11 列。`START_TIME`、`STOP_TIME` 为 `UNK`。第 39–59 行给出日别与 TI 定义，第 132–160 行给出状态。除日标识与行数外，三份标签逐行相同。TS 的行宽沿用 `968b082` 的标签核查。

两表均为 162 B 一条，首条为头记录，第一条数据从一基字节 163 开始。数据行 `r` 从 1 起，行首零基偏移 `162*r`。仅接收以下投影，外部读取器须保持行序且核定源产品、标签、头记录、偏移、长度与散列。**本模块拒绝将完整记录当作 TI 或状态切片。**

|产品和字段|一基闭区间|行内零基切片|解释|
|---|---|---|---|
|TS 和 RD 的 TI|1–10|`[0:10]`|I10 主星发射计数，去两端 ASCII 空格后只认数字，前导零无影响。不推出秒率|
|RD `LALT_ALTERNATIVE_PPS`|56–59|`[55:59]`|未用伪秒脉冲的明确码为 `NON`|
|RD `LALT_START_MODE`|60–63|`[59:63]`|正常起计明确码为 `NML`|
|RD `LALT_THRESHOLD_LEVEL`|64–67|`[63:67]`|`LO` 为 5 mV，`HI` 为 25 mV|

RD 三状态合计 12 B，原样保留。后两列标签写 `ASCII_REAL` 但说明为字母码，按定宽原字节核码，不转浮点、不自动大写。只接受两侧空格，空白、数值、其他拼法或未列明的异常码均报未知，保留对应原因。标签没有列出具体的伪秒脉冲启用码或异常起计码，不能把未知字母自动解释成某次故障。实际字节布局、缺省码、计数方向和复位历史仍未核实。

## 给总控的内存接口

以 `04_月球数据` 为模块搜索根。[包入口](__init__.py)与[诊断实现](flags.py)没有文件、网络、环境开关或开盲命令。以下变量均由已获准的独立评分入口在内存中提供。

```python
from lalt_flags import DAYS, CounterColumn, Segment, StatusBytes, align, diagnose, label_matches

# Outer custodian verifies label_matches(day, rd_label) and DAYS[day] receipts.
ts = CounterColumn("LALT_LGT_TS_" + day, ts_ti_column)
rd = CounterColumn("LALT_RD_" + day, rd_ti_column)
links = align(day, ts, rd, certified_segments)
addresses = links.requested_rd
report = diagnose(links, authorized_status_slices)
```

1. 先执行 [R014](../../06_实验与结果/reviews/R014/README.md) 的预测签收与一次性评分占用。正式方案需单独授权两表的完整 TI 列与唯一命中记录的 RD 三状态。若取列权限或 TI 段证据不足，报告未知，不扩大权限。上一次高程接口会屏蔽 TI，不得从已遮蔽的行恢复计数，也不能反向给预测端注入状态。
2. `ts_ti_column`、`rd_ti_column` 分别是按原始顺序排列的全日十字节元组，不含表头。仅用 154 个目标 TI 不能排除表外同号。缺表可传 `None`。`certified_segments` 是 `Segment(ts_first, ts_last, rd_first, rd_last)` 元组，两侧一基闭区间分别无重叠、无遗漏覆盖全天，由保管端独立证明每对区间属于同一计数段。不能拿行数差自动构造段。无证据传空元组，所有目标报告 `segments_unverified`。
3. `align` 在同日、同一已证段、整数 TI 三项同时相符且两侧均唯一时才给出 RD 行号。段内倒退或不可解析计数会使该段唯一性无法核实。重复计数单列，不取首条，不按行、时间、最近邻或常数偏移补配。明确分段后同号不跨段配对。未登记日属于调用错误。保留 `links.notices` 和每个目标的 `issue`。
4. `requested_rd` 给出需要核对的唯一命中地址，不授予读取权限。评分端与真实许可求交，只交回 `StatusBytes(day, rd_row, ti_bytes, codes_bytes)` 元组，每项来自同一 RD 行的 10 B 和 12 B。可以空缺。`diagnose` 重新核 TI，报告重复、缺失、多余地址与切片错误，按原 TS 顺序返回 `pulses`、`pairs`、`notices`。不修改任何分数或分母。
5. 仅构造原 TS 相邻对，不跨被拒点。`status_ok=True` 要求同证段、端点都为 NON/NML、门限同为已知码、RD 行也相邻。已证段内明确的 LO/HI 差异报 `False`。其他不确定情形为 `None`。若 RD 中间还有一发，端点门限相同也可能发生切换后恢复，故记 `rd_gap`，不追加读取。不能据此判定同一连续定轨弧或姿态处理段，UTC、空间距离、平台事件和 `continuity_ok` 仍由外部方案分别核验。当天没有 RD 时也不删除 TS 目标。

## 验收

在工作树根用 PowerShell 7 运行[合成反例](test_flags.py)。不需真实产品或网络。

```powershell
Push-Location '04_月球数据'
try {
    & 'D:/conda/miniconda3/Scripts/conda.exe' run -n py312 python -B -m unittest -v lalt_flags.test_flags
    if ($LASTEXITCODE) { throw 'flag checks failed' }
} finally { Pop-Location }
```

12 项通过。模拟与标签等长的三日计数列，共保留 154 个目标和 151 个原始相邻位置对。反例含同长度错位、偏移变化、重复、缺失、倒退与分段复位、跨日错配、门限切换、中间额外发射、未知字母和非许可列哨兵。所有结果只验证程序行为，未确认实际 RD 对应关系或可用率。
