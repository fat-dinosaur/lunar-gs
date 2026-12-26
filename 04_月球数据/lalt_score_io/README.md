# E007　隔离评分端的 SELENE LALT 字节解码器

**状态　仅完成合成验证，未开盲。** [解码器](decoder.py)只接收内存中的不可变对象，没有路径、文件读取、下载、命令行开表或环境开关。[测试](test_decoder.py)只读三份真实 PDS3 标签与公开位置索引，日表表头、数据行、来源凭据及回执全部人造。未访问实际日表、隔离原始目录、测高、量程或影像。没有测高有效率或精度结果。

## 已核定的三日身份

依据 [E007 开发约定](../../06_实验与结果/protocols/E007_开发约定.md)、[公开位置表](../lalt_orbit/track_windows.csv)、[R014](../../06_实验与结果/reviews/R014/README.md) 与各日标签。主仓核对至 `34017c7`。三日的 PDS3 数据集均为 `SLN-L-LALT-4-TOPO-LGT-TS-V2.0`。标签各 9,039 字节，仅第 3–5、10、20、35 行的文件名、指针中的文件名、产品号和行数因日而异。`validate_label` 对每份原始标签的 SHA-256、元数据、基准和字段定义一并核验。

|日期与标签|数据行数|含头记录数|按标签推算字节数|登记行号，闭区间|位置数|
|---|---:|---:|---:|---|---:|
|[20080312](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080312/data/LALT_LGT_TS_20080312.lbl)|77,885|77,886|12,617,532|47475–47527|53|
|[20080629](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080629/data/LALT_LGT_TS_20080629.lbl)|79,235|79,236|12,836,232|70366–70418|53|
|[20080326](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080326/data/LALT_LGT_TS_20080326.lbl)|78,737|78,738|12,755,556|16923–16970|48|

表头占一条 162 字节记录。`^TABLE=163 <BYTES>` 使用一基字节地址，数据行 `r` 从 1 起，零基绝对偏移为 `162*r`。按上表顺序保留 154 个身份，禁止单侧按日期重排或用 42 点小窗替代。`INDEX_SHA256` 和 `ORDER_SHA256` 分别对应 R014 的 LF 版公开表与日期、行号序列。新增 `KEYS_SHA256` 绑定全部五列，逐行用 ASCII `日期,行号,UTC,东经整数微度,北纬整数微度` 加 LF，SHA-256 为 `d72da37439014e2bd40acfc45f871d0964153efae08cd2ff2d5d9eb8431bc27b`。小数末尾省零无影响，不做浮点近似配对。

## 给总控的接口

将 `04_月球数据` 作为模块搜索根。预测进程不得持有测高输入。以下名称均从 [lalt_score_io](__init__.py) 导入，示意仅涉及内存对象。

```python
from lalt_score_io import (
    KEYS_SHA256, DayPacket, Record, Release, Source,
    decode_batch, public_keys, validate_label,
)

keys = public_keys(approved_columns)
receipt = Release(
    task="E007", frame=prediction_frame, reference_radius_m=prediction_radius_m,
    prediction_unit=prediction_unit, keys_sha256=KEYS_SHA256,
    plan_sha256=plan_digest, predictions_sha256=sealed_output_digest,
    witness_sha256=witness_digest, claim_sha256=one_use_claim_digest,
    expected_sources=frozen_sources, requested=frozen_addresses,
)
observations = decode_batch(receipt, keys, packets, records)
```

1. `public_keys` 只收五个字符串组成的记录序列，字段顺序为 `date,row,utc,lon_E,lat_N`。调用方先验公开表版本。`validate_label(day, label_bytes)` 可在不接触日表时核验标签，返回数据行数。
2. `frozen_sources` 是三份 `Source(day, product_id, nbytes, table_sha256, header_sha256)` 的元组。产品号为 `LALT_LGT_TS_日期`。摘要须由独立保管端从可信来源登记。只有标签与位置表散列已在此核定，**本轮没有真实日表或头记录的已核定散列**。缺少可信来源凭据则停止。不能将同一次观测结果复制给预期值。
3. `frozen_addresses` 为已封存的评分地址元组，每项为 `(日期字符串, 一基数据行号整数)`，必须是 154 键的非空有序子集。按预定的全方法统一规则形成，不能按测量质量、残差或某方法成败临时挑选。无获准地址时保持全分母缺失，不启动解码。全量请求也必须明列。
4. `packets` 只含请求涉及的日期，每日一个 `DayPacket(observed, label, header)`。`observed` 由保管端实际核验后传入，类型同 `Source`。`label` 是当日原始标签字节，`header` 是独立核定的首条记录字节。`records` 只含获准的 `Record(day, row, offset, data)`，严格按请求顺序。两者都用元组。`data` 为 162 字节，可将下表以外的字节置为不透明占位符，必须保留原偏移。建议评分入口仅交付零基切片 `[10:67]`、`[102:138]`、`[160:162]`，其余置空字节，避免多余字段流入评分进程。
5. `decode_batch` 先核全批回执、标签、来源、行宽、偏移、UTC 与经纬，再解析任何科学字段。返回与全分母同序的 154 个 `Observation`。未请求项为 `issues=("not_requested",)`，数值均为空。结构或身份矛盾抛 `Rejected`，不返回部分结果。禁止改偏移、试不同单位或从失败行反推替代读法。

**权限边界。** 纯解码器只能检查回执格式、已知常量和相互一致性，不能认证签发者、重算整表摘要、证明某个字节串来自指定偏移或防止回执重放。应由独立入口在任何受限字段交付前核验不可变计划、全量预测与失败清单、独立签收、准确请求集合、字段白名单和源文件绑定，持久且原子地占用一次评分机会。拒绝错序、缺件、串用缓存和重复领取，出错不自动重试。不得给预测进程回传测量或诊断。详见 R014 第四节。

## 字段、基准和质量含义

|一基字节|标签定义|处理|
|---|---|---|
|11–34|UT，TIME，24 字节|发射 UTC。去两侧 ASCII 空格后与索引中的毫秒文本逐字符相同，日期一致|
|35–46、47–58|LONGITUDE、LATITUDE，F12.6，度|东经、月心北纬。逐项精确至 1 微度，偏一个末位即拒绝|
|59–67|ELEVATION，F9.3，km|带符号十进制转整数米。直接使用相对月心参考球的径向高程，不减第二次参考半径，不另加量程改正|
|103–116、117–127、128–138|LALT 方向余弦 X、Y、Z，F14.6、F11.6、F11.6|只核分量、模长，计算无符号指向轴与当地径向的夹角|
|161–162|13 列共占 160 字节，余 2 字节|本实现严格要求 CRLF，实表情况待核|

标签第 39–47、96–106 行给出 DE421、Mean Earth/Polar Axis、重心球半径 1737.4 km。预测必须声明 `MOON_ME_DE421`、整数 `1737400` 与 `m`。F9.3 的米级记数步长不等于测高精度。TI、航天器位置、量程和量程改正均不解析。若外部方案需要量程推算足迹直径，应先另行登记字段、理由和测试，当前接口不提供。

- 数值空白或纯星号返回缺失或溢出诊断，保留身份。未知文本、非有限数、位数漂移和非法十进制整批拒绝。超过预定 ±11 km 记 `outside_planning_band`，保留解析值供独立记录，不把规划包络当有效性判据。
- 方向分量须在 [−1,1]，模长容差为 `√3×10⁻⁶`，假设六位小数截断时各分量至多差一个末位。异常或缺失则不输出夹角。正常时用 `acos(|d·u|/‖d‖)`，`u` 为当地径向单位矢量。该角不代表飞行器姿态质量、离轴指令或地表坡面入射角。未校验航天器位置与激光交点闭合。
- **三份标签均未列出单点质量位、姿态有效位、完整姿态或数值缺省码。** `instrument_flag` 恒为 `None`。`issues` 记录本地格式和几何检查，空元组仅表示未触发已实现的诊断。不能宣称仪器质量合格，也不把数值 0 或任意猜测的哨兵当作缺省。需要官方标志才能成立的评分在取得依据前应停止。

## 未核定的实表布局与验证

首条记录的实际列名、间隔、行尾，UT 的第 24 字节，59–67 的实际对齐和小数位数，103–138 的实际边界、精度与方向正负，以及空值表示均未在真实行上核验。标签没有给出头记录的逐字文本。本实现要求事先批准的头摘要、可打印 ASCII、含字母且无数据时间戳，不猜列名顺序。实际格式不符时只报告版本或布局失败，不移动字节重试。

在专属工作树根用 PowerShell 7 运行合成测试。

```powershell
Push-Location '04_月球数据'
try {
    & 'D:/conda/miniconda3/Scripts/conda.exe' run -n py312 python -B -m unittest -v lalt_score_io.test_decoder
    if ($LASTEXITCODE) { throw 'decoder tests failed' }
} finally { Pop-Location }
```

实测 15 项通过。覆盖三日标签互换、改单位与基准、伪造来源、表头、行宽、错一行或一字节、UTC 和微度错配、缺省与溢出、方向余弦、部分请求、最后一行身份错误时零科学解析及未用列的非 ASCII 哨兵。测试依赖主仓三份 `local/lalt_sites/日期.lbl` 与公开索引。没有真实行样本通过这一验证。
