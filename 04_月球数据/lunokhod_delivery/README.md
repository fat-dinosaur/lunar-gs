# E008｜LOLA 留出读数的封闭交付

**当前状态为未授权。** 本目录只提供公开元数据核验、内存接口、人工替身测试与拟发布表定义。没有读原始存档、真实 RDR、影像、正式模拟或预测，没有发起读数或发布。没有测高值、有效率或精度结果。[原封存协议](../lunokhod_rdr/protocol.md)的 `score_authorized=false` 保持原状。

本批固定为 LUNOKHOD2_2 双右 `M1113965174RC`、`M1113986482RC` 所在留出区，8 轨、219 个中心、612 个激光发射帧、1,266 个提名光斑。**1,266 是光斑数，绝非 1,266 次独立发射。** 可评价范围只到同帧局部径向差分的一致性。

## 总控接入与二次确认

[逐窗清单](requests.csv)按[窗口账本](../lunokhod_rdr/archive.csv)顺序列出 219 项待确认范围，全部为 `pending`。以 `site` 连接账本中的产品、URL、文件、首末字节和原 SHA-256，以[键表](../lunokhod_rdr/key_index.csv)核对点。`spot_masks_hex` 按记录号递增，用竖线分开，每个掩码第 i−1 位代表槽位 i。例如首窗两个 `0x0c` 各允许 3、4 号，其他槽位均禁止。表只供复核，修改该表不能授权。总控可将 219 项作为一个精确范围整体确认，不支持开子集试读。

| 待确认事项 | 必须明确的范围和失败处理 |
|---|---|
| 预测及资格封存 | 两景和所有方法版本、预测包摘要、冻结规则、代码环境、97 km 隔离及泄漏审查、全部键的支持和失败标记。未完成盲态预测及审查，不打开原件。缺预测也保留键，由总控预下注明是否只作失败登记。 |
| 单次受控读取 | 总控另行取得持久授权，逐字节绑定下述请求。仅准在独立评分环境打开 219 个指定旧窗口，共 156,672 字节，核验全段摘要，复核 MET 及经纬，只读合格键的 `RADIUS_i`。不得拿访问公共档案的通用权限代替本次授权。 |
| 解释与评分 | 事前确认 V1.04 小端、单位、缺失码、DE421 ME、参考半径、端点与足迹、判废条件、共同支持、主次指标及报告权限。对只有位置筛选证据的点，是否足以评价须在开封前明确。主端点失效时不允许改分母。 |
| 超范围与重试 | 补档、重取、换核、换版、扩点、改字节序、另读质量位或回波、任何复跑和局部重试均不在本接口权限内。失败先归档，不沿用旧凭据。变更须另立范围，重新审查盲态是否仍成立。 |
| 持久化或外发 | 内存结果的存放位置、保留期、接收人、逐点或差分表及公开统计均须另核准。本方案不写实值文件，不提供原件路径、联网、重建、评分、上传或自动发布入口。 |

### 两阶段调用

在已核验的项目版本中，将 `04_月球数据` 作为 Python 导入根。下例是调用约定，变量由独立总控提供，不包含凭据、读盘入口或开封示例数据。

```python
from lunokhod_delivery import prepare, Eligibility, Seal

reader = prepare()  # 只读既有公开文本
rows = tuple(Eligibility(p.key, p.site, sealed_flags[p.key]) for p in reader.spots)
seal = Seal(predictions_sha256, rules_sha256, implementation_sha256, run_id)
request_bytes = reader.request(seal, rows)
# 总控独立验封、核对授权和防重放记录，批准后才可向隔离执行端交付内存对象
result = reader.deliver(seal=seal, rows=rows, receipt=receipt_bytes,
                        verify=trusted_verifier, packets=window_tuples)
```

1. [registry.py](registry.py) 复用 [freeze.contract](../lunokhod_rdr/freeze.py)，检查固定公开文本、旧读数器、[产品表](../lunokhod_rdr/products.csv)、[逐窗范围](../lunokhod_rdr/windows.csv)、[位置](../lunokhod_sites/points.csv)、[边](../lunokhod_sites/edges.csv)和审计摘要。文本仅规范化 CRLF 为 LF。实际原件一律不得规范化。交叉核对轨号、产品、标签版本、记录号、窗口大小、时刻、点键和各边类每轨权重 1/8。启动时元数据不可信则拒绝建立读取器，不猜测名单。已绑定计划的 SHA-256 为 `df8d7d59e89c2bce20a97cea517de515536792e6ae92dd0ea6b7bd20d9434f78`。
2. [delivery.py](delivery.py) 的 `request` 和 `deliver` 只处理内存。资格表按 `reader.spots` 即 `key_index.csv` 的顺序，不能直接沿用上游 `points.csv` 的行序。外部总控先验完整名单、查重和摘要，禁止将重复键静默压成字典。`rows` 为不可变元组，`flags` 为排序去重的原因字符串元组。空元组必须表示按冻结规则核准，不能默认填空。三个摘要均为 64 位小写十六进制，分别绑定预测包、规则、实际执行实现及环境，`run_id` 每次唯一。
3. `request` 返回排序键、无空格的 ASCII JSON，含固定读数范围、计划摘要、封存信息、完整资格表摘要、基准和私有输出限制。总控须独立验证档案前置授权及封存的实际内容和顺序，持久记录授权人、用途、精确请求摘要、签发和到期时间、撤销及一次性消费状态。由总控在打开原件前原子保留本次执行权，再注入受信的纯函数 `verify(request_bytes, receipt_bytes)` 验证同一份授权凭据。仅接受严格的 `True`。未提供、失配、异常、非布尔返回均拒绝。
4. 纯函数不接触授权系统，不能独立证明签发人、持久性、时间先后、防重放或真实预测内容。**不得接受数据提供方自带的验证函数、恒真回调或测试凭据。** 本次没有实现或签发实际授权。`packets` 限[账本](../lunokhod_rdr/archive.csv)原序的 219 个 `(file, bytes)` 二元组组成的元组。批量校验前不要按调用者给出的路径读文件。总控仅按白名单交接，完成后回收隔离进程，不在日志中序列化返回对象或异常现场。

## 原记录与失败语义

依据 [1455055 已核验的格式摘要](../lunokhod_rdr/audit.json)及[字段检查](../lunokhod_rdr/labels.py)，本批 PDS3 `LRO-L-LOLA-3-RDR-V1.0` 的产品版本 V1.04、软件 5.0、发布日期 2014-09-15。每条记录 256 字节、66 列。原 DAT 中记录 r 的起点为 `256 × (r−1)`，窗内基址 `b = 256 × (r−first_record)`。记录号 r 和槽位 i 从 1 开始，偏移从 0 开始。下列均为 4 字节小端整数，LSB 指低字节在前。

| 用途 | 窗内偏移 | 判定 |
|---|---|---|
| 时钟 | b、b+4 | MET 秒为有符号，tick 为无符号，逐键整数全等 |
| 水平定位 | b+40i、b+40i+4 | 有符号 10⁻⁷ 度，东经和月心北纬整数全等 |
| 唯一新增科学量 | b+40i+8 | 有符号 `RADIUS_i`，月心到光斑质心，单位 mm。槽 1–5 在单帧内偏移分别为 48、88、128、168、208 |

[NASA SIS V2.2 §2.4.4 与第 12 列示例](https://science.nasa.gov/wp-content/uploads/2024/01/lola-rdrsis.pdf#page=20)采用 MSB，示例缺失字样为 4294967295。具体批次须用当时产品指向的 `lolardr.fmt`，其既有 SHA-256 为 `62855a2463d09e53a198cf06ccb22726d20ca5999a872da02bb93e290688505f`，登记为 LSB、有符号 −1。同一全 1 位型按有符号解释即 −1。此处理以已核验元数据为限，本轮未打开格式原件。发现来源版本或字节序不符时停下，不用数值大小试选字节序。

- **整批先验**　全部窗口的名称、顺序、不可变字节类型、长度与原 SHA-256 通过后才核对全部时钟与经纬。最后一个点不符也不能读第一个半径。全段哈希只用于完整性，未获准解析其他槽位、质量、量程、能量、回波、等位面或姿轨字段。
- **逐键判定**　只有合格键按窗内基址切出原样 256 字节，恰调用一次旧 [`read_radius_mm(record, spot=i)`](../lunokhod_rdr/score_memory.py)。各槽上限依次为 33、7、612、612、2 次。满额 5,064 字节科学字段，剩下 1,794 个槽位不解码。−1 标为 `radius_missing`，其他非正值标为 `radius_nonpositive`。正值只表示该列可读，不能推出有效回波。未知读取器错误整批遮蔽已有值。
- **资格与传播**　历史[预筛代码](../new_region/report.py)曾用低位及 TDC 掩码 `0x4ff`、GDS 标志和离轴 ≤2° 等条件。本批没有重读原质量位。外部资格标记可为 `prediction_missing`、`prediction_invalid`、`support_incomplete`、`upstream_ineligible`、`metadata_unverified`、`quality_unresolved`、`quality_rejected`、`registration_failed`、`excluded_by_sealed_rule`。有任一标记保留该点但不读其半径。若旧筛查不足以确定资格，传入未决标记，不能从正半径臆测质量。
- **结果**　`stop` 非空为整批失败。已建立可信名单后，授权、名单或档案冲突均按原 1,266 个键及 2,579 条边返回空值和原因。身份不可信的来表不采信其自带标记。`stop is None` 仍须检查每行及 `same_complete`、`cross_complete`。点的 `height_mm = RADIUS_i − 1737400000` 仅供私有内存使用。边保留 `edge`、`flags_a`、`flags_b`，任一端失败则 `delta_mm=None`，否则为 B−A 的整数毫米差，0 合法。不得删边、补点、变权或用完整子集替代预定主结果。
- **主次分开**　同帧 696 边覆盖 219 中心全部键，缺一键即完整主检验失败。跨帧 1,883 边覆盖 215 中心、1,258 键，单独诊断。按原 `1/inv_weight` 权重，两类各自每轨 1/8。共享端点不独立，三点三边最多两个独立差。整批停止时不交付部分数值。单键失败时，其他合格键只供隔离内存留痕和已授权诊断。

## 时间、基准与系统误差

[PDS 产品说明的 Processing 段](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=LRO-L-LOLA-3-RDR-V1.0)区分发射、接收、MET、UTC 与 TDB。沿用整数 `(orbit,record,spot)` 及 `(met,tick)` 绑定，`MET = met + tick/2³²` 秒。不能用截断 UTC、近邻时间或坐标重新配点，不能把 tick 当有符号或 LROC 的 1/65536 秒。既有[产品表](../lunokhod_rdr/products.csv)中相邻入选帧的 MET 和 UTC 增量差最大 0.9797 µs，只支持时序自洽，未独立重建 SCLK 或核验重置。激光轨在 2009–2011 年，双右摄于 2013 年，各自按自身历元定位。

按[独立性审查](../lunokhod_independence/README.md)两端名义上同用月心 DE421 ME。预测若为局部直角坐标，须先转月固三维取模，按相同参考球和预定足迹比较，不能把切平面 z 或等位面高直接当成径向高。时间偏差经沿轨速度形成位移，位移与坡度耦合可转化成高差偏差。同帧差能消去帧内相同的加性零点，仍受通道间偏差、指向、光斑、姿轨变化、局地斜率以及潮汐约定影响。两链共享重力模型谱系和历史标定背景。不能据此声称绝对独立精度。

## 来源、引用与最小公开表

[NASA PDS 数据集卡](https://pds.nasa.gov/ds-view/pds/viewDataset.jsp?dsid=LRO-L-LOLA-3-RDR-V1.0)的推荐引文为 Neumann, G. A., *2009 Lunar Orbiter Laser Altimeter Raw Data Set*, LRO-L-LOLA-3-RDR-V1.0, NASA Planetary Data System, 2010，[DOI 10.17189/1520652](https://doi.org/10.17189/1520652)。引文题名含 Raw，本批实际是已校准定位的 RDR。勿混用 EDR 或 PDS4 的 DOI。依 [PDS3 引用指南 Case 1](https://pds.nasa.gov/datastandards/pds3/citing-pds3-data.shtml)，正文引数据集，附录列 8 个 PRODUCT_ID。全名见[逐窗清单](requests.csv)的 `product_id` 列，原标签 URL、版本和摘要见[产品表](../lunokhod_rdr/products.csv)。

[NASA Open Data 该数据集](https://data.nasa.gov/dataset/lro-moon-laser-altimeter-3-rdr-v1-0)的 License 为 `us-pd`。[PDS Geosciences FAQ](https://pds-geosciences.wustl.edu/faq.html)说明数据集属公有领域，可作为公开资料使用，发表应适当引用。未查到对本数据集逐点再分发的专门禁令。[JPL 供稿条款](https://pds-geosciences.wustl.edu/jplcopyright.html)对其文本、图像等另有要求。该结论不延伸到其他素材，也不解除课题内部盲态、开封、保管和发布限制。

[拟议表定义](reference.json)仅给出格式，不生成读数表。通过另行发布审查后，最小逐边参考表共 696 行，按 `edges.csv` 原序筛 `same` 后从 1 编号，仅含 `same_id, delta_mm, flags_a, flags_b`。失败边仍占一行。外附边表摘要、版本、引用、方法、判废说明和结果摘要，不含逐点绝对半径、原记录、坐标、跨帧值或预测。即使差分能恢复帧内相对剖面，也不能还原缺少零点的绝对半径。连同零点或其他表公开会增加反推风险。如只获准汇总，限逐轨计数、失败统计与经批准的汇总指标。

## 本轮自检

2026-12-26，在工作树根目录、PowerShell 7、已激活的 conda `py312` 中单进程单线程运行，仅用标准库。

```powershell
python -B 04_月球数据/lunokhod_delivery/review.py
python -B 04_月球数据/lunokhod_delivery/test_delivery.py -v
```

[范围复核](review.py)通过，[13 项合成测试](test_delivery.py)通过。替身块用固定字节填充，整数时钟和经纬来自公开几何，半径完全人造。测试只在进程内临时替换人工计划的摘要锚，且要求每个替身块的摘要都不同于已登记窗口。正式接口没有跳过哈希、改槽位、选字节序或自签授权的参数。复核覆盖精确的字段偏移与访问次序、错位、尾窗冲突、禁止文件访问及套接字的内存调用、大端时钟拒收、未授权、改封、错误名单、负值、缺失、零差和异常传播。未做真实解封、授权系统集成或科学有效性验证。
