# E022 同测区的单次相对量交付

**只交付内存组件和全人工验收。** E020 原试验固定失败，旧流程不得再次用于开包。E020 表示 EIMMARTA 双右的几何与保管来源。E022 是唯一可另行申请判分的新试验，不能称为新增的独立测区。这里没有抽种、正式准入结果、实拍运行、实际审批、原件开封或测高成绩。

[预登记](PLAN.md) · [R063 资格和审批合同](CONTRACT.md) · [预检](preflight.py) · [准入判据](gate.py) · [目标与审批](chain.py) · [交付](delivery.py)

## 接入顺序

保持 E020 的 `expected_prereg()`、`prereg(...)` 和 `ready.extract(packets, eligible)`。中间增加整体目标及审批绑定，完整调用顺序见[合同](CONTRACT.md)。模块只用标准库，不带目录探测、文件读写、网络、环境开关或命令行入口，也不调用旧交付器和求解器。

1. 上层只在 E022 人工门槛通过后另行冻结实拍程序与审查合同。364 窗预测交齐，R063 逐窗复核派生的 `fixed_point`。拒判点为假，缺测仍留键。固定盘、六法盘、十法盘不能代替固定点。
2. 上层在原件未读时一次预核。`prereg` 只接收下表内存输入，返回 `prepared`。预核对象不能提取。按 `CONTRACT.md` 计算 `target`，审查人独立复算资格并核对目标。上层将审查、实际审批、唯一占用逐一绑定到同一摘要。
3. 持久化排他占用成功后才可 `prepared.bind(...)`。`ready.target_sha256` 应等于获准目标。此后外层才允许将约定的整批原件交给 `ready.extract`。另有等价写法 `extract(packets, eligible, registry=ready)`。两个入口共用同一实例的使用次数。
4. `bind` 或 `extract` 每个实例只接受一次尝试，失败也消耗。旧审批、错误范围、目标变化、资格翻转、重复和缺项均须停机。在独立冻结程序和受控进程中使用。纯内存检查无法验证实际批准者、持久状态、路径属性、同进程恶意改写或另建实例。严禁用同一请求临时重算的摘要证明它已获批。

## 预核输入

| `prereg` 参数 | 要求 |
|---|---|
| `proof` | 上层另行冻结的身份字典，须逐项等于 `expected_prereg()`。含 `trial=E022`、`source_trial=E020`、`site=EIMMARTA`、`side=RR`、几何与保管提交、四表及计划和三阶段账本摘要。返回常量本身无授权效力 |
| `tables` | `dict[str,bytes]`，仅 `spots.csv`、`edges.csv`、`matches.csv`、`archive.csv`，原序 LF 字节。前两份锁 `b7c22a4`，后两份锁 `5954b70` |
| `inventory` | `dict[str,int]`，`packets/` 所有直属项原名和长度。恰好 364 个带 `.bin` 的文件，226,048 B。禁止先用通配符过滤额外项。上层先拒绝目录、别名、重解析点、多硬链接、路径越界及冲突，冻结目录到占用，交接时保证身份未换 |
| `journal` | 另传父层 `journal.jsonl` 的原始 ASCII LF 字节，不得放进 `inventory`。原日志不公开 |
| `manifest` | `archive_plan.csv` 原序 ASCII LF 字节。与 `archive.csv` 分开，包含文件总长、版本、网址及范围 |
| `files` | 以下 51 份公开协议和运行源。`dict[仓根相对路径, LF字节]`，斜杠路径，精确集合，切勿传入文件路径供模块自行查找 |

[水平检查](source.py)要求 13 轨各 28 窗、883 个不重叠帧、3374 个唯一时钟键与实号键。5648 同帧边及 8179 跨帧边逐项检查，分别按轨核到精确 1/13 权重。预核只用文件名和长度，不收任何窗包字节。

日志重建 391 对开始和结束记录。核顺序、1.55 s 最小间隔、请求与预算、13 次投影与 364 份包的产品版本和范围。按原保管程序的列序重新生成 `metadata_requests.csv`、`scan_requests.csv`、`archive_requests.csv` 的字节摘要，与既有公开摘要比对。对投影可见部分的复核无法证明绝对时钟。所有时间戳同步平移可保持三份投影不变，因此另将原始日志摘要纳入 `preflight_sha256`，由上层在受控来源固定。不能用预核摘要作为重复领取的新索引。

### 源码精确集合

| 固定版本 | 内容 |
|---|---|
| `578bdef` | `06_实验与结果/protocols/` 的 `E022.json`、`E022_实施.md` |
| `c216e5e` | `05_算法代码/aperture_pair/` 的 `__init__.py`、`bindings.py`、`solver.py`、`target.py`、`diagnostics.py`、`sources.json`、`camera_sources.json` |
| 同上 | 新 `sources.json` 的 `sha256_lf` 共 30 份，含旧 `eimmart_pair/target.py`。另取 `upstream_sha256_lf` 的旧 `eimmart_pair/sources.json`、`eimmart_pair/camera_sources.json` 两份原文。新 `camera_sources.json` 的 `sha256_lf` 再取 10 份 |

`e2068af` 为初稿。`578bdef` 将五带计数订正为 14、24、22、27、31，机器协议与判据未改。这里只接受订正文本。四个清单分别校核。上述 51 份 Git 公开文本的 `engine_files_sha256` 实核为 `4c93f04455f2f3b45ea01ff8bd3d99d3e6ab42d96c5e4a1bc23642a65f97a5ef`。该值只代表所列源码，完整环境、CSPICE、生成程序、封存器、审查和评分程序仍应纳入外层 `freeze_sha256`。若运行源码调整，应先复核身份，不能动态替换本模块中的常量。

## 十对人工证据接入

`registration` 的键和各审批字段见[合同](CONTRACT.md)。`gate_sha256` 应由总控锁定经独立审核的正式人工准入证据，涵盖总评、十对证据、两臂封盘、抽样和时序核对。`prediction_sha256` 指 **E022 实拍新臂** 全量封存，不能填人工评分的同名字段。`scope="six"` 只授权六法对应的研究范围，`"ten"` 还要求十法独立通过。不可先六法领取再扩展。范围与资格规则在领取前统一登记。

`cases` 是按 a 组 1 至 5、b 组 1 至 5 的有序列表。组内编号和纬带不是同一字段。每行按 `866439b` 的 `aperture_blind/score.py` 中 `evidence` 及已复核的原始预测投影，使用原生 JSON 数值和布尔值。`pairs.csv` 里的摘要不能代替完整 `chosen`。上层先核原始预测、完整掩膜、配对表和总评，勿对字符串直接取 `bool`。

| 行字段 | 来自已复核的同一对证据 |
|---|---|
| `group,window,band` | 组名 `a` 或 `b`、原窗名、南到北 1 至 5 的纬带整数。边界按 23.59、23.80、24.01、24.22、24.43、24.64 度，左闭右开。用原绑定的 `lat_N` 定带 |
| `gain6,loss6,gain10,loss10` | `common6_gained,common6_lost,common_gained,common_lost`，每项为非负整数 |
| `old,new` | 每臂精确 9 键。`input_sha256` 取本臂 `binding.image_sha256`。`chosen` 取本臂 `result.chosen` 原嵌套字典。`status,error_m,error_px,common6,common,support6,support10` 取本臂相应列，前两项误差为各自带符号的首峰减参考，支撑为中心和全部同帧端点 D5 完整性 |

核六轨池、组内五轨互异、五带各一、十个不同窗和不同输入。逐对核相同输入、完整原始首峰、状态与误差。两边都缺峰也失败。任一首峰即便后续拒判，绝对误差超过 40 m 或 4 行即停。单例合格还需 `ok`、不超过 20 m 和 1 行、对应共同格至少 13,313 及完整支撑。各域分别要求新臂每组至少 4/5、合计至少 9/10、严格增加至少 9 对、无一减少。六法不通过则整体停止，十法失败不能扩展。

单域检查两臂格数、增失、交集和总格上限。十法掩膜是六法子集，故两臂的交集及并集也须各自为子集。人工反例中，六法旧 13,312 格、新 13,314 格，增 4 失 2，交集 13,310 格。十法旧 13,311 格、新 13,313 格，增 2 失 0，交集 13,311 格。两域各自净增 2 却不能同时成立。本检查不验证每个像素，也不能由摘要单独证明母表、抽取顺序、种子独立、真值误差、CSPICE 或封盘在先。此类事实仍由上层独立审查。

## 交付口径及复核

`packets` 内存字典以不带 `.bin` 的窗名为键，值为 364 个完整 `bytes`。首先核批准掩膜、全量集合、长度和每份摘要。再对所有点核 MET、tick、经纬度、FLAG、离轴角，包括失格点。最后仅取合格槽的有符号整数毫米。窗内以原序首个合格且有效的值为零，保持同窗所有有效端点 B−A。缺测无差值，禁止跨窗比较零点。

唯一返回为原序 3374 个 `{window,local_id,relative_mm,reason}`。有效为整数毫米与空字符串。失格、缺省 −1、其他非正值的 `relative_mm` 为 `None`，对应 `prediction_missing`、`radius_missing`、`radius_nonpositive`。没有原码、绝对零点或成绩。

在工作树根用 PowerShell 7 运行下列单线程人工测试。

```powershell
Push-Location -LiteralPath '04_月球数据'
try {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -m unittest aperture_delivery.test_delivery -v
    if ($LASTEXITCODE) { throw 'E022 交付组件验收失败' }
} finally {
    Pop-Location
}
```

[15 项测试](test_delivery.py)通过。[人工替身](synthetic.py)完全在内存中生成全部键、包、输入、日志、审批与摘要。只在测试进程临时替换来源常量，未替换的生产摘要拒收人造四表。覆盖目录异常、日志变造、旧审批、重复尝试、空集和稀疏掩膜的精确读序、末点身份错位、缺省、整数极端、1 mm 正负、单点、每窗独立平移及 13,827 条有向边。没有读取真实回执、原件、影像、测高、私有目录或正式案例。本次未验证真实目录和日志能否预核通过，也未判断正式十对的准入结论。
