# E022 实测评分器与水平压力

[对接接口](INTERFACE.md) 登记于 `236e08f`，实现提交 `28dde4d`。本包只对内存回执和授权相对量计量。自测全部用构造的数据，不包含实拍评分、准入或审批结论。

## 冻结与调用

- 基于 `e2068af` 的 [E022 实施](../../06_实验与结果/protocols/E022_实施.md)、[机器协议](../../06_实验与结果/protocols/E022.json)、[E020 判定和不确定性](../../06_实验与结果/protocols/E020_实施.md) 及 [E014 严格算术](../../06_实验与结果/protocols/E014_数值.md)。E022.json 字节 SHA-256 为 `7efe2ffbcc5785b95712a94ae094f09c54fae246785adfd22ff5f6f7d707a02f`。未变更旧算法、协议或旧报告。人工资格需总控按 E022 最终勘误独立核定，本包不重新抽样或评分人工准入。
- 生产要固定本目录的 `__init__.py,inputs.py,settle.py,horizontal.py,tables.py,checks.py` 以及同树公开依赖。依赖包括 [eimmart_score](../eimmart_score/README.md) 的入口、population、score、strict、pressure、rehearsal，[eimmart_image 的纯字段核验](../eimmart_image/contract.py)，[jackson_channel](../jackson_channel/__init__.py) 的入口、inputs、optimize 和 [jackson_shift](../jackson_shift/README.md) 的入口、inputs、bounds、score。须同步固定 E022.json 和 [EIMMARTA](../../04_月球数据/eimmart_region/README.md) 的 centers、spots、edges 三张水平表。运行时只读这些公开表及协议，十法求解器、相机、图像、绝对半径和数据包均不在调用链。
- 对照 `4df6458`，总控应先独立通过 `aperture_image` 的封盘、作业与审查验证。取 `read_seal(...)` 第二项为 rows。把独立核定的 `eligibility["common6"]` 和 `eligibility["common"]` 分别传入 primary_pass 和 extension，禁止从实测分数选择范围。[inputs.py](inputs.py) 以原验证函数和 E022 严格 binding 相等检查复核每站身份。要求新 schema `E022.image-only.1`、evaluation 角色、统一作业摘要。旧 E020 绑定不能通过。压力表可用外层 `verify_public.pressure` 的返回值构造三位站号到四数组的映射，按站惰性提供亦可。原始文件与数组的独立审核由外层完成。
- 对照 `3bca963`，09 的 `ready.extract` 返回 3374 条四字段原序记录，直接传给 records。资格取 fixed.point_full，含所有假值。资格摘要按冻结点序、无空格 UTF-8 二元数组计算。总控应把 `rehearse` 返回的 eligible_sha256、eligible_count 和作业身份连同 R063 独立核验结果与 09 目标核对后才可继续。两批人工预演不会占用真实交付。缺测码随正式记录保留。若外层只给纯整数或 None 映射，允许但为空的值在输出中单列 unspecified_missing，不臆测哨兵类别。不得把绝对值伪装为窗内差，评分器本身只能核验首个有效点为零、窗内极差、类型、键和资格。
- 评分不读任何原包，不能验证签名来源、原件字节或执行跨进程唯一占用。人工门、冻结、审查、单次交付和最终发布均由外层掌握。传入的回执和映射须稳定，不能在评分中改变。禁止把预演输出解读为放行或实测表现。

## 数值与报告

[评分](settle.py) 使用原冻结逐边截断费用整数格和独立 Fraction 节省额复算。两套计算均取签收后 binary64 实际端点，边向 b 减 a，毫米差精确除以 1000，整数分母原权。任一严格比较不一致即停止。逐轨留一乘 13/12，覆盖至少 1/2 且 13 轨各有可评边，净增益严格大于 1/100 m 且 13 个留一值严格为正，反向同理。双精度决定及异判单列，不能代替精确门槛。

1. six 与 ten 均只纳入新臂。主结论取同帧 D5 common6 的 R(prior)−R(gs)。次要联合为 common 的六项对照各减 p_gs。局部平面四项联合要求 traditional_vs_gs、traditional_vs_stereo、traditional_vs_p_gs 的反向门和 prior_vs_traditional 的正向门全部成立。十法未获准时两项联合正式结论为 null，数值与各方向标志只作诊断。主门未通过拒绝生成正式包。
2. 同帧、跨帧分设原分母，每类每轨原权 1/13。点与盘、六法共同域、十法共同域、固定域均保留。费用上限 1、5、20 m，未提供服务两法同付上限，条件量无分母时为 null。各对净贡献、正负相消、条件增益、预测差、未观测潜在外界、去一轨及精确数与浮点数见 summary.json。十个主域分项结论见 contrasts.csv。逐轨费用和覆盖共 1352 行，见 strata.csv。逐边中间量只存在原引擎内部，未导出。
3. 同帧帧异常与共同五通道偏移在各自名义域上重算，记录真实可达政策、外界和间隙。按旧数学实现，帧异常每轨至多选一帧，保留资格，通道分别取 ±0.5 和 ±1 m。使用同一通道偏移处理所有相关边，浮点偏移见证在精确有理数上重放。分支预算用尽时保留外界，不用见证冒充连续极值。新增三对所有压力为诊断。
4. [水平压力](horizontal.py) 在私有函数命名空间复用 E014 数学内核和汇总，仅将输入替换成经摘要核对的内存表，将比较宽度从 7 扩到 10，轨序改为 EIMMARTA 13 轨。没有向旧模块的全局字典赋值。3、6 m 圆域分别核 49、197 个节点。每轨所有边共用同一个东南位移，另算全轨共用一个向量。数组轴为南、东，索引为 17×行+列，位移分量为 0.75×(轴索引−8) m。十项都在 common 上重算。零位按签收回执，独立核对 [horizontal_plan](../eimmart_score/pressure.py) 的每轨各类支持、分数原权和十项精确锚点。
5. 连续域沿用 [三角形余量推导](../jackson_shift/README.md)。按三角形顶点的有符号残差插值，补上截断绝对值折点误差、两端插值界、数值界与中心微差。对每轨或单向量求连续外界，并报告有限格点见证、丢失与恢复的可评权重。双端有方框界且有参照才能入 core，仅有圆内节点不足。非空共同域中有参考但不入方框的边按最坏 ±5 m 扩展服务外界。缺参照和整窗共同域为空的边在任何位移下服务净差为零。未观测潜在区间还要计剩余全部原权。舍入保护沿用 E014 工程余量，不是形式化浮点证明。任何压力试算都不得改变主分或反向配准。

## 完整性

`evaluate` 在返回前复核回执稳定性、表摘要、位移见证、轨权、正反判据、十项零位锚点、分母、数值与报告汇总。内存结果只有接口列出的七个文件。JSON 为紧凑 UTF-8 加单个 LF，CSV 为 UTF-8、LF，空条件量为空字段。audit.json 含其余六件的长度和 SHA-256，另有资格、协议、回执顺序、作业及结论。请在总控独立锚定 audit.json 字节散列后调用 `audit(files, expected_sha256=trusted_pin)` 再落盘。未给外部锚时 audit 只能核内部一致性，不能防止整套输入与报告同时被替换。报告不含真贴片、逐斑键值或逐边残差。压力政策中的帧序号只标识见证所需的共同帧。

## 人工重放

在 `28dde4d` 运行全部 10 项自测，2026-12-26 本机单线程用时 68.100 秒，峰值工作集 222,183,424 字节。全支持例七件合计 630,749 字节，含篡改拒绝检查用时 14.604 秒。全允许人工资格的原序摘要为 `a01eda15919707c097d53d95d9ec24a6f98f734b29cbf818a16fb6b148ec2b55`。另将全允许和全拒判各 364 份人工回执交给 `4df6458` 的公开 `aperture_image.contract.verify_receipt`，全部通过。临界例精确净增益略大于 1/100，二进制浮点显示 0.01 且未通过，报告按精确门槛通过并标记异判。未将任何人工报告伪装为 E022 实测交付。

从整合树的 `05_算法代码` 目录启动临时 PowerShell 7 单进程，使用 py312 和 NumPy。测试额外用 threadpoolctl、psutil。没有实景路径或真实作业入口。

```powershell
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = $env:OMP_THREAD_LIMIT = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 --no-capture-output python -B -m aperture_score.test_score
```

[测试](test_score.py) 与 [人工夹具](synthetic.py) 在原水平设计上合成高程、参照和压力场。全支持例用虚构的逐槽线性偏差，主增益精确为 1789/5824 m。人工方式令 gs 对东向位移产生额外误差，3 m 内可见服务净增益反向。部分方框例中 3 m 域有完整核心，6 m 域无核心，保留节点可评权重变化与非核心服务余量。拒判、空参照及 3,374 点全允许演练覆盖同一条报告链。另核对槽号、跨域支撑减少、毫米原点、非法字段、摘要、门槛边界、十法降级、篡改与七对旧内核等价。这些都是接口和数值核验。没有运行实拍或测高。
