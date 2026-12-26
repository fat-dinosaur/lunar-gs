# E020　EIMMARTA 双右评分与人工演练

本包只做计量。几何来自 [b7c22a4 的水平表](../../04_月球数据/eimmart_region/README.md)。已对照提交 5e9cc45 的 E020.json、E020_实施.md 和 E014_数值.md。此处没有实景结果，所有测试预测和参照均为程序构造。旧区原件、读数和贴片不参与。

## 给总控的接口

将 05_算法代码 放在模块搜索路径上。外层持有 E020.json 解析对象 spec、已独立验签的完整回执列表 rows、已审核的逐点相对毫米列表 records 及五例十法扩展准入布尔量 extension。下列各步分别在有相应输入时调用。

~~~python
from eimmart_score import (
    validate_protocol, observations, references, rehearse, score,
    channel_summary, horizontal_plan,
)

validate_protocol(spec)
beams, eligible, order, edges = observations(rows)
artificial = rehearse(rows)
refs, reasons = references(order, eligible, records)
trials, summary, strata = score(rows, records, extension)
channels = channel_summary(rows, records)
plan = horizontal_plan(rows, records)
~~~

- protocol_fields() 返回必需的评分字段子集。validate_protocol 对照原方法顺序、全部轨序、十组比较的顺序和方向、几何与阈值。已验证 5e9cc45 的 E020.json，SHA-256 为 f639fbf208ac9be1427991e4b68f1d5fd18855c20188e4d70a67c890c0aba60b。该版本无需增补字段。外层仍须校验并绑定实际协议和输入身份。
- [population.py](population.py) 仅从三张固定 CSV 读取水平设计，核摘要、方向、键、分母和每轨各自 1/13 的原权。按 centers 顺序给 364 份字典回执。要求 binding.methods、binding.position、result.status、spots、same_edges 及各域的完整支撑位和数值向量。每个同帧边核端点、整数分母与 bin15。跨帧边取冻结表。拒判窗不得带可用预测。十法共同域包含在六法共同域内，六法共同域包含在固定域内。盘完整要求同域点完整。缺失向量每项必须为 None，零只作数值。
- eligible 对全部 3,374 个 local_id 取 fixed.point_full。records 与 spots.csv 同序，每行只含 window、local_id、relative_mm、reason。禁读点必须为 None 与 prediction_missing，允许但无值只接受 radius_missing 或 radius_nonpositive。每窗首个有效值须为整数 0，其他有效值可负，原因空串。依据正 int32 毫米端点，窗内极差至多 2³¹−2。分母内不删缺测。
- [rehearsal.py](rehearsal.py) 只接 rows，空批和全允许批均走完整 score。后者每窗按允许点次序从 0 起递增 100 个虚构毫米。计数器在首点缺测、整窗无支持时仍有效。结果保持 empty/all → same_disc、same_point、cross_disc、cross_point → common6、common、fixed → n、coverage。
- score 会重新执行回执计分字段及相对量检查。接口没有传入路径的选项，不读取原始影像、测高包或相对量文件，不接受改权、筛选轨道或变更阈值。外部签收、独立核验、权限、版本绑定及一次领取均属于总控，不能由本包的自检代替。

## 计量和严格判定

[score.py](score.py) 返回三项。trials 按原序给 5,648 同帧与 8,179 跨帧边的 D5 主读数，共 13,827 行。strata 为 13 轨 × 2 边类 × 2 读数 × (6+10+10) 方法域，共 1,352 行。summary 的 groups 保留全部条件量，包括方法服务费、已观测贡献、预测拒判率、可用覆盖、偏差、MAE、RMSE、正负与抵消、原权缺口界和六法转十法的支持损失。每个读数和边类单独统计，跨帧只供诊断。

每个回执浮点端点先用 as_integer_ratio 取往返解析后的实际二进制值。在整数格上取预测 b−a，再减同向相对毫米差除以 1000，权重用 1/D，共同分母 38,525,760。档位 C 为 1、5、20 m。每条可评边取绝对残差与 C 的较小值，不可评边计 C。对照损失减候选损失为净增益 G。原权覆盖 M 用分数累加，主问题不除以 M。未观测潜在差的区间为 G ± C(1−M)，与缺测计费后的服务量分列。空域服务损失为 C，条件误差无定义。轨内表按轨原权归一，去一轨的其余贡献乘 13/12。

- summary["primary"] 为同帧 common6 D5 下的 prior_vs_gs、5 m 档。须 M ≥ 1/2、13 轨各有值、G 严格大于 1/100 m 且全部留一轨增益严格为正。反向同理。原六法主条件不取决于十法扩展门。
- summary["secondary"]["flags"] 只列 prior、p_direct、p_inverse、gs、traditional、stereo 分别对 p_gs 的六个正向标志。summary["additional"] 另列新增三对原方向正向标志。十法扩展不合格时仅作诊断。
- summary["traditional"]["flags"] 表示各项是否支持稳健局部平面。下表保留原比较名称。secondary 和 traditional 各自的 all_pass 均要求 extension 为真且各自全部通过。不能对 additional 三项直接取逻辑与。

|原比较键，均为 common 同帧 D5|支持 traditional 的条件|
|---|---|
|traditional_vs_gs|reverse_passes|
|prior_vs_traditional|passes|
|traditional_vs_stereo|reverse_passes|
|traditional_vs_p_gs|reverse_passes|

[独立算术](strict.py)从回执自带的同帧边重新逐项转 Fraction，以每法相对统一 5 m 费用的节省反推损失。它不使用主实现的缩放、误差向量、定价或判定函数。两套结算须对覆盖、各法费用、十对净值、潜在界、逐轨、留一、正反向和联合标志一致，否则停止。该复算共享已经校验的公开字典和方法定义。各比较的 exact 保存可复核分数字符串，binary64 独立从双精度端点重算。十项同帧 5 m 差异另见 fp_comparison。浮点判据不覆盖有理数判定。

## 压力交接与边界

[pressure.py](pressure.py) 的两个函数仍然只接 rows、records。

1. channel_summary 已实现十组同帧 D5 比较。按各自的原始域生成整数残差，显式传 13 轨。每轨至多一帧污染与五通道共同偏移 ±0.5、±1 m 复用公开纯数学模块 [jackson_channel](../jackson_channel/) 的 frame_pressure、channel_pressure 和 Edge 类型。冻结此诊断时一并纳入该目录的 __init__.py、inputs.py、optimize.py。未调用旧区数据读取器。结果含零位精确增益、外界、见证和间隙。新增三对压力仅供诊断。
2. horizontal_plan 在同帧十法 common 域校验 3、6 m 的圆和方框支撑、节点数、误差额度和嵌套，给出各轨原权分子、名义可评、核心可评、支持损失和十组零位增益。此处 prior_vs_gs 也用 common，其值不能替代 common6 主判据。当前不具备位移表输入，computed_displaced_bounds 固定为 false。不能仅凭回执的节点数推断非零位移损失或符号。
3. 后续表压力模块的交接约定为 shift_summary(rows, records, tables_by_station)，放在独立的已授权阶段。第三项应是外层校验文件及数组摘要后按三位站号提供的内存映射。每站 key 与回执点序相同，axis_m 为 −6 到 +6、间距 0.75，disc_m 轴序为斑、方法、南、东，形状 [n,10,17,17]，full 为 [n,17,17] 布尔，空格不得填零。零位 [8,8] 与 common 的完整性及读数须对核。按 horizontal_plan 的 orbits、contrasts 和权重确定顺序，每轨统一位移，沿用原 D5 三角插值与数值外界。不可对域重新归一或选位移作配准。此为后续接口说明，未实现表读取和非零位移外界。

## 人工复核

在项目根目录用 PowerShell 7 单线程运行。只有 Python 标准库及上述既有通道数学代码参与。

~~~powershell
Push-Location -LiteralPath '05_算法代码'
try {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -m unittest -v eimmart_score.test_score
    if ($LASTEXITCODE -ne 0) { throw 'E020 score tests failed' }
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -m eimmart_score.synthetic
    if ($LASTEXITCODE -ne 0) { throw 'E020 synthetic replay failed' }
} finally {
    Pop-Location
}
~~~

[人工夹具](synthetic.py)按槽号构造线性偏差，能独立预知十对增益。另有全部不可用、部分缺测、错误键和斑序、缺测补值、窗内极差、单轨缺失、逐轨临界、强制变更权重与两种联合标志相反的[测试](test_score.py)。[人工结果](synthetic.json)的临界例按同帧原权求出平均通道间距 1789/1092，选最接近 1 cm 除以该值的二进制步长，再逐通道相乘。精确增益超过 1/100 m 的差为 3863/7868689268941730611200 m。两种米值展示均为 0.01，精确比较通过，双精度比较未通过。此例只验证运算次序。
