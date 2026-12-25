# SP01 · E008 同轨共用水平位移压力

**适用范围**　同帧 696 条冻结有向边，common 域、均匀直径 5 m 圆盘、两种方法。只比较 inverse 高差 MAE 减 gs 高差 MAE，单位 m，正值有利于 gs。两档半径均返回。逐轨共用一次东、南位移，参考键与坐标始终固定。没有跨帧项、重新配准或回填。

[事前登记](PLAN.md) 提交 `535fcc4b6a708e384be93460a9dbead73959288a`。[入口](pressure.py) 只以参数中的回执、数组和参考为输入。下列验证全部采用公开几何和人造信号。未读取实景、正式预测或测高，未作开盲评分。

## 对接

将本目录加入评分进程的模块搜索路径，或直接按文件路径导入 `pressure.py`。外层负责锁定作业和代码、检查外部封存摘要、按回执校验 NPZ 原字节及安全解包。`rows` 取 `manifest, rows = contract.read_seal(directory, digest)` 的第二项。

```python
import json
from pressure import analyze

result = analyze(rows, packs, reference)
payload = json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True)
bounds = {}
for key, d in result["radii"].items():
    group = d["aggregate"]
    # partial_only 和 empty 均没有整组结论。不要把 partial 当作 full。
    bounds[key] = group["full"]["source_outer_m"] if group["status"] == "complete" else None
```

- `rows` 是原序 219 个单站回执本身。`packs["001"]` 等为已解包 `key, axis_m, disc_m, full` 四个 ndarray。失败站照常交付，保留原键、轴、全 NaN 表和全假掩膜。`reference` 包含 1266 个原始字符串键，值为有限米数或 `None`。缺键或 NaN 属于接口错误。
- 与[公开契约](../../05_算法代码/double_right_image/SCHEMA.md)对齐。逐站重算 binding 和四数组摘要，核对完整性、方框、独立名义值与表中心的 10⁻⁶ m 一致性。只用回执 `same_edges` 取几何和权重。站号、站键、轨、帧数、有序点键、站内排序后的有向边及方向箱和权重分母，按站排列成嵌套数组，以紧凑 JSON 取 SHA-256，与[公开几何](../../04_月球数据/lunokhod_sites/)生成的常量核对。输入畸形拒绝，合法缺失走覆盖统计。
- `analyze` 无文件读写、不改参数。导入时从主树加载已锁定的 [table.py](../../04_月球数据/beam_shift/table.py) 和 [branch.py](../../04_月球数据/beam_shift/branch.py)，仅依赖标准库和 NumPy。源码按 LF 归一后校验 SHA-256，私有命名空间不修改 `sys.path`、`sys.modules` 或线程配置。依赖固定于主仓 `aa44c891355cc03eaf29a15c077fb3ee2d8db649`。校验不替代总控的作业审计。
- `radii["3"]` 和 `radii["6"]` 各含 `tracks[轨号字符串]` 与 `aggregate`。各层 `edges` 表示原定边数。`counts, weight, weight_exact` 分别给边数、原权重和精确分数字符串。互斥四类 `available, box_only, reference_only, both_missing` 依次表示可用、仅缺方框、仅缺参考、两类都缺。轨内四类权重和为 1/8，全局为 1。
- 输出只含组级汇总和轨级位移。`status=complete` 仅 `full` 有量值，`partial_only` 仅 `partial` 有诊断，`empty` 二者均为空。部分全局见证由各非空轨的 `full` 或 `partial` 中相同端的位移组成。空轨不分配见证。不返回任何点、站、边的原读数或分支轨迹。

## 目标、资格与缺边证明

沿用 [R018](../../06_实验与结果/reviews/R018/README.md) 的方向与原权。边 \(e=(a,b)\) 有 \(w_e=1/\mathrm{inv\_weight}_e>0\)，\(y_e=y_b-y_a\)。记 \(P_{m,i}(d)\) 为方法 \(m\) 在点 \(i\) 的盘表，用南移行、东移列和西北至东南对角线作 P1 插值。用 \(p_{m,e}=P_{m,b}-P_{m,a}\)。对轨 \(g\) 及其有效边集 \(A_g\)，

\[
F_g(d)=\sum_{e\in A_g}w_e
\left(\left|p_{\rm inverse,e}(d)-y_e\right|
      -\left|p_{\rm gs,e}(d)-y_e\right|\right),\qquad
d=(E,S),\quad E^2+S^2\le R^2 .
\]

两端、两法和同轨所有帧使用同一 \(d\)。先内插高差再取绝对值。3 m 用 `4:13`，6 m 用 `0:17`。两端均要求各自半径下 `box_full` 并且参考都存在。整方框保证覆盖三角插值及源误差所用邻域，优化本身限闭圆盘。离散节点全、`circle_full` 真仍不足以通过方框条件。

**整组拒判的证据**　原边全集 \(E_g\) 的缺失质量 \(B_g=\sum_{E_g\setminus A_g}w_e\)。正权给出 \(B_g=0\iff A_g=E_g\)。故哪怕只一端缺失也使本轨和全局的完整支持条件失败。直接把有效和当整组值，等价于把未知贡献设为零。除以可用质量又会改变每条保留边的系数。

例如一条边上 inverse 和 gs 的预测高差分别为 0 和 2 m。缺参考时，取参考 0 或 2 m 得到 −2 或 +2 m，给定输入相同，整组贡献可差 \(4w_e\) m。若整站拒绝，固定参考 0，允许一法的某点偏差任意大，再交换两法，可令缺失部分向任意一侧改变。这里证明的是完整支持要求失败及一般情形的不可恢复。仅缺参考仍有反三角界 \(||p-y|-|q-y||\le |p-q|\)，两法相同时甚至恒零。方框失败也可能仅因圆外邻格。不能断言每次缺失都使符号可翻转或使数学外界无穷。

## 见证、外界和数值误差

- 逐轨仅为接口将 \(w_e\) 除以 \(M_g=\sum_{A_g}w_e\)，求解后把所有分数、误差与 gap 乘回 \(M_g\)。原权贡献在全局直接相加，无须补齐到 1。轨间允许位移集是圆盘的笛卡尔积，故总最小值等于各轨最小值之和，总最大值同理。拼接各轨同一端的可行位移就给出总见证。若要求全区同一位移，此等式一般不成立。
- 使用 [ShiftTable 接口](../../04_月球数据/beam_shift/API.md) 的 `compare(0,1,mode="track")`。每档每个非空轨的归一容差 10⁻⁵ m，最多 512 次父三角形分裂，深度 28。每次另做 `audit` 重放同一分割，并在两端原始点表上独立插值复算两侧见证。切片正边界取框内最后一个单元，避免框外 `0 × NaN`。复算差超过 \(10^{-9} M_g\) m 即拒绝。
- `nominal_m` 由回执 common 的独立名义盘值计算，`table_zero_m` 为表零位诊断，都只取当前报告的边集。两档覆盖可能不同。`table_outer_m=[L,U]`、`table_witness_m=[l,u]` 给 \(L\le\min F\le l\) 和 \(u\le\max F\le U\)。`table_gap_m` 为两端余隙。轨级 `shifts_es_m` 依次对应下、上见证，每项是东、南米数。`splits, stop, converged` 表示分裂数、轨级停止原因与归一表容差是否达到。总 `converged` 要求全部参与轨达标。用尽预算仍保留界和 gap。
- 每点每法的插值界与数值保护来自回执。对每项分别沿两点两法相加再按原权累加得 `interpolation_m`、`numerical_m`。绝对值是 1-Lipschitz，故连续源目标 \(G\) 满足 \(|G-F|\le\eta\)，其中 `source_error_m` 为两项之和。`source_outer_m` 为 \([L-\eta,U+\eta]\)，`source_inner_endpoints_m` 为 \([l+\eta,u-\eta]\)，分别给源最小值上界和最大值下界，可逆序。`source_gap_m` 为表 gap 加 \(2\eta\)。表见证在源上的真实分数未知，只能在对应表分数两侧扩张 \(\eta\)。
- `final_pad_cap_m` 单列分支程序最终浮点余量的保守上限。逐轨用全方框最大绝对高差残差 \(D\) 代替活动三角形上的最大值，将 \(2\times10^{-10}(1+D) M_g\) 向上取到二的幂次，再跨轨相加。该余量已计入表外界，勿再加。`replay_discrepancy_cap_m` 为端点重放最大差的逐轨和。舍入保护与复算提供工程核验，未做严格区间浮点证明。
- 仅在整组支持齐全时，连续源下界严格正或上界严格负才足以在相应模型和半径下判定统一方向。跨零外界本身不证明能翻转。仅在 \(l+\eta<0<u-\eta\) 时，两组位移足以见证源上异号。未覆盖通道偏置、独立单束平移、转角、跨帧漂移、其他足迹核或参考误差。

## 可引用的合成调用

在本目录启动单线程 PowerShell 7 子进程，以下环境量只对该进程及其子进程有效。

```powershell
$env:OMP_NUM_THREADS = $env:OMP_THREAD_LIMIT = '1'
$env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = '1'
$env:VECLIB_MAXIMUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 python -B verify.py
```

[verify.py](verify.py) 仅取锁定的公开 centers、points、edges 三张 CSV 和契约程序。它在本目录临时构造 220 个纯合成文件，用原版 [contract.read_seal](../../05_算法代码/double_right_image/contract.py) 读回，直接调用 `analyze(rows, packs, ref)`，返回后校验严格 JSON 与[合成检查摘要](checks.json)。合成回执只填读取和评分所需字段，未验证成像、构表或真实作业链。摘要对展示数值四舍五入到小数后 12 位，正式 API 不作展示舍入。

**全规模解析例**　219 站、8 轨、612 帧、1266 点、696 边。让每边表损失差为光斑号差乘 \(0.75+(s_x3E+s_y4S)/64\)，\(s_x,s_y\) 为预设轨符号。公开边的号差加权和为 \(6109/5796\)。由圆盘线性支撑函数，两个精确极值为 \((6109/5796)(0.75\pm5R/64)\)。程序逐轨和总和核对见证分数、东南向量、原权、界和误差扩张。人工指定每单位质量 \(\eta=0.0060001\) m，只检查传播算术。

|半径|表见证最小、最大 m|表两端 gap 最大值 m|连续源外界 m（向外取整）|删失例有效边与原质量|
|---|---|---|---|---|
|3 m|0.54347017，1.03753397|约 8.66×10⁻¹⁰|[0.53747007, 1.04353407]|637，319/368|
|6 m|0.29643828，1.28456586|约 9.91×10⁻¹⁰|[0.29043817, 1.29056597]|635，949/1104|

删失例含全站拒绝、整轨参考空、单点缺参考、节点齐全却方框不全和角点缺失。两档整组均拒判，完整部分仍匹配独立解析贡献。全空没有分数或见证。另核对八类坏输入、正边界外圈全空和每轨 49、197 个圆内节点。非线性合成例两档分别分裂 10、1782 次。两帧同轨相消例恒零，放宽成独立位移可达 [−6,6] m。另一个相消例刻意制造大量折线，用完 512 次预算仍报两端约 0.12 m gap，正确保留未收敛状态。

本机 conda py312 单线程复验，MKL 线程数另查为 1。加入只读数组与输入不变断言后，用 `-W error` 运行，含生成、读回、四次入口调用与小例的脚本计时 8.66 s。解析例、全空、删失、非线性入口分别约 0.55、0.11、0.93、1.78 s。计时不含 conda 启动，不保证其他机器或正式输入耗时。
