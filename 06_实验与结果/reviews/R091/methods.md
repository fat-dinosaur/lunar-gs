# R091　复算、定义与局限

[报告](README.md) · [事后登记](PLAN.md) · [输入](evidence.py) · [主要计算](review.py) · [追加检查](supplement.py) · [人工测试](test_review.py)

## 离线复算

从仓库顶层用已初始化 conda 的 PowerShell 7 和环境 py312 执行。若 conda 未加入命令搜索路径，用调用运算符和本机 conda.exe 路径替换命令名。需完整包含 `9c710b4` 的本地 Git 对象及 NumPy。检验环境为 NumPy 1.26.4，代码在导入 NumPy 前限制线程。默认只在内存重算，逐件核对本目录 LF 字节，不调用求解器、相机、评分或保管程序。

```powershell
$r = '06_实验与结果/reviews/R091'
foreach ($name in 'test_review.py','review.py','supplement.py') {
    conda run -n py312 python -B -I -X utf8 "$r/$name"
    if ($LASTEXITCODE -ne 0) { throw $name }
}
```

两项计算各支持 `--emit`，仅用于首次写入本组全部文件缺席的副本，拒绝覆盖。跨平台 BLAS 或版本舍入可能触发字节比对失败，须检查差异。CSV 显示 11 位有效数字，绝对值小于 10⁻¹² 显示为 0，空字段表示不可算。所有界均为数学公式代入公开汇总的近似值，不是区间浮点或独立精确判定。正文按显示位数舍入。

[summary.json](summary.json)列明公开输入树及摘要、支撑和主要程序输出 SHA-256。附加两表由 `supplement.py` 独立逐字节核对。登记 5c8693d 后的变更如下。

- E022 大于 50 m 档无样本，首次执行中止后将其保留为空栏，沿用原分界。
- 看过首个固定比例的结果后增加统一缩幅对照。看到无剩余自由度的窗数和点盘交集后，增加端点图秩、混合读数和读数外推。上述三类追加统计都属探索，均无正式门槛。
- 主程序生成 350 条汇总行，追加程序生成 66 条。无逐轨损失新发布，无逐边输出。

## 证据连接

[旧区计价规则](../../../05_算法代码/jackson_score/README.md)与[新区规则](../../../05_算法代码/aperture_score/README.md)约定同帧 B−A、原分母和共同支撑。[E014-C 清单](../../replication/E014/sealed/prediction.json)和 [E022 清单](../../replication/E022/sealed/prediction.json)给出统一作业和分窗回执。程序仅按固定 Git 路径取得两套清单与 436+364 份公开回执、两张 `strata.csv`，禁用 Git 延迟抓取和替换对象。核对公开树标识、清单作业摘要、两套 `paired_innovation` 同一实现摘要、回执散列、绑定摘要、窗键、点序、轨号、同帧边唯一性、东南位移长度、单位、D5 核、格距、共同支撑和原权。仅在两端均完整时建立十法预测高差向量。逐轨用分数核原权和，用双精度核摘要到 10⁻⁹。

按公开协议，边的可评集合是预测集合的子集，预测与可评逐轨等数等权才认同边。该连接依赖原评分器确实使用已发布的封盘及同一参照定义。只有汇总，不能独立证明原执行中每个标签与键的配对。

设原权 $w_i=1/\mathrm{inv\_weight}_i$，轨数 n。可评集合内每轨可评原权 $p_k$，总覆盖 $p=\sum_k p_k$，可评条件权 $q_i=w_i/p$。第 k 轨总原权 $1/n$。对任一方法 X，$M_X=\sum_k p_k\mathrm{RMSE}_{X,k}^2/p$，MAE 同理但不平方。截断上限 c 的已观测损失贡献为 $\sum_k\mathrm{observed}_{X,k,c}/n$，未服务费 $c(1-p)$ 在方法净差中抵消。删一轨在原权量上乘 $n/(n-1)$，条件量另按剩余可评原权归一，不给稀疏轨额外权重。

## 逐表公式

**[prices.csv](prices.csv)**　截断净差和胜负质量。令 $d_i=J_i-T_i$。截断绝对值函数既有界又为 1-Lipschitz，故同边净差的绝对值至多 $\kappa_i=\min(c,|d_i|)$。`gain_m` 是 G，`conditional_m` 是 G/p，`capacity_m` 是 $\sum w_i\kappa_i$。将容量单价按降序排列，忽略负贡献，允许最后一条只用一部分质量。填满 $|G|-2\times10^{-9}$ 的最小质量给出 `win_mass_floor`。交换任意低单价质量到更高单价处只能增加容量，故该松弛给下界。若 G 为负，下界指支持 J 的质量。条件下界再除以 p。这不提供胜边身份、个数或概率。

沿路径 T → T+u → J 令 u 为 d 的趋势，v 为剩余。两个步骤的损失改变之和为 G，绝对值分别不超过 $K_u=\sum w_i\min(c,|u_i|)$ 和同定义的 $K_v$。趋势步骤区间为
$$
[\max(-K_u,G-K_v),\ \min(K_u,G+K_v)].
$$
剩余取互补。此处是损失函数的代数路径，分量不必由某一物理地形实际生成。`trend_*` 和 `remainder_*` 均以原权 m 计。

**[footprint.csv](footprint.csv)**　令 $C$ 为点盘交集，$E$ 为点独有，核验盘独有为空。下标 p、d 表点和盘，令 $k(a)=\min(c,|a|)$。点独有净差容量 $K_E=\sum_E w_i k(J_p-T_p)$。共有边上点净差减盘净差的容量为
$$
K_C=\sum_C w_i\min\{ k(J_p-J_d)+k(T_p-T_d),\ k(J_p-T_p)+k(J_d-T_d)\}.
$$
把上一公式的 G 换为 $G_p-G_d$，两容量换为 $K_C,K_E$ 得 `effect_*`。加 $G_d$ 得 `common_point_*`。`*_shift_mae_m` 只度量共有边点盘预测的条件平均绝对移动。该表的上下界未使用互相独立的边误差假设，也不主张界端物理可达。

**[shapes.csv](shapes.csv)**　按窗将设计矩阵 $[\Delta E,\Delta S]$ 和预测高差各左乘原权平方根，以 SVD 投影到前者列空间再除回平方根。有效奇异值大于最大奇异值的 10⁻¹² 倍。不拟截距，因为同窗常数做差消失。`rms_m`、`trend_rms_m`、`remainder_rms_m` 为对应条件 RMS。先投影再分档，子档不要求正交。`no_df` 是仅按边数等于设计秩计的完全饱和窗数，`no_df_fraction` 为其条件质量。`rank_lt2` 另计不能确定双向坡度的窗。

**[risk.csv](risk.csv)**　以下内积均取 q，$e$ 仅为证明中的 T 误差符号。令 $D=\lVert d\rVert^2$，$\Delta=M_J-M_T$，$S=\Delta-D=2\langle e,d\rangle$。展开平方即得 $\Delta_\alpha=\alpha S+\alpha^2D$。只使用方法汇总和预测距离。`slope` 为 S，`q25/q50/q75` 是三个固定改变，`drop_min/max` 是每次删整轨的极值。数值单位均 m²，`delta_mae_m` 例外。若逐轨 RMSE 文字各变动至多 $\epsilon=10^{-9}$ m，Δ 的变化界为 $2\epsilon(\max_k r_{J,k}+\max_k r_{T,k}+\epsilon)$，r 为逐轨 RMSE。`rmse_stress_m2` 只描述此项压力。

令 $L=\lVert u\rVert^2$，$H=\lVert v\rVert^2$，则 $D=L+H$。只加回 u 时改变为 $L+2\langle e,u\rangle$。沿 d 的分量贡献已由 S 固定，其余部分由柯西不等式限制。因 $\lVert u-(L/D)d\rVert^2=LH/D$，可得 `trend_only_*`
$$
\Delta L/D\ \pm\ 2\sqrt{\left(M_T-S^2/(4D)\right)LH/D}.
$$
换 L 为 H 得 `remainder_only_*` 的中心，半宽相同。D=0 时两项皆零。界包含零只说明这一放松不足以判号。

**[amplitude.csv](amplitude.csv)**　探索性地以 $a=J-P$，$b=T-P$，取 $s=\langle a,b\rangle/\lVert a\rVert^2$，$B=P+sa$。这个系数只使预测最接近 T，不以误差为目标。`original_gap_m2` 与 `remaining_gap_m2` 分别为 J、B 到 T 的条件平方距离。由
$$
M_B=(1-s)M_P+sM_J-s(1-s)\lVert a\rVert^2
$$
将 Δ 分成 $M_J-M_B$ 和 $M_B-M_T$。把第一项除以 Δ 得报告中的比例。它只衡量相对初始平面的统一缩幅在指定路径上的损失改变。

**[structure.csv](structure.csv)**　追加闭环检查。把端点作顶点、同帧差作边，每窗有 V 个参与顶点、K 个连通分量。每个连通分量只丢一个加性常数，端点差空间为 $V-K$ 维。平面设计列已在该空间内。仅当 $V-K$ 大于设计秩时，才存在不能由平面表达的自由度。`free_fraction` 是这类窗的条件质量，`free_remainder_share` 是此子域内 H/D。用两类窗各自的截断容量拆 G，给 `free_gain5_*` 原权界。并集几何允许出现起伏不代表实际观测到起伏。

**[kernel.csv](kernel.csv)**　仅在掩膜逐边相等的 E022 上追加。`point_minus_disc_m` 为同一方法点损失减盘损失，`disc_j_minus_point_t_m` 比较 J 盘减 T 点，`mixed_drop_*` 逐次删轨。令 $f=J_d-J_p$，`cosine_to_t` 为 f 与 $T_d-J_d$ 的条件内积余弦，任一方向平方范数低于 10⁻⁹ m² 留空。`point_minus_disc_m2` 为条件均方损失的点盘差，`step_m2` 为 $\lVert f\rVert^2$。`extra_step_m2` 对应 $2J_d-J_p$ 相对 $J_d$ 的条件均方改变，即两倍步长平方减点盘损失差。以 T 为例得到 −0.01206 m²。这是有负权的外推，不能解释为再次圆盘平均、某个真实光斑或服务改善。这三项二阶量和余弦与上限无关，随行重复以便复查。
