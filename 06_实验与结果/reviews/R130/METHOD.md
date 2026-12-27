# R130　如何从格网复核十五项下界

[登记](PLAN.md) · [逐景表](results.csv) · [辅助格网与乘子](witness.json) · [精确双线性型及来源](constraints.json)

## 输入与数值口径

以本工作树基线 `a133d2f` 为准。[inputs.py](inputs.py) 逐景串行重建。只使用公开的合成试验与已披露种子。

1. [E027](../../replication/E027/) 的 `freeze → commitment → input → prediction` 摘要链和 `reveal,receipt` 对 prediction 的引用均检查。核对种子承诺、26 个冻结 Python 源文件、两张公开表的回执摘要。[场景表](../../replication/E027/tables/scenes_01.csv) 取 strict、中间或压力噪声、非平地、无动作且原因为 gap，与 [R124](../R124/guard.csv) 和 [R125](../R125/geometry.jsonl) 的键集一致。再查 [权重表](../../replication/E027/tables/weights_01.csv) 的五列次序、零动作和相位下标。
2. 对这些键，用已发布合成器按组、族与制度恢复观测 y，逐个检查 `input.json` 中的输入摘要（含原配套噪声数组）。合成涉及的真形不离开观测构造函数，未供搜索、估界或选向。[calibrated](../../../05_算法代码/morph_linear/contrasts.py) 恢复 $X=[b,D]$，按 `b, detail, boost, east_boost, x6, waves` 排列。每景用 R125 的 `grids_sha` 核六幅 binary64 格网。`waves` 保留原筛后合并的一列，不拆回单频。
3. 逐项比对筛后区间、相位、R124 的 `slopes` 及 `energy`。三行斜率已扣惩罚，前两行对应 $Q_m$ 对 $x-b$ 的线性测量，第三行对应 $W$ 对 $x$ 的测量。能量采用原 `energy_raw` 扣 `CORRECTION` 后的数，再令 $L=\max(0,\mathrm{energy})$。没有二次扣罚。追加的 $U$ 按 [predict](../../../05_算法代码/morph_linear/__init__.py) 同一行调用 [upper_rms](../../../05_算法代码/morph_linear/energy.py) 重算，原场景表不含 `A_upper_m`。U 没有传给候选搜索。
4. [verify.py](verify.py) 将下界和 U 按恢复的 binary64 值转成精确分数，另按记录的十进文本复查新格网的严格符号、上界和两份排除证据。格网坐标始终为二进有理数。U 的文本来自重算后的最短往返表示。`constraints.json` 中 `sources.sha256` 列出相对路径及摘要，其中 R125 的 `geometry.jsonl` 以初次检出时的 CRLF 为准，允许纯 LF 检出后还原行尾，混用拒绝。R130 两个 JSON 的固定摘要按 LF 计算。

这里验证了所需的 26 个键，没有重跑其他场景、全套预测摘要或组票。统计置信界与噪声覆盖率按给定数使用，没有独立重证。

## 独立计算三张 Gram

[exact.py](exact.py) 对六个原格网，有需要时再加第七个见证格网，取共同的二次幂分母 T。以下 $Z$ 表示其中一幅的整数分子，$Z'$ 表示另一幅。下三角按行保存在 `matrices` 中，次序 $Q_0,Q_1,W$，每张矩阵用单一正分母 `den`。

**两项风险。** 设 $P$ 为全景正交去平面投影，$i,j=-32,\ldots,32$，$n=4225,\ K=352n$。因常数、行列坐标正交，坐标二阶矩均为 352，

$$
 Z_* = KPZ=KZ-352\sum Z-i\sum iZ-j\sum jZ.
$$

$Q_0$ 的双线性值为 $\langle Z_*,Z'_*\rangle/[n(KT)^2]$。把 $Z_*$ 的完整 $3\times3$ 邻域和排成 $63\times63$ 阵。相隔四格取行、列差，串成 $E$，共 $2\cdot59\cdot63=7434$ 条。$Q_1$ 的值为 $\langle E,E'\rangle/[7434(9KT)^2]$。不补边、不另除跨度，单位为 m²。见 [原算子](../../../05_算法代码/guarded_detail/operators.py)。

**局部去面。** 单轴窗起点 $a=0,\ldots,60$，局部坐标 $i=0,\ldots,4$，记

$$
 q_{a,i}=\frac{60}{\min(a+i+1,65-a-i,5)},\quad
 s_a=\sum_iq_{a,i},\quad t_a=\sum_i i q_{a,i},\quad
 D_a=s_a\sum_i i^2 q_{a,i}-t_a^2,\quad
 u_{a,i}=q_{a,i}(s_a i-t_a).
$$

窗 $(a,c)$ 中的权为 $q_a\otimes q_c/60^2$，全体窗对每个格点的权和为 1。常数与两个加权中心化的轴坐标正交。记 $M(f,g)$ 为窗内 Z 与 $f\otimes g$ 的内积，$[f,g]=M(f,g)M'(f,g)$。从 $\langle Z,Z'\rangle$ 逐窗扣去

$$
 \frac1{60^2 s_a s_c}
 \left([q_a,q_c]+\frac{[u_a,q_c]}{D_a}
                    +\frac{[q_a,u_c]}{D_c}\right).
$$

将结果除以 $4225T^2$ 得 $W=H^\top H$ 对应的双线性值。实现按轴汇总，用 $s_a,s_aD_a$ 的最小公倍数清分母。该计算没有调用 R125 的压缩 Gram。六列的全部 W 元素与 R125 逐项交叉相乘相等。三张 Gram 另与 `triple` 浮点实现比较，逐元素绝对差均小于 $10^{-11}$ m²。此阈值仅用于查错，不用来放宽不等式。

## 为什么逆作用有用

对任意格网，$W$ 的核恰为仿射平面。零残差意味着每个 $5\times5$ 窗各自仿射，邻窗在足够多的不共线点上重合，所以全局仿射。$Q_0,Q_1$ 也消去该核。令 $\mathcal S$ 为仿射平面的正交补。在 $\mathcal S$ 上采用 W 内积，$d_j^\top Q_m r$ 的代表元即 $t_{mj}=(W|_{\mathcal S})^{-1}Q_m d_j$。故只需至多 16 个方向

$$
 Pb,\quad Pd_1,\ldots,Pd_5,\quad t_{mj}\quad(m=0,1,\ j=1,\ldots,5).
$$

按 W 内积向此空间投影保持十五个线性值和 C，且 R 不增，故对弱式 $C\ge\max(R,L)$ 无损。此投影未必保留 $R>L$。若需补能量，可在 $\dim\mathcal S=4222$ 的剩余正交补中加向量，令能量增至 L，前提是 $L\le U^2$ 且原投影能量也不超过 $U^2$。本次实证直接有 $R>L$，不需要补。

[solve.py](solve.py) 先用六列，必要时在 $4225W$ 上加三个不共线角点的对角锚，经带状 Cholesky 求解，再去面。因右端与仿射空间正交，精确解在三个锚点为零，投回去面空间给上述逆作用。浮点结果只用来生成候选。两种搜索均在 W 归一化坐标中用 SLSQP 提高最小缩放余量，含 $R-L$，不声称全局最优。六列时保存系数，扩展时保存最终 $65\times65$ 格网按行展平的 4225 个数，分母均为 $2^{30}$。核验不依赖优化器返回状态、锚点精度或用逆作用精确表示该格网的能力。

## 六列空间的严格排除

仅在 $r=Xy$、$X=[b,D]$ 时，令 $G=X^\top W X$、$c=X^\top Wb$。十五行 $Ay\ge h$ 按 $Q_0,Q_1,W$ 各五列原序堆叠。风险行取 $A_i=d_j^\top Q_mX,\ h_i=a_{mj}+d_j^\top Q_m b$，W 行取 $A_i=d_j^\top W X,\ h_i=\ell_j$。对任意逐项非负的 $\lambda$，

$$
 R-C \ \ge\ R-C-\lambda^\top(Ay-h)=
 \begin{pmatrix}y\\1\end{pmatrix}^\top
 \begin{pmatrix}
 G&-(c+A^\top\lambda)/2\\
 -(c+A^\top\lambda)^\top/2&\lambda^\top h
 \end{pmatrix}
 \begin{pmatrix}y\\1\end{pmatrix} .
$$

右端以有理数逐次配方。前六个主元严格为正后，最后的 Schur 补 $\gamma$ 是右端关于 y 的最小值。若 $\gamma>0$，则连 $C\ge R$ 也不可能。这个结论不需 L 和 U，不要求使用非负 y。两个证据仅用 $Q_0$ 行，列从 0 计，未列出的乘子均为零。

| case | `east_boost` 分子 | `waves` 分子 | $\gamma$ 保守下界 m² |
|---|---:|---:|---:|
| 0127 | 598064387 | 34564487 | 0.000160015800578 |
| 0456 | 590744747 | 0 | 0.000066956716961 |

分母为 $2^{30}$。这两景排除的是原六列辅助空间，不排除任意格网。没有把一次优化失败当作反证。

## 可手算的边界

- 取 $b=d_j=1$、三个算子均为 1、$r=3/4,\ell_j=1/2,L=1/4$。五行 W 和严格能量关系均满足。若 $a_{mj}=1/8$，新增十行的余量均为 $-3/8$。误漏基准平移会给出 $+5/8$。事实上这时任何满足风险行的 r 至少为 $9/8$，无法有 $C\ge R$。可见新增信息在其他问题中确能消去原辅助障碍。
- 六列 Gram 均取单位阵，唯一非零下界 $y_1\ge5/8$，$b$ 为第 0 列。此时 $R-C\ge(5/8)^2-1/4=9/64$，对应乘子 $5/4$。把门槛改为 $1/2$ 后零间隙不能签发严格排除。
- [自检](test_verify.py) 另测平面、中心和角点脉冲、四格差分对交替条纹的零响应、误差取整、重复键、摘要篡改、负乘子及全体格网取反。
