# 逐点保护、仿射格网与 Jung 常数

2026-12-29 · [R256 审稿](../../06_实验与结果/reviews/R256/) · [逐式归约与反证](../../06_实验与结果/reviews/R256/REDUCTIONS.md) · [检索记录](SEARCH.md) · [上一轮书目](../保真与共享几何/)

**最直接的先例有两处。** R252 的矩形大预算平台等于三维 $\ell_1$ 的经典 Jung 常数乘二。四角见证在翻号、缩放和平移后，逐项等于 Berdyshev 1998 的极值单纯形。逐点相对于基线的保护并非平移不变。要从这些先例得到保护结论，仍须证明所选平移和尺度合格。完整格网在小预算下还要另构造一组世界。

下列页码、公式和定理按所链版本。说“已核”仅表示读取了指定原文段落。检索摘要、书目和综述另外标识。所有对 R252 的代换与推论均见本项目的归约，不归给被引作者。

## 1　半径、接触点和确切的四点先例

| 原文与核查位置 | 可以采用的结论与范围 |
|---|---|
| B. Grünbaum (1959)，[On some covering and intersection properties in Minkowski spaces](https://msp.org/pjm/1959/9-2/pjm-v9-n2-p12-p.pdf#page=2)，第 487–488 页定义 1、2，注 (i)–(iv) 与定理 1。[另一扫描件](https://faculty.washington.edu/moishe/branko/BG13.Covering.intersection.Minkow.pdf#page=1) | Jung 问题用等半径球，扩张常数允许不同半径的球，统一按比例放大。由 $J_X\le E_X\le 2p/(p+1)$ 得维数界。本文 $J_X$ 相当于下文 $2J$。扩张常数也至多为 2，严格保护下的格网倍率可任意大。保护对各行的上限不同，且误差放大时保护限保持固定。两者不相同。 |
| V. L. Dol’nikov (1987)，[俄文原刊](https://www.mathnet.ru/links/1d5972662381c0286d9e0202960eed26/mzm5015.pdf#page=2)，第 519 页定义，第 520 页主定理，第 520–521 页引理 1 与证明开头。[期刊入口](https://www.mathnet.ru/rus/mzm5015)，[英译 DOI](https://doi.org/10.1007/BF01138311) | 原作以直径 1 归一化。$J(\ell_1^p)=p/(p+1)$ 当且仅当存在 $p+1$ 阶 Hadamard 矩阵。引理 1 用对偶极点及接触点重证维数上界。直接覆盖矩形的无保护数值，需另说明预算足够时保护自动成立。 |
| S. V. Berdyshev (1998)，[俄文原刊](https://www.mathnet.ru/links/c94b4e8bcbb8770217359978c3abd17c/timm469.pdf#page=3)，第 97 页定义 (1)–(2)，第 98 页引理 1，第 99 页 $M(E), M^*$ 定义及主定理，第 100 页式 (4)–(5)。[稳定入口](https://www.mathnet.ru/eng/timm469) | 自中心限制在该闭凸集内。原文 $M^*$ 的 $n$ 个顶点有一项为 1，其余为 $-1/(n-1)$。取 $n=4$，乘 $3s/4$ 后加 $(3s/4)(-1,-1,-1,3)$，就是 R252 的 $(A,-B,-C,Y)$。见[归约第 4 节](../../06_实验与结果/reviews/R256/REDUCTIONS.md)。原文自中心的取值域与 R252 不同。严格保护时该平移后的四世界凸包在 $Y$ 上严格为正，但共享动作只能为零。 |
| X. Li，[Upper bounds for Jung constants of $\ell_1^d$，arXiv:2610.14055v2](https://arxiv.org/pdf/2610.14055v2#page=1)，第 1–2 页推论 1.2、引理 2.1 式 (1)–(3) 与历史说明 | 给出 $\ell_1$ 的接触点加权式和单个权重上界 $R\le1-\alpha_j$，取最大权对应 R252 中的 $2(W-L)/W$。这里只对照估计结构。该引理写在 $\ell_1^d$，一般有限空间的同型估计另有直接证明。第 2 页将所需的 $4k-1$ 维结论归于 Dol’nikov。未依赖新版高维扩展或其形式验证。 |
| A. R. Alimov 与 I. G. Tsar’kov (2019)，[综述](https://www.mathnet.ru/links/3a7310b4b0878cf5c141c35b3b4d7e1f/rm9839_eng.pdf#page=57)，第 831、834–835 页定理 15.1、17.1，式 (18.1)–(18.2) | 作为追溯俄文原作的入口。自中心、空间对的 Jung 常数和通常 Jung 常数分属不同定义。第 17 节涉及自中心时，采用 Berdyshev 原文第 97 页限定的闭凸集。若忽略凸性，两点集的自半径就等于直径。 |
| F. Bohnenblust (1938)，[Convex Regions and Projections in Minkowski Spaces](https://www.jstor.org/stable/1968786)，第 301–308 页 | 本轮仅核书目，JSTOR 正文未读到。需要的维数界由上列 Grünbaum 定理 1 和 Dol’nikov 引理 1 交叉支持。未用原刊页码虚指定理。 |

## 2　条件中心、最优恢复和限制逼近

1. **有向区间的可行性。** R. T. Rockafellar (1969)，[The Elementary Vectors of a Subspace of $R^N$](https://sites.math.washington.edu/~rtr/papers/rtr020-ElemVectors.pdf#page=8)，第 111–112 页 §4 定理 3。已重读原定理及关于有限性的说明。只要逐坐标区间非空，用 $K=S$ 代入，就把是否存在合格共享动作化为检验 $S^\perp$ 中全部极小支撑向量。误差半径 $R$ 与保护上限同时截断即可给出 R252 固定集合的商式。上确界跨所有真值集的达到与平移须再证。
2. **条件半径。** M. Casini、A. Garulli 与 A. Vicino (2006)，[作者稿第 4 页定理 1，式 (20)](https://www3.diism.unisi.it/~casini/pdf/Automatica_2006.pdf#page=4)，[期刊入口](https://www.sciencedirect.com/science/article/pii/S0005109806000574)。已核定理陈述及式 (21) 的不同用途。无保护时取 $\mathcal F=Z,\mathcal M=S$，条件半径等于自由半径和最小包围盒内至 $S$ 最大距离两者之大。加保护后可对每个 $R$ 重新造盒，见[R246 书目第 3 节](../保真与共享几何/README.md)。该文的全局输入设计模型另有假设。
3. **最优恢复。** M. Ettehad 与 S. Foucart，[Instances of Computational Optimal Recovery: Dealing with Observation Errors](https://foucart.github.io/publi/OR_Uncertainty_v2.pdf#page=3)，作者稿第 3–4 页式 (8)–(11)、定理 1。式 (9) 用一个中心向量最小化对固定观测可行集的最大范数误差。多面体模型可化成线性规划。一般情形中中心在整个输出空间，且没有零动作保护。按固定输入补上 $a\in S$ 及保护盒并不难，但这不决定不同输入的最坏两半径之比。
4. **受限逼近。** S. Foucart 与 V. Powers，[Basc，作者稿第 1–2 页式 (1) 及范围约束](https://foucart.github.io/publi/CAbySDP_v4.pdf#page=2) 允许导数或函数的双边限制，目标为区间上的多项式或样条逼近。有限维离散问题更接近 [Watson (1974)](https://epubs.siam.org/doi/10.1137/0711056) 与 [Brannigan (1985)](https://epubs.siam.org/doi/10.1137/0722001)。后二者仅核出版方摘要，不能据摘要认定有无同一保护曲线。对 R252，复制设计矩阵两份，目标分别为各坐标下端和上端，再加由平方保护导出的线性不等式，即为固定输入下的离散受限一致逼近。

## 3　整点、行列式及插值

- F. Ekbatani、B. Natura 与 L. A. Végh，[Circuit imbalance measures and linear programming，arXiv:2108.03616v2](https://arxiv.org/pdf/2108.03616v2#page=7)，第 3 页定义，第 7 页命题 3.1。对转置设计 $A^\top$ 取列基，命题中矩阵的最大单个绝对元素在所有基中最大化，就得到行关系的最大 $L/m$。原文说明这一项来自 Dadush 等，更早入口已在 [R246 书目](../保真与共享几何/)。
- M. Nevskii，[On Some Estimate for the Norm of an Interpolation Projector，arXiv:2205.03658v1](https://arxiv.org/pdf/2205.03658v1#page=2)，第 2 页式 (1)–(2) 和式后说明。插值范数是重心坐标绝对和的最大值，也是替换行的行列式绝对值之和除以基行列式绝对值。凸多胞体可只看顶点。完整矩形格网含顶点，有限格网与其凸包给相同的插值范数。保护条件逐行依赖绝对读数，不能据此同样略去内部格点。
- **归约界限。** R252 中跨度积 $G$ 恰为最大 $L/m$，$1+2G$ 恰为最坏插值范数。前者由整数行列式和一个取等三角形即可求出。后者对稀疏五点加点前后均为 5，严格保护倍率从 5 降至 $13/3$。这排除了把经典插值放大本身当作保护定理。详见[比较与证明](../../06_实验与结果/reviews/R256/REDUCTIONS.md)。

## 4　鲁棒预测的不同目标

| 已核原文 | 和本题最接近的结构及可区分的地方 |
|---|---|
| A. Panagiotelis 等，[Forecast reconciliation，Monash WP 18/19](https://www.monash.edu/business/ebs/research/publications/ebs/wp18-2019.pdf#page=11)，第 11–12 页定理 3.1 及其后说明 | 同有已知线性空间与每次实现上的误差保证。正交投影保护全体平方和，原文明确指出个别序列可能变差。取 $S=\{(a,a)\}$，真值 $(0,0)$，初报 $(0,2)$，投影 $(1,1)$ 就使首项变差。若基线已在 $S$，投影基线只得原基线。 |
| N. Martinez、M. Bertran 与 G. Sapiro，[Minimax Pareto Fairness，arXiv:2011.01821v1](https://arxiv.org/pdf/2011.01821v1#page=3)，第 3 页定义 3.3–3.4 | 在 Pareto 前沿最小化最坏组风险。若风险向量候选为 $(0,4)$ 和 $(1,1)$，两者均在前沿，后者最小化最大风险，却损害第一项。可预先把基线限制写入假设集，这只是重述约束。 |
| J. Han、M. Banerjee 与 Y. Sun，[Maximin Relative Improvement，arXiv:2602.04155v2](https://arxiv.org/pdf/2602.04155v2#page=2)，第 2 页式 (3) 及前置严格不等式 | 最大化最小相对改善。将组取为真值，零基线，平方误差。两个标量 $d=1,3$ 时其目标等价于最小化 $\max(|a-1|,|a-3|/3)$，最优 $a=3/2$。严格保护下最小化最大绝对误差给 $a=2$。若某组 $d=0$，零基线已完美，该文要求的正分母消失，而这恰是 R252 的关键见证。 |
| M. Scauda、T. Freidling 与 Q. Zhao，[Counterfactual Optimization of Policy Interventions，arXiv:2608.20505v1](https://arxiv.org/pdf/2608.20505v1#page=3)，第 3 页式 (1)，A3–A6 | 有基线与可调预算。目标为平均效用，预算约束在给定耦合族下的最坏期望损害，允许随机转移。一般正预算下，控制期望不能要求每个坐标及真值同时合格。 |

本次没有从这些工作核到同一保护条件、自由与共享动作、同空间真值及逐地址紧倍率同时出现的结论。一次给定观测的优化、最坏集合的上界、达到该界的同一批真值必须分开叙述。检索局限见[记录](SEARCH.md)。
