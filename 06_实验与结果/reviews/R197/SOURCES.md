# 原文证据与依赖边界

以下按 [英文稿](main.tex) 的文献编号列出实际核读位置。证据等级均为**原论文指定段落已核**，使用所列预印本版本的页码和编号。没有逐页审计论文全部结果，也未核清后续勘误、所有期刊版本或优先权。本文自证所用有限形式，引用用于注明已有结论和方法来源。

1. S. Chewi 与 A.-A. Pooladian，[An entropic generalization of Caffarelli’s contraction theorem via covariance inequalities](https://arxiv.org/pdf/2203.04954v1#page=4)，2022，第 4 页 Lemma 1。核读势的 Hessian 与条件协方差之间的尺度因子。本文第 5.2 节中对有限个格心直接微分式 (16)，用到的是格心条件协方差除以 $\varepsilon$。真实格内随机性另入 $D_0$。未引用该文的收缩定理，也不要求本题倾斜律满足其曲率条件。
2. D. Cordero-Erausquin，[Transport inequalities for log-concave measures, quantitative forms and applications](https://arxiv.org/pdf/1504.06147v2#page=10)，2016，第 10 页式 (20) 与第 11 页 Lemma 8。核读熵分解的矩阵余项和位移中心化条件。R188 采取最优映射路线。本文第 5.3 节的矩阵为条件协方差，使用两个条件熵的上下界，只保留半个迹余项。因此这里说明方法联系，不将原式移植到离散格心，也不需援引映射正则性。
3. J. Mourtada，[Universal coding, intrinsic volumes, and metric complexity](https://arxiv.org/pdf/2303.07279v2#page=15)，2025，第 15–16 页式 (3.3)、Proposition 3.2 及证明，[第 18 页 Theorem 4.1](https://arxiv.org/pdf/2303.07279v2#page=18)。核读高斯表示、非凸集合的宽度上界和按距离收缩的比较。其 $W(B/\sqrt{2\pi})$ 对应本文 $\mathcal J(B)$，其对数对应高斯最小最大遗憾。本文 Lemma 3 用有限高斯插值、等长提升重证。没有把比较定理本身列作本稿新结果。
4. O. Rioul，[Information theoretic proofs of entropy power inequalities](https://arxiv.org/pdf/0704.1751v2#page=10)，2010，第 10–15 页，尤其 Proposition 5 的条件得分关系、第 13 页式 (35) 与 Proposition 7 的熵导数。本文仅取高斯卷积，对有限归一指数权重乘高斯密度的特殊类直接微分，给出式 (15) 的切线版本。该文也追溯更早证明。本次对 [Stam 1959](https://www.sciencedirect.com/science/article/pii/S0019995859903481) 只核到出版书目，未据此断言原文有本稿版本。

**哪些步骤需要外引。** 比较定理、熵正则耦合协方差恒等式、输运余项与热流得分方法已有原文先例，工作稿保留上述引文。用于结论的特殊形式都在正文推导，包括单纯形固定点的计数证明。若删掉第 5 节换回旧的最优映射论证，仍须补回 [R188 的存在性、正则性与积分条件](../R188/TRANSPORT.md#L23)，不能只凭凸势几乎处处二阶可微直接换元。
