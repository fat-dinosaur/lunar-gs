# 方法归属与引用边界

[首页](README.md) · [已知因子](KNOWN.md) · [误设](ROBUST.md)

本审查用公开原文、作者版和题录核对下列联系。只核查相关段落，不据此宣称首创或完成全领域检索。

| 工作与实际查阅范围 | 与本问题的关系 |
|---|---|
| García Rasines 与 Young，[Splitting strategies for post-selection inference](https://arxiv.org/abs/2102.02159v2)，作者版摘要、引言及方法背景。Leiner、Duan、Wasserman、Ramdas，[Data Fission](https://doi.org/10.1080/01621459.2023.2270748)，另核[作者版 v9](https://arxiv.org/abs/2112.11079v9) 引言、分布拆分讨论 | 已知协方差下对同一高斯向量加减外部噪声、用拆分后的两部分选择与推断已有明确来源。一般 data fission 也容许有可处理条件分布的相依拆分。不能把高斯独立性本身列作 E025 创新。 |
| Berk、Brown、Buja、Zhang、Zhao，[Valid post-selection inference](https://doi.org/10.1214/12-AOS1077)，核[作者版摘要与引言](https://arxiv.org/abs/1306.1059v1) | 对预先覆盖的集合做同时推断，使后续选择仍有效。这里先由训练帧把随机方向族固定，再在同一事件内允许全数据选步。目标是本次两个已实现损失之差，与回归子模型系数目标有别。 |
| Oliveira、Lei、Tibshirani，[Unbiased Risk Estimation in the Normal Means Problem via Coupled Bootstrap Techniques](https://arxiv.org/abs/2111.09447v3)，核摘要 | 同一类耦合扰动也用于增噪问题的无偏风险估计。这里不对任意自适应改善估计声称无偏，也没有把增噪后训练器的期望风险等同于当次全数据基准更新的真实改善。 |
| Dharamshi、Neufeld、Gao、Bien、Witten，[Decomposing Gaussians with Unknown Covariance](https://arxiv.org/abs/2409.11497v1)，核作者版摘要、定理 2 后的双份条件律及第 5.2 节，另有[期刊版](https://doi.org/10.1093/biomet/asaf057) | 单份未知协方差高斯的普适独立分解有根本限制。协方差不匹配时两份相关，可以使用条件律。这里的修正对每个假设的真协方差先构造枢轴，再对允许集合取最坏得分，未绕开该限制。 |
| Dufour，[Monte Carlo tests with nuisance parameters](https://doi.org/10.1016/j.jeconom.2005.06.007)，核[作者所存期刊版](https://jeanmariedufour.research.mcgill.ca/Dufour_2006_JE_MCT.pdf)摘要、引言 | 有限样本模拟检验依赖交换秩。本文的阈值取整、平局与随机性边界在 KNOWN 第 3 节直接证明。 |
| McCoy 与 Tropp，[From Steiner Formulas for Cones to Concentration of Intrinsic Volumes](https://arxiv.org/abs/1308.5265v5)，核摘要与作者稿中锥投影背景 | 高斯到凸锥的投影具有成熟的几何理论。本文只用投影变分式，在秩二直接按极角积分，无须估计锥内蕴体积。 |
| Anderson，[The integral of a symmetric unimodal function over a symmetric convex set and some probability inequalities](https://doi.org/10.1090/S0002-9939-1955-0069229-1)，1955，[题录](https://cir.nii.ac.jp/crid/1361981469841012736)及[后续论文的定理回顾](https://www.sciencedirect.com/science/article/abs/pii/S0167715224000634) | 只使用对称凸集上的单调性，不使用等号刻画。AMS 原文链接本次未能打开。ROBUST 第 2 节给出所需特例的几何论证；矩阵包络精确一维化不依赖此项。 |

适合对外报告的本题推论是全数据基准的代数消去、方向族的共同支撑界及双损失停步规则，以及误设下的共同劣化构造和协方差包络最坏得分。仍需单独审查新颖性、实际功效和模型可迁移性。任何一条文献都不提供真实月面误差满足该模型的证据。
