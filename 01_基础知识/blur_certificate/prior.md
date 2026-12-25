# AB02　动手前的近邻文献核对

以下为公开检索时实际核对的范围。这里做技术去重，未做穷尽的首创检索。只查原始论文的公开文字，不取外部数据或实现。

| 近邻 | 已有主张和本项保留的区别 |
|---|---|
| Anderson、King，[Toward High-Precision Astrometry with WFPC2. I. Deriving an Accurate PSF](https://arxiv.org/abs/astro-ph/0006325) | 直接查看作者预印本摘要。应区分光学 PSF 和像元采样共同形成的有效响应。本文不将此区分作为创新，拟利用积分后误差对任意亚像素材质的上界。 |
| [Blur-Aware Disparity Estimation From Defocus Stereo Images](https://openaccess.thecvf.com/content_iccv_2015/papers/Chen_Blur-Aware_Disparity_Estimation_ICCV_2015_paper.pdf)，ICCV 2015 | 由论文首页检索摘录核对不同失焦下的视差估计、相对模糊模型及交替更新。直接打开论文链接失败，未完成全文方法核对。这里不拟提出另一个失焦估计算法，研究已标定及有界误差时怎样排除整段候选高度。 |
| Baker、Sim、Kanade，[A Characterization of Inherent Stereo Ambiguities](https://publications.ri.cmu.edu/storage/publications/pub_files/pub2/baker_simon_2001_4/baker_simon_2001_4.pdf)，ICCV 2001 | 直接核对原文首页。完整光场可辨识性问题与有限个卷积积分读数有不同信息量。本文要在有纹理的地表给出有限读数同像对，不能将它误读为反驳完整光场定理。 |
| Kuusela、Stark，[Shape-constrained uncertainty quantification in unfolding steeply falling elementary particle spectra](https://arxiv.org/abs/1512.00905) | 直接查看作者摘要，核对反卷积问题中由可行集合给出保守推断、离散化与覆盖的困难。该文是有统计校准的形状约束反问题。这里的界是固定成像误差下的确定性结果，不赋予频率学置信度。 |
| [Rigorous Computer Solutions of Infinite-Dimensional Inverse Problems](https://digicoll.lib.berkeley.edu/record/86241/files/228.pdf) | 由原报告在线检索摘录核对无限维逆问题用拉格朗日对偶给界的既有思路，直接打开全文失败。对偶上界并非本项首创。 |

候选差异点是把有限像元与正光学核合在一次误差传播中，用检测器分块共享的一阶矩保留相邻读数的耦合，并对两景不同核构造不枚举跨景事件顺序的积分对比。是否实际改善可判定范围取决于后续预登记合成检验，不能以检索没有发现完全同式为优先权证据。
