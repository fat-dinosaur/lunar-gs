# R135　先例与证据范围

2026-12-27 核对。只记录定位与适用范围。以下文献提供方法背景，本文的高斯混合、弱热方程、迹计算及条件二次偏差公式均在本目录自行论证。

| 主题 | 原始来源与读取级别 | 能支持什么 |
|---|---|---|
| 充分性、完备性与无偏唯一性 | E. L. Lehmann、H. Scheffé，1950，Sankhyā 10(4)，305–340，[Part I 期刊记录](https://www.jstor.org/stable/25048038)及[原文转录](https://doczz.net/doc/700237/indian-statistical-institute)。期刊正文未直接取得，转录可定位第 3 节完备性讨论，OCR 有错序。部分原文 | 完备性与无偏估计的经典框架。固定噪声下本题直接用 Gaussian 指数倾斜证明，未依赖转录中的公式识别 |
| 二次泛函 | O. Collier、L. Comminges、A. B. Tsybakov，[arXiv:1502.00665v1](https://arxiv.org/pdf/1502.00665)，第 6 页式 (11) 后、定理 5 前的统计量，另见第 5 节。完整原稿可读，核对相关段落 | 已知白噪声时，稠密分支使用平方和扣去总噪声方差。未知尺度部分有稀疏度限制。该文研究风险率，不直接给出此处的协方差线段绝对偏差常数 |
| 方差分量的迹约束 | C. R. Rao，1971，[MINQUE](https://www.sciencedirect.com/science/article/pii/0047259X71900017) 及 [MIVQUE](https://www.sciencedirect.com/science/article/pii/0047259X71900194)，Journal of Multivariate Analysis 第 1 卷。出版方索引可读原摘要，全文未核 | 前者明确涉及二次型矩阵的线性迹约束，后者以方差分量的二次无偏估计和方差优化为目标。本题的目标是真形的确定性二次量，准则是偏差上确界 |
| 偏差与方差权衡 | A. Derumigny、J. Schmidt-Hieber，[arXiv:2006.00278](https://arxiv.org/pdf/2006.00278)，第 6 节，特别是定理 6.3。完整原稿可读，核对相关段落 | 多个分布比较可导出限制偏差时的方差下界。该结论带稀疏信号与方差条件，不能直接移作本文定理 |
| 特征值极值 | Ky Fan，[1951 年 PNAS 原文入口](https://pmc.ncbi.nlm.nih.gov/articles/PMC1063464/)。仅书目，正文访问受限 | 仅作特征值极值方法线索。本文所需的有限维变分式由在本征基中逐项检查直接证明 |

未系统排查所有版本、勘误或撤稿。没有从检索未命中推断首创，亦未把摘要或二手叙述当作已核全文。
