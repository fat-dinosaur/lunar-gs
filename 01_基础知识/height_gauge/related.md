# 近邻工作与主张边界

检索核对日期为 2026-12-26（本地日历）。以下为定向查证，未做系统综述或首创性认定。真实相机参数和推扫代码取自本仓的[局部标定](../affine_a11/README.md)、[逐行模型](../../04_月球数据/orbit/README.md)，沿用其来源记录。

| 工作与查证范围 | 已有内容 | 本专题需区分的内容 |
|---|---|---|
| Tomasi 与 Kanade，1992，[正交成像的形状运动分解](https://people.eecs.berkeley.edu/~yang/courses/cs294-6/papers/TomasiC_Shape%20and%20motion%20from%20image%20streams%20under%20orthography.pdf)，核对摘要及秩结论 | 质心化像点矩阵的三维低秩结构 | 按参考影像平衡使两个坐标分量消失，剩下多坑高差的秩一关系。低秩本身已有先例 |
| Triggs 等，2000，[Bundle Adjustment — A Modern Synthesis](https://ugweb.cs.ualberta.ca/~vis/courses/CompVis/readings/3DReconstruction/bundleadjustment.pdf)，核对规范自由度与基准选择相关段落 | 联合调整中坐标基准和自由度、约束与不确定性 | 固定参考与允许参考有列偏移给出不同高度零点条件。固定参数不能替代实测外部定标 |
| Belhumeur、Kriegman 与 Yuille，1999，[The Bas-Relief Ambiguity](https://vision.ucsd.edu/index.php/publications/1999/bas-relief-ambiguity)，核对作者页摘要及[论文](https://www.cs.jhu.edu/~ayuille1/PubsJournal/J52BelhumeurKriegmanYuille99.pdf)相关段落 | 正交成像、未知光照与反照率下的广义浅浮雕歧义 | 这里的变换形式也有倾斜与起伏缩放。限制关系来自已知视线方向、未知影像仿射和共同点对应。已知多太阳方向可能破坏光度等价 |
| Jacobsen，2017，[卫星影像定向与高度模型](https://isprs-archives.copernicus.org/articles/XLII-1-W1/257/2017/isprs-archives-XLII-1-W1-257-2017.pdf)，核对摘要及正文平移、仿射偏差校正讨论 | 影像二维仿射偏差校正会诱发地形整体倾斜，姿态误差和颤振也需处理 | “会产生倾斜”已有直接前例。此处求给定视差系数时所有可精确相消的高度场，并将特定坑深的相对缩放和锚方向联立 |
| Aira 等，CVPR 2025，[Gaussian Splatting for Efficient Satellite Image Photogrammetry](https://openaccess.thecvf.com/content/CVPR2025/papers/Aira_Gaussian_Splatting_for_Efficient_Satellite_Image_Photogrammetry_CVPR_2025_paper.pdf)，只核对检索可见的 PDF 第 3、7 页片段，直接打开失败 | EOGS 用局部相机近似进行卫星高斯投影 | 本工作检查在中心与三维协方差同步变化时，哪些参数会保持相同足迹和亮度。未复现 EOGS 训练 |
| Song、Kim、Qin，2026，[SatSplat v1 §3.2–3.3](https://arxiv.org/html/2606.28581v1)，核对正文式 (6)–(15)，预印本 | 使用基于高度的排序、仿射 2DGS 和 $2\times4$ 相机增量，另有太阳可见性和法线项 | 若仅考虑几何投影，任意自由 $2\times4$ 增量可改变视线方向。限制为影像仿射需要增量线性部分消灭原射线核。这里未证明该方法包含日照和正则项的完整损失不变 |
| Wagner 等，2026，[RPC-GS](https://arxiv.org/abs/2606.06690)，核对 arXiv 摘要，预印本 | 直接通过 RPC 投影高斯中心与协方差，以减少局部近似误差 | 本次用 NAC 物理推扫模型，检验有限区域的微小非线性是否足以破坏给定相消。没有比较两者重建精度 |
| Bou 等，2026，[Product-Level RPC Refinement](https://arxiv.org/pdf/2612.24485)，核对 v1 §3.4 与表 4，预印本 | 用公共三维平移协调不同图块局部解，研究倾斜等其他基准模型，并给未定的公共平移加弱先验 | 这里研究单个共视图块内影像改正与高度场的联合等价，最小化改变指定坑深的前向位移代价。未评价整景 RPC 拼接 |

## 值得作为候选贡献继续检验的部分

1. 在物理射线方向固定、允许影像平面仿射时，对任意离散高度场给出完整的相消分类，进一步得到任意平衡高差变化所需的最小残差和达到该值的构造，见[式 (2)、(4)](theory.md)。优先核查仿射重建自标定、可估函数和偏差补偿文献是否已有同一特例。
2. 从坑深目标反推最少控制量与锚方向。验证用独立控制获得的视差方向增益是否能减少跨景的深度漂移，同时保留自由倾斜的误差记录。应和只有平移、六参数平面仿射、八参数相机增量、受限仿射四种设定比较。按事先固定的材料点、无效比例和独立足迹报告结果。
3. 从拟合位移场或姿轨协方差给出外部梯度、曲率预算。若预算允许完整吸收预设浅坑，应将其标为不可区分。若预测下界明显超过独立几何误差，仍旧重建失败，优先检查对应、遮挡、反射、足迹、数据覆盖与模型错配。不能把失效归咎于某一个尚未隔离的模块。

上述实验里最明显的可证伪点包括参考方向未标定、配准实际只能沿扫描行变化、亮度受独立已知太阳方向约束、重排序改写渲染、以及全推扫的局部非线性。在这些条件下，必须重算允许的等价空间。现有证据尚不足以声称得到新的月面精度纪录或证明可独立发表。
