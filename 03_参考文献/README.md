# 月球精细地形重建文献索引

**先读 [重点综述与技术路线矩阵](重点综述与技术路线矩阵.md)**，再按下表回查原文。[复现与数据独立性核查](复现与数据独立性核查.md) 记录代码版本、入口和实验前的检查步骤。[BibTeX 文献库](参考文献.bib) 保留原有引用键。

**LNEM 的评价依据**　作者用 NAC DTM 或 SLDEM 提供监督深度，以 LOLA 激光测高点检查高程。公开材料尚不足以逐轨排除监督产品和检查点的同源关系。原始误差、去偏误差和跨轨离散度回答三个不同的问题，详见 [原文表 5、8](https://openaccess.thecvf.com/content/CVPR2026/papers/Lee_LNEM_Lunar_Neural_Elevation_Model_CVPR_2026_paper.pdf) 与 [补充表 A4–A6](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Lee_LNEM_Lunar_Neural_CVPR_2026_supplemental.pdf)。

核查日期为 2026 年 12 月 26 日。P01–P06 沿用学习资料包编号，其他编号仅在本专题使用。链接指向本次据以判断的原文版本、作者项目页或机构记录。表内注明只查摘要或沿用旧条目的情况。表号以所链版本为准，会议论文和期刊元数据见文献库。

## 月球轨道重建与近景对照

| 编号与来源 | BibTeX 键 | 建议核对的位置和问题 |
|---|---|---|
| L1 [LNEM · CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Lee_LNEM_Lunar_Neural_Elevation_Model_CVPR_2026_paper.pdf) | `Lee2026LNEM` | 图 2、式 (3)、(7)–(10)、表 3–8。逐行位姿如何进入训练和评价？另见[补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Lee_LNEM_Lunar_Neural_CVPR_2026_supplemental.pdf)。 |
| L2 [增强重投影 · LPSC 2026 摘要 1924](https://www.hou.usra.edu/meetings/lpsc2026/pdf/1924.pdf) | `Song2026Reprojection` | 第 1–2 页，Apollo 15 的三维距离与阴影伪影。 |
| L3 [轨道增强与几何一致性 · CVPR 2026 工作坊](https://openreview.net/pdf/27749652fa024dd1ca8709db6866729aef47fad4.pdf) | `Song2026Orbit` | 式 (8)–(11)、表 1、图 4。另见[作者组会议记录](https://view.kentech.ac.kr/publications)和[附件](https://openreview.net/attachment?id=SIlCWXhqAv&name=pdf)。 |
| L4 [MoonGS · arXiv v1](https://arxiv.org/pdf/2610.07110) | `Jiang2026MoonGS` | 摘要与实验，模拟图像指标和嫦娥影像定性展示的差别。 |
| L5 [月面实时语义与深度制图 · arXiv v1](https://arxiv.org/html/2603.18218v1) | `CasadesusVila2026Mapping` | II-A、式 (11)，LuPNT 模拟与相机深度误差。 |
| D5 [月球南极可信度引导立体匹配 · 2023](https://jdse.bit.edu.cn/sktcxb/cn/article/pdf/preview/10.15982/j.issn.2096-9287.2023.20230120.pdf) | `You2023ECSM` | [摘要](https://jdse.bit.edu.cn/sktcxb/article/doi/10.15982/j.issn.2096-9287.2023.20230120?viewType=HTML)、图 10–11，沙克尔顿坑缘的坡度对照。 |

## 高斯表示、相机与误差

| 编号与来源 | BibTeX 键 | 可借鉴的设计及迁移限制 |
|---|---|---|
| P01 [3DGS · 2023](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) | `Kerbl2023GS` | [原文](https://arxiv.org/abs/2308.04079) §3–6，投影、排序与增密。新视角质量不能说明坑深准确。 |
| P02 [2DGS · 2024](https://surfsplatting.github.io/assets/paper/paper.pdf) | `Huang2024_2DGS` | §4.2、附录 B，射线与面元求交。低不透明度时须标注深度回退规则。 |
| G1 [RaDe-GS · arXiv v2](https://arxiv.org/html/2406.01467v2) | `Zhang2026RaDeGS` | §3.2 式 (7)，单个高斯的峰值深度与多层合成分开。见[作者勘误](https://baowenz.github.io/radegs/)及[期刊版](https://doi.org/10.1145/3789201)。 |
| P03 [EOGS · CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Aira_Gaussian_Splatting_for_Efficient_Satellite_Image_Photogrammetry_CVPR_2025_paper.pdf) | `Aira2025EOGS` | 局部仿射与太阳视图、表 1。月面需另测近似残差。 |
| S1 [EOGS++ · ISPRS 2026](https://isprs-annals.copernicus.org/articles/XI-2-2026/217/2026/isprs-annals-XI-2-2026-217-2026.pdf) | `Bournez2026EOGSpp` | §4、表 1–2，光流平移与全色输入。整景偏移无法描述逐行误差。 |
| P04 [RPC-GS · arXiv v2](https://arxiv.org/html/2606.06690v2) | `Wagner2026RPCGS` | §4.2–4.4、表 2，原生 RPC 和射线深度。需另建并验证月球相机。 |
| P05 [SatSplat · arXiv v1](https://arxiv.org/html/2606.28581v1) | `Song2026SatSplat` | §3.4、式 (17)、表 2、§4.5，初始化和法线需拆开比较。另见[期刊记录](https://doi.org/10.14358/PERS.26-00025R2)。 |
| U1 [高斯泼溅的保形校准 · arXiv v1](https://arxiv.org/html/2612.15426v1) | `Ocal2026Conformal` | 图 2 与 RGB 残差定义。图像预测区间不能直接当作高程区间。 |

## 高程参考、阴影与撞击坑

| 编号与来源 | BibTeX 键 | 证据位置及用途 |
|---|---|---|
| P06 [DEM 术语 · 2021](https://doi.org/10.3390/rs13183581) | `Guth2021DEM` | 沿用原书目，作术语入口，本轮未复核正文。 |
| D1 [NAC 立体测图 · USGS 摘要](https://www.usgs.gov/publications/extracting-accurate-and-precise-topography-lroc-narrow-angle-camera-stereo) | `Henriksen2017NAC` | 多轨立体与 LOLA 剖面配准，[期刊原文](https://doi.org/10.1016/j.icarus.2016.05.012)。 |
| D2 [SLDEM2015 · NASA 摘要](https://ntrs.nasa.gov/citations/20170002253) | `Barker2016SLDEM` | SELENE TC 与 LOLA 共同构成[融合产品](https://pgda.gsfc.nasa.gov/products/54)。 |
| D3 [南极 LOLA 误差 · 2021](https://ntrs.nasa.gov/api/citations/20205009660/downloads/Mike%20Barker_%20Paper_%20Improved%20Lola.pdf?attachment=true) | `Barker2021LOLA` | 图 12–13、表 1，轨间空隙、坡度和插值误差。 |
| D4 [月面明暗恢复形状 · 2024](https://iopscience.iop.org/article/10.3847/PSJ/ad41b4) | `Boatwright2024SfS` | 方法中的 shadow thresholds，阴影孔洞怎样回填。 |
| C1 [月球简单坑 · 2017](https://data.boulder.swri.edu/ksinger/Stopar_etal_2017_depths_small_craters_Icarus.pdf) | `Stopar2017Craters` | 剖面提取与式 (1)，坑缘选择及误差传播。 |
| C2 [坑深测量综述 · 2018](https://onlinelibrary.wiley.com/doi/full/10.1111/maps.12956) | `Robbins2018Depth` | Profile 与 Maximum to Minimum Elevation 小节，深度定义如何改变结果。 |
| R1 [立体 DTM 质量 · 2021](https://www.mdpi.com/2072-4292/13/17/3511) | `Kirk2021Resolution` | 图 4，借鉴火星高分辨率参考面平滑试验，数值不外推月球。 |

[总体路线](../00_项目管理/总体研究路线.md) · [深度算例](../02_高斯泼溅学习/README.md) · [候选测区](../04_月球数据/README.md) · [项目首页](../README.md)
