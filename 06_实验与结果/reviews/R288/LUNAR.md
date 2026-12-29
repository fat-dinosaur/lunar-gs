# R288　月面实例、低太阳角台架和共同几何

按最容易混淆的实验量区分。A 为直接读到列出的原文位置，A− 为版本或呈现有限制的正文，B 为首面或摘要，C 仅作正式书目定位。每个数值只属于所引实验。

## 一、同站反复换光，月球车已有强先例

**最危险的先例是同站多次双目、注册和融合。** Wan 等，[*Enhanced Lunar Topographic Mapping Using Multiple Stereo Images Taken by Yutu-2 Rover with Changing Illumination Conditions*，2021](https://doi.org/10.14358/PERS.87.8.567)，[ASPRS 期刊公开件，印刷页 567，摘要与引言开头](https://www.asprs.org/a/publications/pers/2021journals/09-21_August_Flipping_Public.pdf#page=41)（B）。两处玉兔二号导航相机数据，在同一位置、变化照明下取多对双目。方法列出稠密匹配、三维点云生成、点云配准与融合，作者报告比单对有更完整的覆盖和更多地形细节。这已足以否定“首次用月面同站不同照明双目互补”。未核页 568–576，不能据摘要确定每站灯数、是否还联合匹配、融合门限或独立高程精度。优先补此缺口。

更早的工程公开也约束了“补洞”主张。刘斌等，[CN108305237B，权利要求 1、4 与实施步骤 6.4–6.5.2](https://patentimages.storage.googleapis.com/2b/f2/1a/9bb54b2d3abcb5/CN108305237B.pdf)（A，申请公布 2018-07-20，授权公告 2021-09-21）。同组影像太阳方位和高度相同、交会角大于 10°，组间光向可以改变。每组建 DEM，按平差误差和空洞数选底图，每个空洞点从其他 DEM 搜索半径 1 或 2 个格距的邻点，按平差精度和距离加权。该公开支持对选择和填补分别设对照。专利描述没有提供本题联合代价优于逐灯后选的验证。

**光度算法用了哪几幅，必须逐张数。** Peng 等，[Remote Sensing 2021，13，2975](https://doi.org/10.3390/rs13152975)，[PDF v2，图 1、§4.3 页 17–20，表 3–4、图 11–14、式 (35)](https://res.mdpi.com/d_attachment/remotesensing/remotesensing-13-02975/article_deploy/remotesensing-13-02975-v2.pdf#page=17)（A）。2019-08-07 固定站位取三对 Navcam，太阳高度 17°、16.2°、11.4°。光度重建用三张左图，按透视共线关系和反射模型估计地形方向，再带谱正则积分。二维 Otsu 得到的三张阴影掩膜取并，选连续无影区比较。第一对双目经 SGM、最小二乘细匹配和交会生成参考高程。

这项实验证明真实月面上可以尝试多光照光度重建。排掉任一景的阴影，无法回答只在一灯见光的位置能否获益。参考复用了第一张左图，不能等同外部独立测高。也不能据共同任务名假定它和 Wan 等用了完全相同的站位或处理。该刊[版本记录](https://www.mdpi.com/2072-4292/13/15/2975/notes)列有 2021-07-29 更新版 PDF 及其后 HTML 更新，不能据更新日期推断具体学术更正。

## 二、最像本题的台架和最强的轨道反例

- [NASA Ames POLAR 入口](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/)与[说明书 V1.4，2023-10-09，页 5–9，Illumination、Data Collection、表 1–2](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/PolarDB_Readme.pdf#page=5)（A）。四盏卤钨灯依次照明，方位标称 30°、180°、270°、350°，高度约 8°。台架灯距地形中心约 4 m，光强和方向随位置变化，边框也投影。相机基线 30 cm、12 位线性灰度，多档曝光。灯号可作同灯配对键，单靠名义角度不能给每点两条已标定平行光。Wong 等，[NASA 2016 海报 Analysis 段](https://ntrs.nasa.gov/api/citations/20160011187/downloads/20160011187.pdf)（A）把块匹配点云同已配准的参考比较，考察密度、精度和危险检测。该段没有说明跨灯同标签优化。
- Hansen 等，[i-SAIRAS 2024，表 1–3、§5A](https://publications.ri.cmu.edu/storage/publications/2025/03/i-SAIRAS2024_Hansen_POLARTravDataset.pdf#page=4)（A）的 POLAR Traverse 用 40 cm 基线，两个行进方向配 20°、150° 形成四组。COLMAP 用近似初姿态，在每组内混合多个俯仰和高度，表 3 平均重建误差 0.186 px。这个量不能当成本题两灯帧之间的配准误差或深度真误差。
- Alexandrov、Beyer，[Earth and Space Science 2018，§§3.2–3.6、5.3，表 3、图 3](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2018EA000390)（A）。LROC NAC 高纬实例先做双目，五幅里选四幅做 Lunar-Lambert 形状恢复，设逐景阴影阈值，放开地形、反照率和曝光。原分辨率双目为参考，十倍粗化的双目初始化，比较前对齐。该例与参考的平均绝对差由 2.34 降至 1.11 m，标准差由 3.31 降至 2.05 m。不用阈值时原文称平均误差 1.33 m、标准差 1.58 m，后者反而更小。阈值作用不能从整个流程的前后差独立读出。该例也没有独立于源图的真值。

## 三、将灯条件带入特征、隐式场和高斯

| 实读和定位 | 已有机制 | 对本题的反证或限制 |
|---|---|---|
| Zhao 等，[MVPSNet，ICCV 2023](https://doi.org/10.1109/ICCV51070.2023.01151)，[§§3.1–3.4 式 (1)–(3)、表 5](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhao_MVPSNet_Fast_Generalizable_Multi-view_Photometric_Stereo_ICCV_2023_paper.pdf)（A） | 共享编码器输入图和光向量，同眼跨灯取特征最大值，再做平面扫描代价体，训练用法向和深度。 | 特征池化不等于原始 DN 最大值。三视点三灯训练，DiLiGenT-MV 三视点测试，1、4、10、96 灯的平均 Chamfer-L1 为 1.237、0.883、0.855、0.892 mm。表中没有两灯，且多灯不保证单调更好。 |
| Yang 等，[PS-NeRF，ECCV 2022](https://doi.org/10.1007/978-3-031-19769-7_16)，[§§3.1–3.3，图 2–3](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136610263.pdf)（A） | 多光图得到的非标定光度法向指导体密度几何，再做逆渲染。 | 共同几何和照明条件分离已有隐式表示先例。两灯能否提供同质法向先验须单独证明。 |
| Chen 等，[PS-GS，预印 v1，页 4–7 图 1、式 (8)–(15)、表 1–3](https://arxiv.org/pdf/2507.18231)（A），[期刊条目](https://doi.org/10.1016/j.cag.2026.104561)（C） | 第一阶段光照均值图、掩膜、非标定光度法向正则预训练 2DGS。第二阶段结合可见性与照明、材质建模优化几何。多光比较用 15 视角各 16 灯训练、5 新视角各 96 灯测试。 | 表 3 去入射光正则时 PSNR 37.92、法向 MAE 5.64°，完整模型 37.67、5.57°。去法向项为 7.02°。法向与图像分数可不同向。不能换算为四图地形误差。 |
| Prosvetov 等，[DAMDID 2024，§§2–3、表 1 和图 8 前合并规则](https://damdid2024.frccsc.ru/files/papers/DAMDID_2024_paper_65.pdf)（A），[相关期刊书目](https://doi.org/10.1016/j.ascom.2025.100953)（C） | 模拟月轨，太阳高度 15°、30°。Metashape 稀疏云初始化 SplatFacto，在摄影测量云 2×2×2 非重叠窗口点数小于 4 时从高斯云补点。 | 表 1 摄影测量、高斯、合并的 RMSE 为 0.411、0.436、0.393，表内未标单位。后两者 Hausdorff 均 5.21。作者提醒对齐与边缘影响。必须与同初始化、同补洞规则比较。 |
| Jiang 等，[MoonGS，预印 v1，§IV A–B，表 I、图 8、页 10](https://arxiv.org/pdf/2610.07110)（A） | 稀疏图像对驱动高斯，改变模拟太阳方位。实拍嫦娥图像按三种照明情形给定图像对作定性比较。 | 表 I 按四个参考视点渲染三个新视图。作者在页 10 提及输入光照差异很大时可有可见边界。没有据该图获得同站两对同光双目的联合作用或独立测深证据。 |

另有 [Wang 等，Pattern Recognition Letters，2026](https://www.sciencedirect.com/science/article/pii/S0167865526002072)（[DOI](https://doi.org/10.1016/j.patrec.2026.06.005)，B），摘要提及月面重建的由粗到细几何先验。未读方法全文，不将其列为四图直接算法，也不以此排除重合。上表两条相关期刊书目只用于追索，所有页码和数值归各自的会议稿或预印稿。
