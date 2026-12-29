# R266 原文对照 · 截至 2026-12-29

[预案](PLAN.md) · [归约与证伪对照](README.md)

**最接近的整套传统基线**是 Goesele 等的尺度归一与斜面拟合，加上 Furukawa 与 Ponce 的面元网格。评价候选组合还须给这个基线同一组逐眼差分核。单独胜过原始 PMVS 不能排除输入预处理的贡献。

以下均已读所链版本的方法段或公式，证据等级为**部分原文**。代码与文档另标。下表只列核到的部分，右栏是本次归因判断。未核查全部附录、软件默认值及后续更正，不能据此断言作者从未讨论其他做法。未复制论文原件或代码。

## 多视立体与尺度

| 来源及可复查位置 | 原文支持 | 对本方案的约束 |
| --- | --- | --- |
| [Goesele 等，Multi-View Stereo for Community Photo Collections，ICCV 2007](https://grail.cs.washington.edu/wp-content/uploads/2016/09/goesele2007mvs.pdf#page=4)，§5.1 式 (4) 附近、§5.2、§6 图 3 及式 (6) 后 | 用共享特征估计相对分辨率。对每张参考图及邻居先作全图尺度调整，最低相对尺度低于 0.6 时调整参考图，高于 1.2 的邻图再调整。局部选视用去均值 NCC。用深度和两个深度偏移参数近似斜面，在邻图投影并优化。 | 近远视图先调整尺度、再优化局部斜面已有直接先例。这里的标量全图重采样没有给出逐候选的各向异性 PSF 补偿。 |
| [Gallup 等，Variable Baseline/Resolution Stereo，CVPR 2008](https://mordohai.github.io/public/Gallup_VariableBaselineResolutionStereo08.pdf#page=2)，§1.1 式 (1) 与基线、金字塔选择段 | 在视差误差固定的模型下，让基线和以像素为单位的焦距均随待测深度成比例变化。通过金字塔调尺度，力求不同深度的测深误差一致。 | 按候选深度调整采样尺度已有先例。选择视图基线和金字塔层级与同时匹配所有眼的椭圆 PSF 是两个问题。 |
| [Furukawa 与 Ponce，Accurate, Dense, and Robust Multi-View Stereopsis，2008 稿](https://www.cvl.iis.u-tokyo.ac.jp/class2017/2017w/papers/5.3DdataProcessing/Furukawa_Multiview_pami08a.pdf#page=2)，图 2、Patch Model、式 (1) 及其后几何优化段 | 三维矩形切面由中心、法向和参考图描述。其上布格，逐眼投影双线性采样，聚合参考图对各视图的 1−NCC，优化中心及法向。 | 共同三维网格、投影采样和法向估计均已有。这里矩形范围由参考图像素指定。固定米制范围仅改变支撑选择。 |
| [Bleyer、Rhemann、Rother，PatchMatch Stereo，BMVC 2011](https://bmva-archive.org.uk/bmvc/2011/proceedings/paper14/paper14.pdf#page=3)，§2.1 式 (1)–(3) | 逐像素搜索视差平面，按窗口内各位置的平面视差聚合加权代价。 | 是斜面假设与搜索的对照。公式采用经极线校正的双目几何，不能原样替代任意多视或推扫投影。 |
| [Schönberger 等，Pixelwise View Selection for Unstructured Multi-View Stereo，ECCV 2016](https://demuc.de/papers/schoenberger2016mvs.pdf#page=7)，§4.2 图 2、Resolution Prior | 用对应区域面积比及其倒数的较小者构造分辨率先验，另纳入交会角和入射角。提及可选的自适应重采样。 | 按尺度选视是重要对照。面积比为 1 也可能对应互相正交的长短轴，不能据面积比推出相同频响。 |
| [Scale-Aware Multi-View Reconstruction Using an Active Triple-Camera System，Sensors 2020](https://www.mdpi.com/1424-8220/20/23/6726)，§1 末段 | 用立体深度恢复物体的绝对度量尺度。 | 标题中的尺度在这一点上指物体尺寸。不能仅凭标题认定做过像素足迹匹配。 |

## 匹配共同模糊

| 来源及位置 | 原文支持 | 对本方案的约束 |
| --- | --- | --- |
| [Bradley 与 Beeler，Local Signal Equalization for Correspondence Matching，ICCV 2013](https://www.cv-foundation.org/openaccess/content_iccv_2013/papers/Bradley_Local_Signal_Equalization_2013_ICCV_paper.pdf)，§3.1、§4.1–4.3、图 5 | 理论模型按两信号中较低的可信最高频率设截止。实现用局部频率图和以候选匹配点为中心的金字塔，逐层寻找合适的匹配尺度。 | 按候选局部统一频率再匹配已有。理论中的理想截止与高斯衰减并不等价。 |
| [Chen、Zhou、Ahonen，Blur-aware Disparity Estimation from Defocus Stereo Images，ICCV 2015](https://www.cv-foundation.org/openaccess/content_iccv_2015/papers/Chen_Blur-Aware_Disparity_Estimation_ICCV_2015_paper.pdf)，模糊模型与式 (16) | 以圆盘核建模，按候选视差预测相对模糊，用平方直径差的符号选择哪侧补模糊，再计算代价。 | 已有随几何候选改变补偿核的先例。圆盘相对核为近似，不能援引为高斯矩阵恒等式。 |
| [Mannan 与 Langer，What is a Good Model for Depth from Defocus?，CRV 2016](https://cim.mcgill.ca/~fmannan/CRV16/Model.pdf)，式 (6)–(9)、(11)、图 3 | 正视平面高斯相对模糊采用方差差。另一做法将两图分别与对方 PSF 卷积。对圆盘核，高斯近似会出现失配。 | 差分高斯的标量形式和双边共同模糊都是已知方法。这是离焦估深模型比较，不能当作斜面多视实验。 |
| [Aniano 等，Common-Resolution Convolution Kernels，arXiv:1106.5065 v2](https://arxiv.org/pdf/1106.5065#page=2)，式 (2)–(3) 及随后的旋转对称说明 | 由多仪器图像卷积到共同 PSF，讨论方向相关性，并在该工作中利用近似旋转对称。 | 统一 PSF 独立于几何表示，且比二阶矩相同更强。 |
| **软件原始文档和源码** [radio-beam 0.3.10，Finding the smallest common beam](https://radio-beam.readthedocs.io/en/stable/commonbeam.html) 与 [deconvolve_optimized](https://radio-beam.readthedocs.io/en/stable/_modules/radio_beam/utils.html) | 把多幅图同心椭圆波束的共同目标写为最小外包椭圆，用边界采样近似并核验能否逐个解除原波束。源码用旋转后主次轴宽度的平方差及交叉项恢复所需椭圆。 | 半高全宽换成标准差只差固定比例。对高斯波束，求共同外椭圆再求差核已有直接工具先例。此处从目标波束扣除已知波束求平滑核，无需反卷积观测图像。本审计未执行该软件。 |

## 高斯渲染与几何约束

| 来源及位置 | 原文支持 | 对本方案的约束 |
| --- | --- | --- |
| [Zwicker 等，Surface Splatting，SIGGRAPH 2001](https://vcg.seas.harvard.edu/publications/20010101-surface-splatting/paper#page=3)，式 (5)–(6)、图 5 | 局部切平面参数化与透视雅可比，椭圆高斯仿射变换后和屏幕低通卷积，协方差相加。 | 椭圆加权平均重采样（EWA）直接覆盖坐标搬运和卷积代数。 |
| [Yu 等，Mip-Splatting，arXiv:2311.16493 v1](https://arxiv.org/html/2311.16493v1)，图 3、§5.1–5.2 | 用训练观测中的最高采样率约束三维基元，另用二维 Mip 核近似像素盒式积分。 | 保留至少一眼可支持的细节与让各眼达到相同模糊尺度是不同目标。不可把该论文当共同最粗带宽的直接依据。 |
| [Younes 与 Boukhayma，Anti-Aliased 2D Gaussian Splatting，arXiv:2506.11252 v1](https://arxiv.org/html/2506.11252v1)，§3.3 式 (11)–(17) | 在像素处线性化射线与面元交点映射，用像素到面元坐标的雅可比将屏幕 Mip 核带回局部坐标。式 (16) 在单位基元协方差上加相应矩阵。 | 最直接的逆向搬运先例。文中的局部坐标按面元尺度归一，本方案要求统一米制坐标。渲染单眼基元与对多眼观测补不同模糊须分开。 |
| [PGSR 作者稿](https://zju3dv.github.io/pgsr/paper/pgsr.pdf)，图 9、Multi-View Photometric Consistency、式 (10) | 用渲染法向和面距构造单应，将参考图 11×11 像素块映到邻图，以 NCC 约束多视光度。 | 高斯表示配合斜面多视 NCC 已有。可复制这一约束作为高斯侧基线，不能把只跑该约束称为完整 PGSR。 |

**检索边界。** 用普通网页搜索结合作者稿、会议原文、arXiv 和软件文档，围绕多视分辨率、倾斜匹配、局部频率均衡、相对模糊、共同波束、EWA、面元抗混叠和多视高斯检索。专门的论文检索接口不可用，未做穷尽式引文追踪。仅检得题录或摘要、未核到相关正文的条目不作为支持证据。没有据此查定首次发表者，亦未确认一篇原文完整实现全部步骤。
