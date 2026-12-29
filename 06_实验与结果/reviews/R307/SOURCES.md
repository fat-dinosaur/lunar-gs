# R307　最接近的一手证据

2026-12-29 核查。A 指核读所列原文位置，A− 指作者稿、预印或识别有限制，B 指可见摘要或片段，C 只作书目。页码按所链版本，除非另注。以下把原论文说了什么和本次推论分开。[归约与反例](REDUCTIONS.md)给出符号和代入。

## 1　切片首先是一张赋范平面

**S1　中心能取在凸包内早有完整定理。** A. L. Garkavi，*On the Chebyshev center and convex hull of a set*，1964，[MathNet 书目](https://www.mathnet.ru/eng/rm6276)与[俄文原刊](https://www.mathnet.ru/php/getFT.phtml?jrnid=rm&option_lang=eng&paperid=6276&what=fullt)（A）。УМН 19:6(120)，页 139 定理 1、页 140 定理 4。任意二维实赋范空间的有界集至少有一个最小球心属于其闭凸包。取带正权的一维仿射函数空间，只要有两个不同地址就是二维。该结论直接消去切片的凸包附加条件。它不说任意球心都在凸包内，也不说原二维地址的三参数逆深度问题具有此性质。

**S2　Jung 极值能由三角形决定。** J. Alonso、P. Martín、P. L. Papini，[*Wheeling around Chebyshev centers and Jung constant in normed planes*](https://doi.org/10.1007/s12215-026-01436-4)，2026，75:131，[可读刊版](https://www.researchgate.net/publication/408628679_Wheeling_around_Chebyshev_centers_and_Jung_constant_in_normed_planes)（A）。页 2–4 的定义和引理 1、3，页 7 定理 14，页 8–9 式 (1)、引理 17、命题 18。这里 $J$ 是二倍半径除直径的上确界。非中心化的平面凸体（直径小于二倍半径）有决定半径的内接三角形。$J>1$ 时，可用包含原点且顶点在单位球面上的等边三角形的最小边长求 $J$。作者把后者归于 Grünbaum，并补论证。把世界闭凸化不改半径和直径。**三个世界**在此是三条可能的函数，距离仍按全列取最大，不是删除其余地址后只看三次读数。

**S3　可直接撞上的精确子族。** B. Grünbaum，[Pacific J. Math. 9 (1959)，487–494](https://doi.org/10.2140/pjm.1959.9.487)，[原刊 §5 页 494](https://msp.org/pjm/1959/9-2/pjm-v9-n2-p12-p.pdf#page=9)（A，另核该页排印）。六边形单位球顶点为 $(\pm1,0),(\pm\alpha,\pm1)$，$0<\alpha<1/2$，文中给 $J=2/(2-\alpha)$。这与本题三地址中两侧权相同的一族精确同构。该页还比较允许不同半径的膨胀常数，不可混为 $J$。

**原刊见证疑误。** 直接看页图，文中候选三角形有纵坐标绝对值 $(2-\alpha)/(2-2\alpha)>1$，超出所定义单位球。这个问题在排印中已存在。没有据此否定常数或代作者发布更正。[独立推导 §2](REDUCTIONS.md)给不同见证及匹配上界，不依赖该行坐标。未查到明确的正式勘误。原文进一步引用的 1957 年论证没有作为本轮已读证据。

**S4　最小跨度段用到的古典标量不等式。** M. Newman，[Kantorovich's inequality](https://doi.org/10.6028/jres.064B.003)，[NBS 卷 64B，页 33 式 (1)](https://nvlpubs.nist.gov/nistpubs/jres/64B/jresv64Bn1p33_A1b.pdf#page=1)（A−）。原式针对正定 Hermitian 矩阵和单位向量，二阶对角矩阵即够。这里核的是 Newman 的证明稿，不把该式的提出归给他。网页识别的卷头年份为 1959，DOI 书目记 1960-01，按卷页和 DOI 定位。原文不涉及受保护估计。[R299 直线 §2](../R299/TRACE.md)已提及同一标量界，复核的重点是何时能延拓到全列。

## 2　固定函数族的交错和勘误

**S5　直接适用的有序交错。** Ludmila Zabala，*Teoremas de alternancia y unicidad fuerte para centros relativos de Chebyshev*，UNRC，2023，[西文论文](https://repodigital.unrc.edu.ar/server/api/core/bitstreams/87344575-cd24-4056-bb86-6c6e48a1c78e/content#page=96)（A）。定义 1.1.7（页 6）的完整性指上下包络连续。定理 1.1.9 将任意这样的均有界族压成两包络。定义 1.3.3（页 25）用有序子式定义弱 Chebyshev 系统。重点取页 75 定理 4.2.1 的 (a) 推 (b)，当半径超过最大半宽，存在一个最优中心和 $n+1$ 个交错的包络接触地址。另见页 67–68 定理 3.4.9 式 (3.21)。本题紧系数族满足包络条件，取基 $1/S^2,x/S^2$ 后有序二阶子式均正。三地址化是直接推论。这里用的是最优中心的必要性质，未用强唯一性。

**期刊必须连同更正读。** F. E. Levis、C. V. Ridolfi、L. Zabala，[JAT 293 (2023) 105917](https://doi.org/10.1016/j.jat.2023.105917) 和 [JAT 302 (2024) 106067](https://doi.org/10.1016/j.jat.2024.106067)。[出版社勘误入口](https://www.sciencedirect.com/science/article/abs/pii/S0021904524000534)（B）。DOI 元数据双向确认更正。摘要点名期刊定理 4.5。出版页面的正文索引还可读到定理 4.7(b) 和推论 4.12(b) 的改写。4.7(b) 用候选实际最大偏差，交错符号含子式符号比。有序正权基的该比为正。未完整核读期刊两文，不将期刊编号与学位论文编号等同，不依赖原版充分性或唯一性。复检关键词为题名加 “Item (b) of Corollary 4.12”。

**S6　优化写法的交叉检查。** N. Sukhorukova，[Applied Mathematics and Computation 356 (2019)，42–49](https://doi.org/10.1016/j.amc.2019.03.021)，[预印 v1，页 3–4 式 (2)–(5)、页 7–9 定理 3.2 与式 (8)–(10)](https://arxiv.org/pdf/1807.11701#page=4)（A−）。离散多信号的两包络线性规划、极值处有符号梯度的凸组合含零，均可直接套用。取两维基，至多三项见证。v1 定理 3.2 第二项文字列 $n+2$ 点，配对下标只写到 $n$，不据此抄录判据。只用最优性条件或自行消元。期刊是否修订该处未核。

## 3　最坏世界、正分母和摄影测量

**S7　条件半径与混合端点很接近。** M. Casini、A. Garulli、A. Vicino，[Automatica 42 (2006)，815–823](https://doi.org/10.1016/j.automatica.2006.01.006)，[作者稿页 4 定理 1 式 (20)、页 7–8 附录 A](https://www3.diism.unisi.it/~casini/pdf/Automatica_2006.pdf#page=4)（A−）。在线性流形上取中心的无穷范数半径，等于自由半径与最小坐标外接盒到该流形的最大距离中较大者。附录使用顶点与凸组合。原轴深动作域不是线性流形，但逐坐标取倒数后的保护区间与仿射读数交成凸集。这个扩展只需一次分离，见[归约 §1](REDUCTIONS.md)。该论文不对所有可延拓的世界族和所有满矩形求本题临界值。

**S8　离散多元有理同时逼近已经写成同一决策。** E. H. Kaufman Jr.、G. D. Taylor，[Rocky Mountain J. Math. 4 (1974)，371–374](https://doi.org/10.1216/RMJ-1974-4-2-371)，[原刊页 371–373](https://projecteuclid.org/journals/rocky-mountain-journal-of-mathematics/volume-4/issue-2/An-application-of-linear-programming-to-rational-approximation/10.1216/RMJ-1974-4-2-371.pdf)（A）。有限多元地址、正分母，两目标复制基底后合为一个逼近问题，多目标只需上下包络。取常分子 1、仿射分母就接近本题。原参数类允许自由分子，正的常分子可以归一化。文中另有共分母但分子可异的 Meinardus 版本，不能拿其 5×5 算例充当共同动作验证。M. Asiry，[Arab J. Math. Sc. 5(2) (1999)，页 67、定理 3–4、页 77 注 2](https://ajms.ksu.edu.sa/sites/ajms.ksu.edu.sa/files/imce_images/5._mansour_asiry.pdf#page=11)（A−）明确包络化对任意非空候选类成立。该文的有理交错另要求所给有理类，不能在增加保护硬约束后直接照搬。两文所引 Dunham 1967 原刊未取得，未据二手引文判断首发。

**S9　固定拟合与少点见证在多视几何中的版本。** S. Agarwal、N. Snavely、S. M. Seitz，[CVPR 2008](https://doi.org/10.1109/CVPR.2008.4587713)，[§§2–2.2，问题 (P)、(GFP) 和算法 1](https://iacl.ece.jhu.edu/proceedings/cvpr2008/papers/373.pdf#page=2)（A）。凸非负分子、正仿射分母的最大比值可做子水平集可行性检验。紧性和非空内点是文中算法讨论的附加条件。H. Li，[CVPR 2009](https://doi.org/10.1109/CVPR.2009.5206653)，[§§4.1、5.1 页 4 定理 5.1](https://users.cecs.anu.edu.au/~hongdong/1289.pdf#page=4)（A），给伪凸问题至多 $n+1$ 个支撑项的降维结论。硬约束及折点可改用固定阈值下的凸交检验，无需宣称满足所有可微条件。最优值的少点见证不保证少点世界能延拓。

**S10　同样的幂次不能混读。** A. Scholefield、A. Ghasemi、M. Vetterli，[TPAMI 2020](https://doi.org/10.1109/TPAMI.2019.2939530)，[作者补充正文页 2，命题 1、定理 2 式 (12)–(13)](https://infoscience.epfl.ch/server/api/core/bitstreams/a4945310-ca3b-47fc-8e71-62a0126240c2/content#page=2)（A−，仅补充文）。随机圆周相机、均匀有界像点噪声，针对一个空间点的一致三角交会，期望平方误差随相机数按反平方受控。本题增加被约束的地址，问全部确定性实例之比的增长。二者的误差量、样本单位及量词都不同。

## 4　检索和遗漏

用中英文题意、英文和俄文术语，并沿引用进入西班牙文论文。关键词组含 weighted affine slice、Jung constant normed planes / hexagons / hyperplanes、константа Юнга、Chebyshev radius、two curve approximation、relative centers、positive denominator、conditional set membership、multiview minimax、polynomials without constant term、Müntz 与同一数字的不同归一化。定向检索题名与 erratum、corrigendum、correction、поправка，重点 DOI 核对 Crossref 题名、卷页和更新字段。除 S5 的明确更正，未核到推翻本报告所用结论的正式更正。空字段不能排除漏报。没有逐一检查全部原刊、非索引学位论文和会议版本，也没有完成全部历史引文回溯。仅核指定数学命题，仅在内存核看疑似排印错误，未将第三方原件入库。
