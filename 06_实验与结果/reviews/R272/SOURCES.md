# R272　原始证据与检索边界

核查日 2026-12-29。A 表示读到原文相关定义、推导或定理，含作者公开稿，页码和式号绑定所链版本。B 表示只用原出版摘要或作者书目。C 表示用来校核符号、出处的二手综述。同一个定理在综述中重复出现不算第二项独立先例。所列均为选读，没有宣称通读整卷。项目中的代入另见[归约](REDUCTIONS.md)。

## 受保护的约束估计和风险比较

**A1　受限中心直接重合。** V. Cerone、J.-B. Lasserre、D. Piga、D. Regruto，*A Unified Framework for Solving a General Class of Conditional and Robust Set-Membership Estimation Problems*，[IEEE TAC 2014，2897–2909](https://doi.org/10.1109/TAC.2014.2351695)，[作者稿 v1](https://arxiv.org/pdf/1408.0532#page=8)，§II-B，稿页 8–9 式 (22)–(24)、Remark 1。把给定观测的真值集固定，在指定集合内选中心，最小化对所有可行真值的最大范数误差。取无穷范数和保护盒，或保护盒与倒数共面约束的交，就是两次目标。每个端点只需一个真值代表，故固定问题可做有限半代数描述。正性可按正下界趋零处理。原文的盒中心说明适用于无约束中心，不能当作保护下仍取中点的依据。没有从该算法得到这两个最优值之比的上确界。

**A2　有紧倍率的近邻，分母不同。** A. Garulli、B. Z. Kacewicz、A. Vicino、G. Zappa，*Reliability of Projection Algorithms in Conditional Estimation*，[JOTA 101 (1999), 1–14](https://doi.org/10.1023/A:1021710825323)，[合著者公开稿](https://www.researchgate.net/publication/226471595_Reliability_of_Projection_Algorithms_in_Conditional_Estimation)，§2 式 (5)–(7)、命题 2.1、假设 A1–A3，§3 定理 3.1 式 (10)，§4 定理 4.2 式 (23)。紧界针对紧集、线性流形、欧氏范数。其分子是先求一般中心再投影，或把一个可行元素投影所得的误差，分母是同一受限类的最优半径。两种保证分别为 $\sqrt{4/3}$ 和 2。这里的 $4/3$ 与 R263 的预算比没有同一含义。另可交叉核对 M. Casini [锡耶纳学位论文](https://act.dii.unisi.it/reports/act_p1.pdf#page=51)（2001/02）§3.2 式 (3.2)–(3.5)、定理 3.1–3.2 和推论 3.1。文中 3 是中心投影对受限最优的近似因子，无法给出 R265 中受保护结构最优对受保护自由最优的 3。

**B1　范数更近的两条，需保留缺口。** Garulli，[IFAC 1999, 4106–4111](https://doi.org/10.1016/S1474-6670%2817%2956700-2) 明列无穷范数与一范数，[SCL 1999, 293–300](https://doi.org/10.1016/S0167-6911%2899%2900034-1) 题为 *Tight error bounds for projection algorithms in conditional set membership estimation*。核到 IFAC 出版摘要和[作者对同名 SCL 工作的说明](https://www3.diism.unisi.it/~garulli/sm_papers.html)，均在界定投影算法相对条件半径的次优性。未核两篇完整证明和中间引理，不以欧氏版本的常数代填。

**A3　保护旧解的思想已存在。** Y. C. Eldar，*Universal Weighted MSE Improvement of the Least-Squares Estimator*，[IEEE TSP 2008](https://doi.org/10.1109/TSP.2007.913158)，[作者公开稿](https://www.weizmann.ac.il/math/yonina/sites/math.yonina/files/uploads/publications/Universal%20Weighted%20MSE%20Improvement.pdf#page=2)，pp.1789–1792，式 (3)–(5)、命题 2 式 (20)、式 (25)。可对分量加权，并在有界参数上要求矩阵均方误差不劣于最小二乘，同时最小化最坏加权均方误差。这里先对观测噪声取期望，估计器线性，基线特定。式 (25) 的权满足 $0\preceq W\preceq I$，对半正定误差矩阵取上确界得到迹，不能当作最大逐坐标误差。作者站点有临时不可用情形，本次通过同一原稿的可读索引核式。

**A4　同情景比较与后悔。** M. Petrik、M. Ghavamzadeh、Y. Chow，*Safe Policy Improvement by Minimizing Robust Baseline Regret*，[NeurIPS 2016 正文](https://proceedings.neurips.cc/paper_files/paper/2016/file/9a3d458322d70046f63dfd8b0153ece4-Paper.pdf#page=3)，§3 Definition 2 和式 (2)。在同一候选转移模型下比较新策略与基准，再对模型取最差。把情景记为坐标和世界的二元组、收益记为负平方误差，本项目保护正是给这一最差差值设下限 $-\tau^2$。原文最大化统一改善量，性能是策略期望回报。这里固定容忍量，另行最小化最坏绝对误差。不能把每情景的基准换成该情景最优的先知，亦不能把差值最坏换成两个最坏值之差。

## 最优恢复与半径

**A5　恢复半径及相对中心。** V. V. Arestov，*Optimal recovery of operators and related problems*，Тр. МИАН СССР 189 (1989), 3–20，[MathNet 与原刊入口](https://www.mathnet.ru/rus/tm1780)，[俄文扫描](https://www.mathnet.ru/php/getFT.phtml?jrnid=tm&option_lang=rus&paperid=1780&what=fullt)，§1 定理 1.1 式 (1.9)–(1.12)（原刊 p.7），§3 式 (3.13)–(3.14)。在度量空间中，允许任意恢复映射时，最优误差是各信息纤维半径的上确界，由最大直径的一半和该直径乘 Jung 常数夹住。后文另讨论中心限在集合内。不能把依赖全部真值和旧解的保护域当作自动包含真值的度量空间。一个合法推论是保护不再约束两种普通最优动作时，可以直接用恢复半径理论。

**A6　极值点形状已出现。** S. V. Berdyshev，*The relative Jung constant in the space* $\ell_\infty^n$，1998，Тр. ИММ УрО РАН 5, 97–103，[MathNet](https://www.mathnet.ru/eng/timm469) 与[原刊扫描](https://www.mathnet.ru/php/getFT.phtml?jrnid=timm&option_lang=eng&paperid=469&what=fullt)。p.97 式 (1)–(2) 与定义，p.98 引理 1，p.99 单形和无编号定理，p.100 式 (4)–(5)。闭凸有界集合内取中心时，相对半径除直径的上确界为 $(n-1)/n$，环境空间半径为直径的一半。等权和为零的线性问题可放入该极值单形，须另验允许整个超平面作中心不降低所需下界。主动保护时，有些真值本身就违反其他真值的保护，不能应用这个凸包上界。

**C1　归一化复核。** A. R. Alimov、I. G. Tsar'kov，[Russian Math. Surveys 74 (2019)](https://doi.org/10.1070/RM9839)，[英文原文入口](https://www.mathnet.ru/eng/rm9839)，pp.834–835 定理 17.1、推论 17.1、式 (18.1)–(18.2)。推论是 $2(n-1)/n$，用来消除俄文扫描乘法和上下标歧义。§18 的空间对允许两种范数和嵌入，中心位置及分母仍要按定义核对。普通 Jung 常数的约定另核 R. Brandenberg、B. González Merino [v3 pp.2–3，式 (4) 与定义](https://arxiv.org/pdf/1412.8693#page=2)，[期刊版本](https://doi.org/10.1007/s11856-017-1471-5)。引用的任意范数维数上界属 Bohnenblust，未将该文当作原始发现。

## 线性判据、分式逼近与相机

**A7　极小支撑关系是直接先例。** R. T. Rockafellar，*The Elementary Vectors of a Subspace of* $\mathbb R^N$，[作者书目第 261 项](https://sites.math.washington.edu/~rtr/papers.html)，1969，*Combinatorial Mathematics and its Applications*, 104–127，[扫描 pp.111–112，定理 3](https://sites.math.washington.edu/~rtr/papers/rtr020-ElemVectors.pdf#page=8) 及其后有限性说明。对非空实区间积，一边是与子空间相交，另一边是其正交补中某个支撑极小向量给出严格分离，涵盖无界区间。四角逆深度两个和区间相交，直接取唯一关系的两种定向即可。没有关于世界端点能否同时由另一张更大格网上的平面实现的结论。

**A8　多面体到可行点的距离界。** A. J. Hoffman，*On Approximate Solutions of Systems of Linear Inequalities*，[1952，DOI](https://doi.org/10.6028/jres.049.027)，[NIST 原刊](https://nvlpubs.nist.gov/nistpubs/jres/049/4/V49.N04.A05.pdf)，§2 pp.263–264 主定理及证明。固定矩阵的相容线性系统，对正部残差给出距离界，证明中只需有限个行子集。另核 F. Ekbatani、B. Natura、L. A. Végh，*Circuit Imbalance Measures and Linear Programming*，[Surveys in Combinatorics 2022，64–114](https://doi.org/10.1017/9781009093927.004)，[作者稿 v2，§6 p.22 引理 6.1](https://arxiv.org/pdf/2108.03616#page=22)。对非负正交象限与平移子空间，给出以极小支撑非零系数比控制的无穷范数距离界，残差取一范数。两次倒数带来的 $\kappa^2$ 只需 Lipschitz 界。两个来源均没有下界达到性的保证。

**A9　分式的拟凸性和有限点判定。** E. W. Cheney、H. L. Loeb，[Numerische Mathematik 3 (1961), 72–75](https://doi.org/10.1007/BF01386002)，[原刊卷扫描，pp.72–73 §§1–4](https://gdz.sub.uni-goettingen.de/download/pdf/PPN362160546_0003/PPN362160546_0003.pdf#page=77)。有限个仿射分式取最大，分母正，§4 在其给定域内以活跃项的严格线性改进方向判最优。写 $q_i=a+bu_i+cv_i$，两端的误差正是 $(1-l_i q_i)/q_i$ 与 $(h_i q_i-1)/q_i$。附加保护边界活跃时不能漏掉它们直接套 §4。

R. Díaz Millán、V. Peiris、N. Sukhorukova、J. Ugon，[Optimization 71 (2022), 1171–1187](https://doi.org/10.1080/02331934.2022.2044478)，[v1 pp.4–6，§3.2 定理 1 式 (8)–(14)，§4.1.1 式 (15)–(18)](https://arxiv.org/pdf/2101.11786#page=4)。取广义有理近似的分子为 1、分母基底为 $1,u,v$，两端复制行。固定目标误差后交叉相乘即得线性可行性，保护只是多两个单侧界。式 (14) 中任取正的分母下界要靠同比缩放。固定分子为 1 后，应从 $a_i\le l_i+T$ 推出 $q_i\ge1/(l_i+T)$，不能任取常数。文献给出求解工具，没有给出与逐点最优半径的尖锐比较。

**B2　显式范围约束。** R. Hettich、P. Zencke，[SIAM J. Numer. Anal. 27 (1990), 1024–1033](https://doi.org/10.1137/0727060)，[出版摘要](https://epubs.siam.org/doi/abs/10.1137/0727060) 明提有理 Chebyshev 逼近可加值域限制。未见付费正文，不能断言其收敛假设或中间命题含本题的比例界。

**A10　光轴几何与局部误差。** C. Schroers、D. Hafner、J. Weickert，*Multiview Depth Parameterisation with Second Order Regularisation*，[SSVM 2015, 551–562](https://doi.org/10.1007/978-3-319-18461-6_44)，[作者稿 pp.4–7，§§3.2–3.3 式 (7)–(10)、(20)–(21)](https://www.mia.uni-saarland.de/Publications/schroers-ssvm15.pdf#page=4)。作者区分沿射线的距离与光轴深度，并证明光轴逆深度仿射时回投为平面。不能把结论无条件用于沿射线测距。

D. Gallup、J.-M. Frahm、P. Mordohai、M. Pollefeys，*Variable Baseline/Resolution Stereo*，[CVPR 2008](https://doi.org/10.1109/CVPR.2008.4587671)，[作者稿 §1.1 式 (1)、§3.1 式 (2)](https://people.inf.ethz.ch/~pomarc/pubs/GallupCVPR08.pdf#page=3)。平行相机下，视差误差到轴深误差的精确分母含扰动，局部斜率绝对值是 $z^2/(bf)$。这足以反对把平方敏感度单列为创新。它只有一处的误差传递，缺少同一组可能真值下两种最优动作的比较。[R250 相机实现](../R250/CAMERA.md) 则允许逐项设计左图读数、误差受界且世界间材质可变。其两通道区间交和逐段单通道构造仍要另证。

## 复查入口和未排除项

- 检索词组合包括 *conditional radius of information, projection algorithms, constrained optimal recovery, relative Jung constant, relative Chebyshev radius, robust baseline regret, componentwise dominance*，俄文 *наилучшее восстановление операторов, относительная константа Юнга*，以及 *restricted rational Chebyshev approximation, positive denominator, elementary vectors intervals, circuit imbalance, Hoffman proximity, affine inverse depth, disparity error*。从论文定义查到中心投影、相对半径和区间交的原定理，优先检查能否从其结论直接代入。未提交项目原稿或观测。
- 版本标识用 arXiv:1408.0532v1、1412.8693v3、2101.11786v1、2108.03616v2 对应所读式号。MathNet 扫描页可能换地址，可从稳定条目点原刊 PDF。俄文 OCR 的小于号、分数和乘号会漏识别，因此 A5 的半径上下界也用其定义和三角不等式复核，A6 的倍数用原定义与 C1 交叉核，不依靠乱码推断。A2 的定理号用作者上传稿。
- 对本页列出的期刊、会议和书章 DOI 逐条核 Crossref 标题及更新关系。未见指向勘误或撤稿的更新字段，书章从属及译文关联不作更正。另按核心题名加 *correction, erratum, corrigendum* 或俄文 *исправление, поправка* 做定向复查。没有完整的 Crossmark、订阅库、书籍勘误表或每个版本的逐页比对。未识别更正不代表不存在更正。
- 优先补 B1 的非欧氏版本、B2 的约束最优性引理和可能隐藏在其他术语下的相对中心常数。若先例直接比较同一安全域内的两个最优半径，再检验其能否保留任意真值集、起点同属结构、无动作窗、共同深度范围及固定预算比。仅找到一般优化问题或同一个数字不足以判重。
