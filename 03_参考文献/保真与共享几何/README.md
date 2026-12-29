# 逐点保真与共享几何的先行理论

2026-12-29 · [R246 审稿](../../06_实验与结果/reviews/R246/README.md) · [更紧倍率及证明](../../06_实验与结果/reviews/R246/BOUND.md) · [R239 标量设置](../../06_实验与结果/reviews/R239/BOUNDS.md)

**判断。** 给定观测的标量下界可以从 Brown–Low 两点风险不等式读出。固定预算下，共享输出的可行性可以直接化成 Casini 等的条件半径，也可以用 Rockafellar 的盒相交定理。三维平面到仿射视差是标准双目关系。更值得独立核查的是把逐点保护加入同像真值后，怎样得到依赖地址的倍率、如何证明紧性，以及哪些真值能在同一相机与同一组像素下实现。

本页只对照有限维实数模型。每条外部资料均核对所链版本的相关原文段落，摘要例外在条目内注明。定理、公式按所链文本编号。凡下文作的变量代换、反例和推导，均由本次审稿给出，不归于原作者。没有领取或查看新观测。

## 1　标量决策、极小风险与基线

给定输入 $y$，真值 $d\in Z(y)$，零代表保留原模型。令 $f(d)=\sqrt{d^2+\tau^2}$。动作 $a$ 同时要有 $|a-d|\le f(d)$ 和 $|a-d|\le R$。每次输入可独立选动作。差异主要来自哪些量必须逐真值保护，哪些量要取最坏再优化。

**直接的两点下界。** [Brown 与 Low，Annals of Statistics 24(6)，1996，第 2525 页，定理 1，式 (2.1)–(2.3)](https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Constrained-risk-inequality-with-applications.pdf#page=3)。取参数 $\theta_1=d,\ \theta_2=d'$。把两套相容世界分别限制成给同一个 $y$ 的单点实验，两个条件分布同为点质量，密度比为 1，式 (2.2) 的 $I=1$。确定性估计量的均方风险就等于这次输出的平方误差。以 $\varepsilon=f(d)$ 代入，当 $0<\varepsilon<|d-d'|$ 时，第二点的绝对误差至少为 $|d-d'|-f(d)$。$\varepsilon=0$ 用极限或 $a=d$，其余情况取零下界。这一步只对同一确定性输入成立，不能把随机模型下两个有交叠的分布当成同一点质量。

交换两点，再加三角不等式的半间距下界，得到 R239 的
$\max\{\Delta/2,\Delta-f(d),\Delta-f(d')\}$，$\Delta=|d-d'|$。**达到**还要补充标量论证。两点的合格区间相交等价于 $\min(R,f(d))+\min(R,f(d'))\ge\Delta$。展开后的第四个条件由 $f(d)+f(d')\ge\Delta$ 自动保证。所有区间两两相交就有公共点，因其为有界闭区间，任意一条可作紧集。故同像对取上确界为精确半径。原定理没有提供物理世界配对、所有允许平移或未知增益模型的最坏对。

[Duchi 与 Ruan，AISTATS 2021，推论 2，式 (3)](https://proceedings.mlr.press/v130/duchi21a/duchi21a.pdf#page=2) 给出幂损失形式。$k=2$ 时风险界的代数形式相同。但他们写成分布的单值泛函 $\theta(P)$，同一个分布不能指定两个不同泛函值。这里使用前一篇的参数索引写法，或直接用三角不等式。

**已有的逐情景安全与不同的优化目标。**

- [Petrik、Ghavamzadeh 与 Chow，NeurIPS 2016，定义 2 和式 (2)](https://papers.nips.cc/paper/2016/file/9a3d458322d70046f63dfd8b0153ece4-Paper.pdf#page=3) 要在同一模型情景下对比候选和基线。只对应其不等式结构，取情景为 $d$、收益为负平方误差、基线为零、保证增益固定为零，即得严格保护。该文最大化统一保证增益，准许的策略和转移不确定性另有定义。$\tau>0$ 对应负的保证增益，不在其非负增益要求内。
- [Li、Zha 与 Zhou，AAAI 2017，定理 1–2](https://ojs.aaai.org/index.php/AAAI/article/download/10856/10715#page=3) 的候选输出凸包 $\Omega$ 对应真值外包，$\mathbf f_0$ 为基线。定理 1 控制整体平方和，定理 2 给最大最坏增益。标量 $\Omega=[1,3]$、基线 0 时其动作是 1，最坏绝对误差是 2。R239 的严格保护最优动作是 2，最坏绝对误差是 1。向量真值 $(0,2)$、动作 $(1,2)$ 会让平方和从 4 降至 1，却伤害第一坐标。两种目标和两种保护粒度均不能互换。

## 2　有界误差、坏组与全局量词

- [Foucart 与 Paouris，作者稿 Hindsight_SE_OR_v4，命题 6，式 (8)–(10)](https://foucart.github.io/publi/Hindsight_SE_OR_v4.pdf#page=9)。取其 $F$ 为 $(x,z)$ 参数空间，$K=\{|c^\mathsf T x|\le D\}$，$\Lambda=[J\ B]$，$Q(x,z)=c^\mathsf T x$，$E$ 为逐行误差盒。满足闭、凸、中心对称的无坏组情形，且无动作保护时，最优线性恢复与最优任意规则同值。正坏组数时允许误差集合一般为多个柱体的并，最优线性结论不能这样套用。例如三行重复读数 $y_i=d$、至多一行任意失配、其余无误差，取中位数可精确读出。任何非零线性读数在某次失配下都无界。
- [Mo 与 Murray，CCC 2015 投稿稿，§3–4，定理 2 式 (2)、(3)，定理 3 与推论 1](https://www.cds.caltech.edu/~murray/preprints/mm15-ccc_s.pdf#page=3)。其 $H$ 对应联合设计，$l$ 对应坏点预算，读数良好的子集 $I$ 取并。两套解释共享至少 $m-2l$ 个测量，式 (2) 在其满秩条件下已给最坏直径，式 (3) 再界向量半径。其误差由欧氏球及线性映射限定，目标为整个状态。R239 的坏组可以含多行，目标只需一个线性泛函。若设计只有行 $(1,0)$，无噪声时第一分量已精确，第二分量仍无界。要求整状态满秩会误拒第一分量。

**还差什么。** 在 R239 的固定线性坏组模型中，先用共同好组半差得 $W=2\min(D,r_k)$。要得到完整预算曲线，还用到域内每对间距不大于 $W$ 的标量均能对应同一个观测。具体是共同组取预测中点、其余组分两份、共同中心参数可平移。无这个平移条件时，例如只有一条观测且 $Z=[2,3]$ 或 $[0,1]$，直径都为 1，严格保护半径分别为 $1/2$ 和 1。对应 R244（4e225cf7）SCALAR §2 的警告，不能仅凭最大间距恢复所有预算。

## 3　共享输出的精确问题

**强对应一，条件集合辨识。** [Casini、Garulli 与 Vicino，Automatica 42(5)，2006，作者稿 §4 定理 1，式 (20) 与附录 A](https://www3.diism.unisi.it/~casini/pdf/Automatica_2006.pdf#page=4)，[卷期及 DOI 记录](https://usiena-air.unisi.it/handle/11365/19009)。令其 $\mathcal F=Z$、$\mathcal M=S=\operatorname{im}A$、$\mathcal P=\operatorname{BOX}(Z)$ 为坐标紧包盒。无限制基线损害时，受限输出半径等于自由半径 $\mu$ 与 $\sup_{x\in\mathcal P}\operatorname{dist}_\infty(x,S)$ 两者之大。这已涵盖共同线性输出和边际化。定理 2 式 (21) 是该文额外观测模型下的全局结果，不能直接搬用。

有保护时无需把非线性保护集硬称为线性空间。对每个候选 $R$ 造一个**随预算变化**的辅助盒

$$
P_R=\prod_i
[\ell_i-(R-f(\ell_i))_+,\ h_i+(R-f(h_i))_+].
$$

验证 $\sup_{x\in P_R}|a_i-x_i|\le R$，恰好要求 $a_i\in[h_i-\min(R,f(h_i)),\ell_i+\min(R,f(\ell_i))]$。所以分别把 $\mathcal F=P_R$、$\mathcal M=S$ 或 $\mathbb R^n$ 代入定理 1，检查条件半径是否至多 $R$，即得共享或独立预算判据。辅助盒中的向量无须是可能世界。它随 $R$ 变化，不能用一次固定的无保护半径替代整个问题。

**强对应二，带线性约束的离散切比雪夫逼近。** 将设计垂直复制两份 $[A;A]$，观测目标堆为 $[\ell;h]$，附加 $h-f(h)\le A\theta\le\ell+f(\ell)$。这直接给同一最优化问题。一般线性约束、无需 Haar 条件的离散情形已见 [Brannigan，SIAM J. Numerical Analysis 22(1)，1985，出版方摘要](https://epubs.siam.org/doi/abs/10.1137/0722001?journalCode=sjnaam)，另见 [Watson，1974，出版方摘要](https://epubs.siam.org/doi/10.1137/0711056)。两项仅核摘要，不能据此断言其正文存在相同闭式倍率、最小见证或损害模型。

**极小见证的两个来源。**

- [Rockafellar，The Elementary Vectors of a Subspace of $R^N$，第 7 章 §4 定理 3，第 111–112 页](https://sites.math.washington.edu/~rtr/papers/rtr020-ElemVectors.pdf#page=8)。取 $K=S$，$K^\perp=\ker A^\mathsf T$，各 $I_i$ 取上文预算区间。极小关系的有向盒上最小值为 $\sum_i |\lambda_i|\max(H_i-R,H_i-f(H_i))$，$H_i=\sup_Z\operatorname{sign}(\lambda_i)d_i$。展开各最大值，单独检查每坐标非空，即为 R244 的商式。原文第 106 页还提及 Camion 的早期工作，本次未核其论文。
- [Eppstein，Quasiconvex Programming，MSRI 52，2005，定理 3.1 证明开头](https://library.slmath.org/books/Book52/files/16epp.pdf#page=15) 使用 Helly 定理确定最优值。对每个真值 $d$，在 $p$ 维空间 $S$ 内以所有坐标的合格条件定义紧凸集 $C_d(R)$。若 $R<R_S$，全族交空，紧性先取有限空交子族，Helly 再取至多 $p+1$ 个世界。让 $R$ 从下逼近 $R_S$ 即得 R244 的上确界说法。这里仅确定最优值，不要求唯一最优动作。原文对一般 LP 型问题同时选定解的维数上界为 $2p+1$，不可不加条件地改写成 $p+1$。R244 四世界例另证该场景中三世界确实不够。

## 4　与既有几何常数的逐项关系

[Peña、Vera 与 Zuluaga，arXiv:1905.02894v2，命题 5、6，式 (14)–(15)](https://arxiv.org/pdf/1905.02894v2#page=9) 给相对于参考多面体的最优 Hoffman 误差界。令参考多面体为 $S$，不等式矩阵为 $[I;-I]$，右端为 $[u;-\ell]$，无额外等式，两侧取最大范数。原式比较 $z\in S$ 到 $S\cap P$ 和到盒 $P=[\ell,u]$ 的距离，要求 $S\cap P\ne\emptyset$。这与比较两种保护动作的半径有一层区别。

**本次代入后的初等计算。** 对非零 $S$，上述最优 Hoffman 常数等于

$$
H_\infty(S)=\max\left(\{1\}\cup\{W_C/m_C-1:\ C\text{ 极小行关系}\}\right),
$$

其中 $W_C$ 为绝对权之和，$m_C$ 为最小非零权。证明如下。

1. 平移使 $z=0$，令 $\delta=\operatorname{dist}_\infty(0,P)$。把盒截到 $[-R,R]^n$，$R\ge\delta$。在定向关系中记原有向下端 $b_i=\inf_{x\in P}\operatorname{sign}(\lambda_i)x_i\le\delta$。由可行性 $\sum w_i b_i\le0$。截后下端为 $\max(b_i,-R)$。选 $J$ 取 $-R$ 的项，非空时总下界至多 $\delta(W_C-w(J))-Rw(J)$。代入 $R=H_\infty(S)\delta$ 并用 Rockafellar 定理即得上界。
2. 对长度至少二的一条关系，在最小权位置 $k$ 之外，把关系内各坐标固定为 $\operatorname{sign}(\lambda_i)$。则 $k$ 坐标绝对值必须为 $W_C/m_C-1$。删去 $k$ 后各行独立，故可由一个共享向量实现这些固定值。其余位置用包含零及此向量读数的充分大有限区间。到盒距离为 1，到交集距离至少为该比值。常数 1 也可由任意非零共享单点盒达到。若 $S=\{0\}$，Hoffman 常数为零，保护问题两半径也都为零。
3. 同一数还等于最坏插值范数。先从 $A$ 去掉冗余列，保留张成 $S$ 的列。取任一满秩方形行基 $A_I$，每一行 $A_j A_I^{-1}$ 的绝对行和是从基点读数推至 $j$ 的最大放大量。基内行的值为 1，基外非零行连同所用基行构成极小关系，行和为 $(W_C-w_j)/w_j$。反过来删掉某个关系的最小权行，余行可扩充成基。故取所有基的最大诱导 $\infty$ 范数恰得上式。

因此 R246 新增的第二项有经典误差界解释。**不能直接用该误差界替代保真证明**。自由最优动作通常不在 $S$，真值也不必属于保护盒。还需用同一世界在指定坐标达到极值以及[两条单点不等式](../../06_实验与结果/reviews/R246/BOUND.md)。例如等距直线 $0,\ldots,M$ 的最坏插值范数为 $2M-1$，而保真倍率的紧界是 $M+1$，$M>2$ 时严格不同。

另见 [Dadush、Natura 与 Végh，FOCS 2020，§II-A，定理 III.1](https://personal.lse.ac.uk/veghl/papers/dadush-natura-vegh-FOCS-2020.pdf#page=6)。其系数比定义用于 $S^\perp$ 才与这里的行关系对齐。其定理 III.1 用 $S$ 作可行子空间，控制最大范数所用的右侧是违约量的 **1 范数**。正方形行关系绝对权全一，最大最小比为 1，原 R244 的 $K$ 为 3，原上界 $1+K=4$，保真紧倍率是 3。不能把系数比本身当成倍率。

## 5　从平面到视差，再到成像证据

- [Corso、Burschka 与 Hager，ICRA 2003 作者稿，Planar Disparities，式 (1)–(3)](https://web.eecs.umich.edu/~jjcorso/pubs/icra2003.pdf)。平行针孔、单位焦距下 $D=B/Z$，对平面有 $au+bv+c=kD$。恢复焦距、扣除初始平面并按 R244 的向右符号约定，修正为 $D_0-fB/Z$，仍是像坐标仿射函数。该式要求有效投影和有限正深度，不保证任意斜率均成像有效。
- [Bleyer、Rhemann 与 Rother，BMVC 2011，§2.1 式 (1)–(2)](https://vislearn-web-html-6d947f.bwpages.de/HTML/publications/papers/2011/PatchMatchStereo_BMVC2011_6MB.pdf#page=3)。其每像素选平面 $f_p$，支撑窗口内用同一平面计匹配代价。相邻输出像素可用不同平面，故没有强制整窗最终读数服从一个 $A\theta$。R244 的倍率不能直接套到这种逐中心选平面的算法。
- [Farenzena 等，ICPR 2004，§2，式 (1)–(3) 及 §3](https://fusiello.github.io/papers/icpr04.pdf)。在像点和相机矩阵有界误差下，以区间方法包住三维坐标。对照重点是保证包络与精确同像对的区别。一个外包端点未必来自某个满足所有共同约束的场景，更不自动给出相对基线的代价比。

R244 的等距针孔例另外指定像素、光度共同约束、逐点噪声界及相容纹理，才将线性最坏例落实到同一双目输入。R246 的任意有限不等距地址证明只有线性观测盒层面的达界。两者均未推出米制高程的同一倍率，$Z=fB/D$ 的非线性变换不能忽略。

## 6　检索记录与保留意见

按[计划](../../06_实验与结果/reviews/R246/PLAN.md)从 optimal recovery、conditional set membership、bounded-error estimation、safe regression、robust baseline regret 和 constrained risk inequality 查到上述标量先例。再查 restricted Chebyshev center、restricted range、H-sets、Helly、relative Hoffman constants、circuit imbalance、interpolation norm，最后核查 affine disparity plane 和 interval stereo reconstruction。亦检索了 Brown–Low、Casini 等及 Peña 等题名与 erratum、corrigendum 的组合。所见记录未指向改变这里引述公式的更正，未完成逐刊撤稿及全版本追溯。

这次定向查新足以降低若干基础步骤的创新判定。没有查到把这里的保护、自由与共享两种动作、同一线性读数真值和紧倍率同时作为结论的已核原文。受限逼近的两篇出版方摘要、早期引文和不同术语下的后续工作仍有空缺，不能由此作优先权声明。
