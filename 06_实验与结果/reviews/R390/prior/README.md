# 逆向先例核查　轮廓、离散强度与同一截面

2026-12-31 UTC。仅核对[单眼候选 AE](../../../../00_项目管理/路线审议/AE_从射线形状恢复椭球.md)与[双眼候选 AG](../../../../00_项目管理/路线审议/AG_双眼共用的二次式.md)。以下把原文已给出的方程与本次据此推出的结论分开，没有做实验。

**判断。** 已知投影中心及完整的一级等亮轮廓，只剩一个形状自由度。增加一个异级读数就能定它。经典透视椭球反解足以推出这个结论。双眼中心行的共同二次式也可以归约为同一平面椭圆的支撑线测量。此次未查到原文直接指定 AE 的预定六点布局或 AG 的跨眼差分估计，但两者都只需在经典公式上做短推导。建议将贡献限定在取样条件、有限精度分析与可用观测的检验上，暂不主张原创性。

## 1　完整轮廓给什么

相机已标定。对孤立高斯取正向射线上的最大响应，峰值归一化后记 $g=-2\log I$。若最大点严格在前方，读到正值 $g$ 的射线恰好切于

$$
(X-m)^\top\Sigma^{-1}(X-m)=g .
$$

这由沿射线的一元二次式在最小点有重根得到。整条轮廓用于反演时，假定可识别的是同一个非退化切锥的可见轮廓。线积分、裁剪端点、像元平均、未知背景与叠加颜色不自动给出这种切线。

**原文与代入。** [Ma 与 Li 的命题 1、式 (7)](https://www.cs.columbia.edu/~lierranli/publications/ICPR96Ellip.pdf#page=3) 与 [Cross 与 Zisserman 的 §3.2](https://www.robots.ox.ac.uk/~vgg/publications/1998/Cross98/cross98.pdf#page=3) 给出对偶曲面的透视投影。若 $C_g$ 为归一化像面的点二次曲线矩阵，相机原点作光心，则

$$
C_g^{-1}\ \sim\ g\Sigma-mm^\top .
$$

这里 $\sim$ 允许非零齐次倍数。[Gaudillière 等的式 (1′)](https://arxiv.org/pdf/2208.12513#page=5) 直接给出这层关系，代入其 $A^{-1}=g\Sigma$、$\Delta=-m$ 即可。该文后续将三轴长度当已知量求位姿。[Eberly 的 §4 式 (17)–(19)](https://www.geometrictools.com/Documentation/ReconstructEllipsoid.pdf#page=4) 则明确反过来，给定一个轮廓、候选中心与一个锥矩阵尺度，求满足投影的形状并查正定性。

**本次推论。** 在以中心光线为第三轴的坐标中写 $m=z e_3$，$S=\Sigma/z^2$，取任意逆矩阵代表 $D_i=C_{g_i}^{-1}$。

- 单眼同级。$g_0 S=e_3 e_3^\top+\alpha D_0$。只要形状正定且满足严格可见条件，微调 $\alpha$ 仍有解。已知实距也不能从一级轮廓中选定它。
- 单眼两级。令 $\alpha_1,\alpha_2$ 满足
  $$
  g_2\alpha_1D_1-g_1\alpha_2D_2=(g_1-g_2)e_3e_3^\top .
  $$
  若两正级不同，两个 $D_i$ 不成比例，因为 $S$ 满秩，$e_3 e_3^\top$ 秩一。精确相容时两尺度和 $S$ 唯一。未知 $z$ 时仍只得相似形状。
- 双眼同级。若两眼中心投影另行给定并可可靠三角测量，将归一化对偶轮廓旋到共同坐标。记 $m_i$ 为各光心指向同一三维中心的向量。相减得 $\alpha_1D_1-\alpha_2D_2=m_2m_2^\top-m_1m_1^\top$。右侧非零时秩至多二，两个满秩 $D_i$ 必线性独立，否则左侧只能为零或满秩。故此时也能唯一解出 $\Sigma$。Ma 与 Li §4.2 和 Cross 与 Zisserman §3 讨论的是从两张轮廓恢复未知位置与形状，缺少这里额外给出的中心。轮廓椭圆的几何中心一般偏离三维中心的投影，Eberly §4 给了球的反例。

## 2　更少的轮廓信息也够吗

沿 AE 的记号，$\Sigma$ 在上述归一化坐标中的形状精度为

$$
S^{-1}=
\begin{pmatrix}
Q+pp^\top/w&p/w\\p^\top/w&1/w
\end{pmatrix}.
$$

把 $A=(g\Sigma)^{-1}$ 代入 Eberly §2 式 (5) 的切线判据，取方向 $(x^\top,1)^\top$，整理后得到

$$
(1/g-w)x^\top Qx-(1+p^\top x)^2=0 .
$$

**固定同级五点加异级一点。** 已知中心时，一级非退化轮廓的五个一般位置点确定圆锥曲线。将常数项定为 $-1$，一次项直接给 $-2p$，二次项加回 $pp^\top$ 给 $M=(1/g_0-w)Q$。另给非中心点 $x$，读数 $g_1\ne g_0$，则

$$
\rho=\frac{(1+p^\top x)^2}{x^\top Mx}
=\frac{1/g_1-w}{1/g_0-w},\qquad
w=\frac{1/g_1-\rho/g_0}{1-\rho},\qquad
Q=\frac{M}{1/g_0-w}.
$$

这是本次从切锥公式得到的简短对照。必须检查 $w>0$、$Q\succ0$、正向切点 $1+p^\top x>0$ 等相容条件。异级越接近，分母越小。该构造使用了事先找到同一等值线的成本，不能把五个等亮位置当作五个预先任取的像素。

**两级完整轮廓甚至可以先解中心。** 在中心已对齐的理论坐标中，平面射影变换 $y=Q^{1/2}x/(1+p^\top x)$ 把各级轮廓化为同心圆，半径平方 $r_g^2=g/(1-wg)$。坐标对齐本身也只是一个射影变换。因此若起初不知道中心，[Wang、Chern 与 Alexa §3.2 算法 1](https://arxiv.org/pdf/1902.04541#page=2) 可以先从两条相容的完整椭圆恢复共同中心的投影和半径比，再对齐并用上式求解。其原文求的是同心圆像。把椭球等值轮廓化为这种输入及用已知 $g$ 转回厚度是这里的推论。两条半径的比也不能凭空补出未知的亮度标定。

## 3　预定离散读数如何归约

**双眼共式。** 用 AG 的无量纲剪切坐标 $(L,V,T)$，截面 $V=0$ 中的单位椭圆写为 $u^\top S_0^{-1}u\le 1$，$u=(L,T)^\top$。$S_0$ 是三维精度对应主块的逆，等于条件协方差。拿三维协方差的边缘主块会把截面换成投影，通常给错答案。中心行两眼的射线在此截面上都是

$$
n^\top u=t,\qquad n=(1,-q)^\top,\qquad
q_l=t,\quad q_r=t-\beta .
$$

在各自命中的 $g>0$ 级上，除以 $\sqrt g$ 即得单位椭圆的一条支撑线，中心到该线的距离为 $|t|/(\sqrt g\lVert n\rVert)$。[Prince 与 Willsky §4.2 式 (37)–(38)](https://willsky.lids.mit.edu/publ_pdfs/85_pub_CVGIP.pdf#page=8) 从支撑线估计椭圆。[Jaggi、Karl 与 Willsky §II-A 式 (2)–(3)](https://willsky.lids.mit.edu/publ_pdfs/112_pub_IEEE.pdf#page=3) 直接给出椭球投影的形状矩阵。用于单位法向的一维投影，半宽平方正是 $n^\top S_0 n/\lVert n\rVert^2$。故

$$
t^2/g=n^\top S_0 n=A-2Hq+Dq^2,\qquad
S_0=\begin{pmatrix}A&H\\H&D\end{pmatrix}.
$$

三条不同法向给可逆的二次插值。来自两眼时，右眼只改变法向里的 $q$，截距仍是本眼 $t$。原文已有线性测量的数学结构。把射线峰值读数换成同一个截面的支撑线，以及两眼共面的取样安排，属于这里对 AG 所做的归约。既有投影文献没有因此证明从普通照片就能取得这些线。

**单眼预定三加二加一。** 在第 2 节的坐标中，取任一平面单位方向 $e$，$x=te$，$a=1/(e^\top Qe)$，$\eta=p^\top e$。该截面的投影式即

$$
t^2/g=a(1+\eta t)^2+w t^2 .
$$

三次不同非零偏移给出 $a,\eta,w$，其中 $w=D-H^2/A$ 对所有过中心光线的截面相同。第二方向只需两点，因为 $\sqrt{t^2(1/g-w)}=\sqrt{a}(1+\eta t)$ 的符号已由前方切点固定。两个方向取坐标轴，最后一个斜向样本补出 $Q_{12}$。这是从切锥判据或截面支撑式到 AE 指定布局的全部额外步骤。不同于同级五点法，它允许预先指定位置，仍要求知道中心、峰值、背景并实际采到满足条件的点值。二次插值的唯一性没有给出真实采样或噪声下的稳定性。

## 4　原证范围及易混先例

下表的“正文”表示打开作者原文并核对相关段落，“页摘”表示仅据原论文网页索引中的对应页核对，均不等于完成全文复审。“书目”不用于支持公式。

| 来源和证据等级 | 对本问题能支持的内容 |
|---|---|
| Ma、Li，ICPR 1996，[页摘，印刷页 346，命题 1、式 (7)–(14)](https://www.cs.columbia.edu/~lierranli/publications/ICPR96Ellip.pdf#page=3)。Cross、Zisserman，ICCV 1998，[作者摘要](https://www.robots.ox.ac.uk/~vgg/publications/1998/Cross98/)及[页摘，PDF 第 3 页，§3.1–3.3](https://www.robots.ox.ac.uk/~vgg/publications/1998/Cross98/cross98.pdf#page=3) | 透视对偶投影与未知一般曲面双轮廓的一参数歧义。没有把同一高斯的不同强度级当成重复观测。Cross 的 PDF 直接文本提取乱码，核的是原页索引。 |
| Eberly，2007，2019 修订，[正文，技术笔记，§2、§4–5](https://www.geometrictools.com/Documentation/ReconstructEllipsoid.pdf#page=2)。Gaudillière、Simon、Berger，IJCV 2023，[正文，作者稿 §3.1.3–3.2，式 (1)、(1′)](https://arxiv.org/pdf/2208.12513#page=5) | 前者直接构造单轮廓的候选椭球。后者用已知三轴求相机位姿。后者的[版本记录](https://arxiv.org/abs/2208.12513)已到 v4，按作者稿定位。 |
| Wang、Chern、Alexa，2019，[正文，预印本 v1，§3–4](https://arxiv.org/pdf/1902.04541#page=2) | 同心圆投影的中心和半径比，假定两条完整圆锥曲线来自同一平面变换。 |
| Prince、Willsky，1991，[正文，印刷页 420–421](https://willsky.lids.mit.edu/publ_pdfs/85_pub_CVGIP.pdf#page=8)。Jaggi、Karl、Willsky，1995，[正文，印刷页 251](https://willsky.lids.mit.edu/publ_pdfs/112_pub_IEEE.pdf#page=3) | 支撑线和投影矩阵逆问题。更早的 Karl、Verghese、Willsky 1994 [作者目录第 108 条](https://willsky.lids.mit.edu/pubs.html)仅核书目，[原扫描稿](https://willsky.lids.mit.edu/publ_pdfs/108_pub_CVGIP.pdf)未提取出可读正文。 |
| Zins、Simon、Berger，IROS 2022，[正文，作者稿 §IV 式 (9)–(11)](https://arxiv.org/pdf/2207.07953#page=4) | 其多级采样由二维椭圆的隐式二次函数生成，比较投影椭圆与检测结果。没有从独立的三维等响应面取得多级信息。 |
| Tian 等，2023，[期刊记录](https://pure.ulster.ac.uk/en/publications/object-slam-with-robust-quadric-initialization-and-mapping-for-dy/)及[页摘，作者稿式 (2)–(5)](https://pure.ulster.ac.uk/ws/portalfiles/portal/121720919/Object_SLAM_With_Robust_Quadric_Initialization_and_Mapping_for_Dynamic_Outdoors.pdf#page=5) | 对偶椭球已有形状与平移拆分。以检测框中心三角测量、先初始化球再优化，与理想峰值射线的精确求解条件不同。 |

检索覆盖透视椭球与对偶曲面、同心及相似轮廓、支撑线、姿态与物体级建图、最大强度投影、锥束反演、逆向高斯泼溅及可辨识性。专用论文检索未能使用，采用公开网页检索及原文逐项核对。对部分核心题名附加更正检索，未见改变上列所用公式的公告，未穷尽版本与撤稿记录。没有命中完全相同的预定采样布局，不构成不存在先例的证明。
