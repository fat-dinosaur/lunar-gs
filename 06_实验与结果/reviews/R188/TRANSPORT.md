# 输运等式、适用假设与最小反例

核对 [R187 第 32–39 行](../R187/SKETCH.md#L32)。本页独立于球面坐标。所有断言先在每一个固定的有限维数下证明，最终不等式的常数不依赖这个维数。

## 1　应当写成中心矩

任取非空有限向量集 $x=(x_i)\subset\mathbb R^n$，$\gamma$ 为标准高斯律。令

$$
H(y)=\max_i\{x_i\cdot y-|x_i|^2/2\},\quad J_x=\int e^H d\gamma,\quad
w=E\max_i x_i\cdot G,\quad \Delta=w-\log J_x,\quad
d\nu=e^H d\gamma/J_x .
$$

$G\sim\gamma$，$Y\sim\nu$，$X=x_{i(Y)}$ 取 $H(Y)$ 的赢家。去重后并列集包含在有限个超平面中。设 $b=E_\nu X$。可证

$$
E_\nu |X-b|\ \le\ \pi\Delta+\sqrt{2(1+\pi^2/4)\Delta}. \tag{T}
$$

**反例。** 若把第 32 行的“任意”沿用到第 39 行的未中心化估计，取 $n=1,\ x_1=1$。此时 $J_x=1,w=\Delta=0,\nu=N(1,1)$，而 $E_\nu|X|=1$。取任意大公共平移也不改变 $\Delta$。因此只在 [第 26 行的不动点](../R187/SKETCH.md#L26) 已保证 $b=0$ 时，才能删掉 (T) 中的 $b$。这处量词遗漏不推翻球面应用。

## 2　原文与版本

下列均核到相应原文段落，未逐页审计整篇论文。检索时未见对所用命题的正式勘误，不作查全保证。

- **存在。** McCann, *Existence and Uniqueness of Monotone Measure-Preserving Maps*, Duke Math. J. 80 (1995)，[作者存档的期刊扫描件，p. 310，Main Theorem](https://www.math.toronto.edu/~mccann/papers/monotone.pdf#page=2)。源测度不赋质量给 Hausdorff 维数 $n-1$ 的 Borel 集，目标只需概率律。这里源有密度，故存在凸势 $\psi$，$T=\nabla\psi$ 把 $\gamma$ 推至 $\nu$。不需把有界支撑版本直接套到全空间。Brenier 1991 原刊的一处镜像未能打开，不用它核定这一全空间命题。
- **正则性。** Cordero-Erausquin 与 Figalli, *Regularity of monotone transport maps between unbounded domains*，[arXiv:1902.07621v1，2019-02-20，p. 2，Theorem 1(i)(ii)](https://arxiv.org/pdf/1902.07621v1#page=2)，对照[作者存档 p. 2](https://people.math.ethz.ch/~afigalli/papers-pdf/Regularity-of-monotone-transport-maps-between-unbounded-domains.pdf#page=2)及[期刊书目](https://doi.org/10.3934/dcds.2019297)。两个文本的其他分支编号有差别，这里仅用共同的 $n=2$ 分支 (1) 或 $n\ge3$ 分支 (2-a)。源、靶都是全空间，源边界为空，靶凸，密度及各自倒数在任一有界球上有界。两密度局部 Lipschitz，故均满足 $k=0,0<\beta<1$ 的局部 Hölder 条件。于是 $T$ 为全空间上的局部 $C^{1,\beta}$ 微分同胚，足用普通换元。$n=1$ 用正密度的累积分布逆复合直接得 $C^1$ 且导数正。零维退化时 (T) 平凡。
- **熵公式。** Cordero-Erausquin, *Transport Inequalities for Log-concave Measures, Quantitative Forms, and Applications*，[arXiv:1504.06147v2，2016-06-13，pp. 9–10，Fact 7、式 (20)](https://arxiv.org/pdf/1504.06147v2#page=9) 与 [Canad. J. Math. 69 (2017)，pp. 489–491，Fact 2.1、式 (2.2)](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/BCCE2404AC32E487B83BDA065B0A1AA0/S0008414X00007744a.pdf/transport-inequalities-for-log-concave-measures-quantitative-forms-and-applications.pdf#page=9)。原文采用全支撑、连续严格正密度及目标二阶矩，分部积分还用源势梯度平方可积。本题源势是 $|g|^2/2$。目标不必对数凹。文中有更一般的位移余项 [Lemma 2.2，式 (2.4)](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/BCCE2404AC32E487B83BDA065B0A1AA0/S0008414X00007744a.pdf/transport-inequalities-for-log-concave-measures-quantitative-forms-and-applications.pdf#page=11)，要求位移梯度场均值为零。以下直接用高斯旋转重证所需估计，无需把两个边缘律之间的最小一阶输运费当成指定耦合的平均位移。预印本版本页的[修订历史](https://arxiv.org/abs/1504.06147)区分 v1 与 v2，v2 第 9 页致谢说明曾修正早期论证，本核查仅据 v2 和期刊版。

## 3　散度不可只凭几乎处处二阶可微

$H$ 是有限个仿射函数的最大值，至多线性增长。目标 Lebesgue 密度是有限个平移高斯密度的最大值除以 $J_x$，严格正、局部 Lipschitz、各阶矩有限。分区边界上函数值连续。弱导数 $\nabla e^H=e^H x_{i(y)}$ 几乎处处成立，可用径向截断对高斯分部，得到

$$
E_\nu Y=\int y e^H\,d\gamma/J_x=\int\nabla e^H\,d\gamma/J_x=b .
$$

现在取 $Y=T(G)$，$D=T(G)-G$，$A=DT(G)$。故 $ED=b$。局部正则性使 $A$ 对称正定，绝无额外的奇异 Hessian 测度要扔掉。单有凸性和几乎处处 Hessian 不足以据此分部。例如 $T(g)=g+\operatorname{sign}(g)$ 的经典导数几乎处处为 1，但 $E[G T(G)]=1+E|G|$。这个目标有支撑缺口，违反本题假设。

取光滑径向递减截断 $\chi_R(g)=\chi(|g|/R)$，在单位球尺度内为 1，二倍尺度外为 0。由局部分部

$$
E\chi_R\operatorname{tr} A=E\chi_R G\cdot T(G)-E\nabla\chi_R\cdot T(G).
$$

左侧非负单调趋于全积分，右侧因 $T(G)\in L^2$、$|\nabla\chi_R|\le C/R$ 趋于 $EG\cdot T(G)$。故 $E\operatorname{tr}A<\infty$，$E\operatorname{tr}(A-I)=EG\cdot D$。换元给

$$
H(Y)-\log J_x=G\cdot D+|D|^2/2-\log\det A .
$$

右边的对数行列式由其他项可积。写 $h=E\operatorname{tr}(A-I-\log A)$，取期望即得 $\operatorname{Ent}(\nu\mid\gamma)=E|D|^2/2+h$。这里使用正特征值上的实对数。代入 $H(Y)=X\cdot(G+D)-|X|^2/2$，重排得

$$
\Delta=E[\max_j x_j\cdot G-X\cdot G]+E|D-X|^2/2+h. \tag{1}
$$

三项逐项非负，第一项无需 $X$ 独立于 $G$。因此 $h\le\Delta$。

## 4　无维数因子的矩界

对 $a>0$，从 $1$ 到 $a$ 积分 $1-1/s$ 得 $a-1-\log a\ge(a-1)^2/[2(1+|a-1|)]$。设 $S=\|A-I\|_{\rm HS}$。逐特征值求和，再对凸函数 $s^2/[2(1+s)]$ 用 Jensen，得

$$
\frac{(ES)^2}{2(1+ES)}\le E\frac{S^2}{2(1+S)}\le h,\qquad
ES\le h+\sqrt{h^2+2h}\le 2h+\sqrt{2h}.
$$

取独立副本 $G'$，$G_t=G\cos t+G'\sin t$。对每个 $t$，$\dot G_t$ 是独立于 $G_t$ 的标准高斯。沿这条有限弧对 $C^1$ 场 $T-\mathrm{id}$ 积分，先用条件二阶矩再用 Tonelli，得到

$$
E|D-b|\le E|D(G)-D(G')|
\le\int_0^{\pi/2} E|(DT(G_t)-I)\dot G_t|\,dt
\le(\pi/2) ES .
$$

最后 $E|X-D|\le\sqrt{2(\Delta-h)}$。相加并对两项平方根用 Cauchy 得 (T)。整个证明没有要求随维数、点数统一的局部 Hölder 常数或统一输运光滑界。
