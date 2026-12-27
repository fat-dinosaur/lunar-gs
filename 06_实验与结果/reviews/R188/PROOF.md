# 从宽度截断到尖锐负偏差

[待审稿](../R187/SKETCH.md)第 7–51 行。下面给出含修补的独立推导。$A=(a_i)$ 为非空有限单位向量集，删去重复项。原高斯向量为 $G$，$M=\max_i a_i\cdot G$，$V=EM,\ L=cV,\ c\ge1$，$Q$ 是标准正态右尾，

$$
R=\Pr(M>c)/Q(c),\qquad J=E\exp(cM-c^2/2).
$$

下文 $C,C_p$ 不依赖维数、点数、门槛或向量组。先给出全部 $c\ge1$ 的普适阶，再证明 $V\to0,\ L\to\infty$ 时一致的系数上界。

## 1　两个比较与适用分支

对任意有限向量组 $B=(b_i)$，写

$$
W(B)=E\max_i b_i\cdot G,\qquad
\mathcal J(B)=E\max_i e^{b_i\cdot G-|b_i|^2/2}.
$$

两个量都随成对距离不减。具体地，把两组高斯协方差线性插值为 $C(t)$，令 $d_{ij}^2=C_{ii}+C_{jj}-2C_{ij}$。对 $\mathcal J$，在高斯变量减对角方差一半后用 $F(z)=(\sum e^{p z_i})^{1/p}$。记 $\pi_i=e^{p z_i}/\sum e^{p z_j}$。由 $\sum_j F_{ij}=F_i$ 及高斯分部，期望导数为

$$
-\tfrac14\sum_{ij} (d_{ij}^2)' E F_{ij}
=\tfrac{p-1}{4}\sum_{ij}(d_{ij}^2)' E[F\pi_i\pi_j].
$$

$W$ 则不扣方差，用 $p^{-1}\log\sum e^{p z_i}$，Hessian 行和为零，右式换成 $p E[\pi_i\pi_j]/4$ 乘距离平方导数求和。可用独立高斯乘 $\sqrt{t},\sqrt{1-t}$ 实现插值，内点分部，连续延到端点，容许奇异。固定有限组令 $p\to\infty$，由最大项的可积控制得结论。

还用到 $0\le\log\mathcal J(tB)-\log\mathcal J(sB)\le(t-s)W(B)$，$0\le s\le t$。核法同 [R181 第三节](../R181/BOUNDS.md#L66)。等长 $|b_i|=a$ 时令 $N=\max b_i\cdot G$。对独立 $G'$ 和 $G_u=uG+\sqrt{1-u^2}G'$，将 $E[N(G)e^{t N(G_u)}]$ 对 $u$ 求导，用高斯分部即得
$\operatorname{Cov}(N,e^{tN})=t\int_0^1 E[e^{tN(G_u)}\nabla N(G)\cdot\nabla N(G_u)]\,du\le t a^2 E e^{tN}$。
先用上述光滑最大值可保持梯度上界 $a$。扣去对数导数中的 $t a^2$ 后即得增量上界。异长时将各点提升为 $(b_i,\sqrt{T^2-|b_i|^2})$，统一减去末坐标 $T$ 不改距离，再令 $T\to\infty$。取极限前固定有限组，平移后的点有界，故可支配收敛。下界由距离单调性。特别有 $\mathcal J(B)\le e^{W(B)}$，$J\le e^L$。此步不用输运。

两点最大值给 $D_A=\operatorname{diam}A\le\sqrt{2\pi}\,V$。所以 $V=0$ 仅有单点，$J=R=1$。对任意固定小常数 $v_0>0$，$V\ge v_0$ 直接有 $(J-R)_+\le v_0^{-2}e^L V^2$。余下取 $0<V<v_0$，以便下面统一控制球面图。

## 2　随机子集只截去很小的指数质量

先设 $L\ge1$。设 $m=E a_{\arg\max_i a_i\cdot G}$，$Z$ 为独立标准高斯，$r>0$。令 $\kappa=Q(1)/2,\ \lambda=\kappa r/V$，

$$
F_z=\{i:(a_i-m)\cdot z\ge r\},\quad
D(z)=E_G\max_i\{a_i\cdot G+\lambda(a_i-m)\cdot z\}-V .
$$

沿用未移位的赢家给 $D(z)\ge0$。平均后 $E_Z D(Z)=(\sqrt{1+\lambda^2}-1)V\le\lambda^2V/2$。故事件 $D(Z)>\lambda r/2$ 概率至多 $\kappa$。补事件上对任意非空 $H\subset F_Z$，同一最大值下界为 $W(A_H)+\lambda r$，从而 $W(A_H)\le V-\lambda r/2$。每个 $|a_i-m|\ge r$ 的点，以至少 $Q(1)-\kappa=\kappa$ 的概率同时入选且处在好事件。这里不假定两事件独立。

对事先固定的子集 $I$ 及其向量 $B=(b_i)_{i\in I}$，设 $|b_i-b_j|\le(1+\delta)|a_i-a_j|$，$\delta\ge0$。$\mu_i$ 为 $\mathcal J(cB)$ 中第 $i$ 项获胜时的积分，**未除总量**。并列按固定次序归一项。$\mu_i$ 不随 $Z$ 变。对 $H=I\cap F_Z$，$\sum_{i\in H}\mu_i\le\mathcal J(cB_H)\le\exp(c(1+\delta)W(A_H))$，空集时直接取左侧零。乘好事件指示再对 $Z$ 平均得到

$$
\sum_{i\in I:\,|a_i-m|\ge r}\mu_i
\le \kappa^{-1}\exp\{(1+\delta)L-\kappa cr^2/(2V)\}. \tag{2}
$$

取 $r_0^2=(8/\kappa)(V/c)\log(1/V)$。先将 (2) 用于全体原向量，$\delta=0$，保留 $I=\{i:|a_i-m|\le r_0\}$。设 $J_I=\mathcal J(cA_I)$，$R_I$ 为相应尾比，则

$$
0\le J-J_I\le\kappa^{-1} e^L V^4,\qquad R\ge R_I .
$$

第一步按**原集合**赢家计被删质量，余者的最大值不变。若删空，取 $J_I=R_I=0$ 即已足够。$L<1$ 时跳过本节，保留全部点。

## 3　球面图与中心化的两种权重

取任意 $y\in\operatorname{conv} A_I$，$v=y/|y|$。每个 $|y-a_i|\le D_I$，$D_I=\operatorname{diam} A_I\le D_A$，故 $y\ne0$ 且 $|a_i-v|\le2D_I$。记
$\rho_i=a_i\cdot v\ge1-2D_I^2,\ b_i=a_i/\rho_i-v,\ x_i=cb_i$。
有精确恒等式

$$
|b_i-b_j|^2=\frac{|a_i-a_j|^2}{\rho_i\rho_j}
 +(1/\rho_i-1/\rho_j)^2 .
$$

另一方面 $|\rho_i-\rho_j|\le |a_i-a_j|\,|v-(a_i+a_j)/2|\le2D_I|a_i-a_j|$。故距离只扩大，倍数至多 $1+\delta$，可取 $\delta=C D_I^2$。且 $|x_i|\le CcD_A\le CL$。由上节及 $D_I\le2r_0$（截断时），写 $w=W(x), J_x=\mathcal J(x)$，得到

$$
J_I\le J_x,\qquad w\le L+\eta,\qquad
\eta=\delta L\le
\begin{cases}
C V^2\log(1/V)&L\ge1,\\
C V^2 L&L<1 .
\end{cases} \tag{3}
$$

这解释了只取 $D_A$ 而不截断的风险。若 $V=c^{-1/4}$，则 $V^2 L=c^{1/4}$，粗界会在指数里失控。

现在 $\mu_i(y)$ 指 $\mathcal J(x)$ 的未归一赢家质量。用**同一环境空间**的标准高斯积分，不必选择依赖 $y$ 的切平面基。不同点映为不同点，各固定 $y$ 的并列集为零测集，且有可积包络 $\exp(CL|G|)$，故质量随 $y$ 连续。凸包上的连续自映射

$$
y\longmapsto
\frac{\sum_{i\in I}\mu_i(y)a_i/\rho_i(y)}
     {\sum_{i\in I}\mu_i(y)/\rho_i(y)}
$$

有 Brouwer 不动点。在此点分子平行于 $v$，与 $v$ 点积为 $J_x$，所以 $\sum_i\mu_i b_i=0$。选择任一不动点即可。构造映射用 $\mu_i/\rho_i$，赢家分布用 $\mu_i/J_x$。两者不可互换。

## 4　保留有限测度，避免消失分母

以后 $Y$ 在 $v^\perp$ 上，原始切向高斯律记 $\gamma$。环境积分的独立法向分量已积掉。令 $H(Y)=\max_i(x_i\cdot Y-|x_i|^2/2)$，$X=x_{i(Y)}$，定义

$$
d\nu=e^H d\gamma/J_x,\qquad d\sigma=e^{H-L}d\gamma=q\,d\nu,\qquad
q=e^{-L}J_x\le e^{\eta-\Delta},\qquad \Delta=w-\log J_x\ge0 .
$$

$E_\nu X=0$。令 $M_p=\int |X|^p d\sigma$。若 $L\ge1$，对固定不动点在 (2) 取 $r=s/c$，得到
$\sigma\{c|a_i-m|\ge s\}\le\kappa^{-1}e^\eta e^{-\kappa s^2/(2L)}$。
尾积分给 $\int |c(a_i-m)|^p d\sigma\le C_p L^{p/2}$。令 $i,j$ 为两个独立 $\nu$ 赢家，由 Jensen 及成对距离上界，对于 $p\ge1$，

$$
M_p\le q E_{\nu\otimes\nu}|x_i-x_j|^p
\le 2^p(1+\delta)^p\int |c(a_i-m)|^p d\sigma
\le C_p L^{p/2}. \tag{4}
$$

此处只乘一次 $q$，没有 $q^{-1}$ 的损失。特别 $M_4\le CL^2$。若 $0<L<1$，由 $|X|\le CL$ 直接得 $M_4\le CL^4$。

## 5　轴向尾积分与符号

令 $U=X\cdot(Y-X)$，$d_i=1/\rho_i-1$，$B_i=c^2d_i(1+d_i)$，$S=U+B_i$。因 $|X|^2=c^2 d_i(2+d_i)$，有 $0\le B_i\le |X|^2$。在**原高斯律**下，给定切向 $Y$，独立的轴向标准正态只需超过赢家的门槛

$$
z=c/\rho_i-b_i\cdot Y=c-S/c,\qquad
(c^2-z^2)/2=H(Y)+c^2 d_i^2/2-S^2/(2c^2). \tag{5}
$$

因此 $R_I\ge\int Q(z)/Q(c)\,d\gamma(Y)$。这个积分还不能用 $\nu$。原稿的 Mills 下界在 $z\le0$ 也有效，因 $Q(z)/\phi(z)$ 在全轴递减，$z>c$ 时其对数损失至多 $\log(z/c)\le|U|/c^2$，这里用 $\phi(t)/Q(t)<t+1/t$，$t>0$，分部一次即可得。

更方便的做法是保留有符号的一阶项。函数
$f(z)=\log[Q(z)/\phi(z)]=\log\int_0^\infty e^{-zu-u^2/2}\,du$
由 Hölder 凸且递减。取在 $c$ 的切线，$\alpha=-f'(c)>0$，结合 (5) 得

$$
\frac{Q(z)}{Q(c)}\ge e^{H(Y)}
  \left(1+c^2d_i^2/2-S^2/(2c^2)+\alpha S/c\right).
$$

直接微分有 $E_\nu U=(\log\mathcal J(sx))'|_{s=1}\ge0$。的确，$s=1$ 处几乎处处赢家唯一，固定有限组在其邻域的差商由可积的线性乘指数包络控制，单调性见第 1 节。故 $E_\nu S\ge0$。现在才将 $e^H$ 吸收到 $\sigma$，得到

$$
e^{-L}(J-R)_+\le {\mathbf{1}}_{L\ge1}\kappa^{-1}V^4+
\frac{1}{2c^2}\int S^2 d\sigma . \tag{6}
$$

这一步允许不同于宽度原赢家的切向赢家。只需它给出一个足以过线的候选，未假定它也是真实轴向最大者。

## 6　先闭合普适阶，再保留系数

在参数 $1\pm t$ 沿用当前赢家，比较该项与所有项最大值。对任意 $t>0$，

$$
\int \exp(\pm tU-t^2 |X|^2/2)\,d\sigma
\le e^{-L}\mathcal J((1\pm t)x)
\le \exp(|1\pm t|w-L). \tag{7}
$$

负尺度用高斯对称。若除以 $q$ 要得到原稿第 44 行的 $e^{tw}$ 上界，需要第 1 节的增量界和单调性，仅用 $\mathcal J\le e^W$ 不足。但 (7) 已够用。

- $0<L<1$。取 $t=1/L$，由 (3) 和 $|X|\le CL$ 得 $\int e^{|U|/L}d\sigma\le C$。于是 $\int U^2d\sigma\le CL^2$，加上 $M_4=O(L^4)$ 即得 $\int S^2d\sigma\le CL^2$。
- $L\ge1$。取 $t=1$，令 $Z=(|U|-w-|X|^2/2)_+$。由 (7) 两种符号，对于 $s>0$，
  $\sigma\{Z>s\}\le e^{-s}(e^{w-L}+e^{-w-L})\le 2e^{\eta-s}$。
  所以 $\int Z^2d\sigma\le4e^\eta$，由 $|S|\le w+3|X|^2/2+Z$ 得

$$
\|S\|_{L^2(\sigma)}
\le w\sqrt q+\tfrac32\sqrt{M_4}+2e^{\eta/2}. \tag{8}
$$

在 $L\ge1$ 分支由 (3)、(4) 得 (8) 右端为 $O(L)$。代回 (6)，结合第 1 节，已证 **$(J-R)_+\le C e^L V^2$**。到此未用输运。

**精确系数只需在 (8) 改善第二项。** 在不动点处由 [中心矩估计 (T)](TRANSPORT.md)，

$$
M_1\le C e^{\eta-\Delta}(\sqrt\Delta+\Delta)\le C,\qquad
M_4\le M_1^{4/7} M_8^{3/7}\le C L^{12/7}.
$$

第二步直接对有限测度用 Hölder，$M_8\le CL^4$ 来自 (4)。代入 (8) 得 $\|S\|_{L^2(\sigma)}/L\le(1+\eta/L)e^{\eta/2}+C L^{-1/7}$。所以 $L\ge1,\ 0<V<v_0$ 时

$$
\boxed{\displaystyle
\frac{(J-R)_+}{e^L V^2}\ \le\
\frac12+C\left[V^2\log(1/V)+L^{-1/7}\right].} \tag{9}
$$

删空时同样由 $O(V^4)$ 误差成立。取 $v_0<e^{-1}$ 足够小。这里的余项只供核验一致性，没有主张次阶最优。全过程对 $q$ 只用上界，容许趋零、振荡或接近 1，且不需要 $V^2 L\to0$。

## 7　何谓达到与临界窗

沿用 [R181 的正交小扰动族](../R181/EXAMPLES.md#L33)，这里逐个门槛取有限近似，免用极大值二阶展开。对固定 $c,L>0$ 令 $H_n$ 是 $n$ 个独立标准正态的最大值，$\mu_n=EH_n\to\infty$。令 $r=L/(c\mu_n)<1$，$a_i=\sqrt{1-r^2}e_0+r e_i$，于是 $cV=L$ 精确成立。写 $M=\sqrt{1-r^2}Z_0+rH_n$。由第 1 节的协方差计算，$1\le E\exp[t(H_n-\mu_n)]\le e^{t^2/2}$ 对 $t\ge0$ 成立，令 $t\downarrow0$ 得方差至多 1。因此在固定 $c,L$ 下

$$
J=e^{L-c^2r^2/2} E e^{cr(H_n-\mu_n)}\longrightarrow e^L,\qquad
R\longrightarrow Q(c-L/c)/Q(c).
$$

后者因 $r(H_n-\mu_n)\to0$ 于均方，极限分布连续。以 $L\to\infty,\ L=o(c)$ 考察这两个极限的差，由 $t<\phi(t)/Q(t)<t+1/t$，有

$$
\log\frac{Q(c-L/c)}{Q(c)e^L}
=-\frac{L^2}{2c^2}+\theta,\qquad 0\le\theta\le-\log(1-L/c^2)=o(L^2/c^2).
$$

故差为 $(1/2+o(1))e^L L^2/c^2$。对每个门槛和预算可取有限 $n$ 令两项总误差小于 $e^L L^2/c^3$。这证明可由有限族序列逼近，未声称某个固定有限集合取等。

令 $D^-(c,K)=\sup_{cV\le K}(J-R)_+$，$K\ge0$。若 $K\to\infty,\ K=o(c)$，取 $L=K$ 给下界。对 $L\le K/2$ 用普适阶，除以 $e^K K^2/c^2$ 后至多 $C e^{-K/2}$。对其余 $L$ 用 (9) 并取 $V\le K/c$，误差一致消失。于是

$$
D^-(c,K)\sim \tfrac12 e^K K^2/c^2 .
$$

代入 $K=2\log c-2\log\log c+s$，固定实数 $s$，即 $D^-\to2e^s$。对任意预算函数，$e^K K^2/c^2\to0$ 足以使 $D^-\to0$。若该条件不成立，某子列上该量至少为 $\epsilon>0$。固定 $4e^s<\epsilon$，相应临界预算最终不超过该子列的 $K$，由单调性 $D^-$ 不趋零。这也覆盖不单调或远大于 $c$ 的预算。

**双侧结论只需一个已有的弱正向界。** 核对 [R181 分位数附证](../R181/BOUNDS.md#L147) 和 [支撑线比较](../R181/BOUNDS.md#L27)。对固定有限组，$f=F_M^{-1}\circ\Phi$ 凸且 1-Lipschitz。附证对 $N(t-\max a_i\cdot y)$ 做高斯热平滑和 $\Phi^{-1}$ 复合，梯度差的误差由二次屏障控制，同步方向的 Laplacian 正好给出中点项，屏障指数可依赖该固定组。最后才用 $Q(t)\le\Pr(M>t)\le |A|Q(t)$ 取远尾割线，得反函数斜率至多 1，不需任何随点数统一的极限。

具体地，$f(0)\le V$，$f(z)\ge z$，故在 $c>V$ 时 $u=f^{-1}(c)\in[c-V,c]$。在 $u$ 取支撑斜率 $\beta$，对 $f(Z)\ge c+\beta(Z-u)$ 求指数矩，得 $\log J\ge(c^2-u^2+(c\beta-u)^2)/2$。而 $R=Q(u)/Q(c)\le(c/u)e^{(c^2-u^2)/2}$。由此 $(R-J)_+\le e^L V/(c-V)$。若 $e^K K^2/c^2\to0$，则 $K=o(c)$，正侧上确界至多 $2e^K K/c^2\to0$（分 $K<1$ 和 $K\ge1$ 即见）。临界窗内同样趋零。因此全体有限组的绝对差一致趋零当且仅当 $e^K K^2/c^2\to0$。本段不涉及正偏差最优系数。
