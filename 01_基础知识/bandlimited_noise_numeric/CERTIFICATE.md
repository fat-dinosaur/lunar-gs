# 连续频率夹逼的证明与整数实现

[结果](README.md) · [预案](PLAN.md) · [见证](witness.json) · [核验器](check.py) · [原始区间](intervals.json)

## 一、原始模型和连续测度对偶

一维辐射 $f_\pm$ 取值在 $[0,1]$，位移为 $\pm t$，$t=1/4$。核为标准差 $3/4$ 的归一高斯和单位方箱的卷积，频响为
$$
H(\omega)=e^{-9\omega^2/32}\operatorname{sinc}(\omega/2),
\qquad\operatorname{sinc} x=\sin x/x .
$$
取 $B=\pi/2,\ z\in[0,1],\ \omega=2\arcsin(z/\sqrt2)$。设 $\lambda$ 为任意实符号 Borel 测度，$\|\lambda\|_{\rm TV}\le 1$。明确限定如下子类
$$
f_\pm(x)=\tfrac12\pm\int c(z)\sin(\omega(x\mp t/2))\,d\lambda(z),
\quad c(z)=\frac{z}{5H(\omega)\sin\omega\cos(\omega t/2)} .
$$
所有零点均按极限处理。$z/\sin\omega=1/\sqrt{2-z^2}\le1$。$H$ 在该段正且不增。用 $\pi<22/7$ 和负指数在 0.7 处的五次下多项式可得 $e^{-9\pi^2/128}>0.49$，再由二次下界得 $\operatorname{sinc}(\pi/4)>0.89$、$\cos(\pi/16)>0.98$。三者相乘大于 0.4，故 $0<c(z)<1/2$。每个场都合法。积分为有界频率正弦的有限总变差叠加，分布谱支撑在 $[-B,B]$。未假设一般带限有界场必服从此归一化。

光学场为 $F,G$，分别对应 $+,-$。正弦和差公式给
$$
\frac{F(x)-G(x)}2=\frac{F(x+t)-G(x-t)}2
=J(x)=\frac15\int z\,\frac{\sin(\omega x)}{\sin\omega}\,d\lambda .
$$
因此每一帧逐点都可取双世界中点为共同读数。两世界可解释同一份双帧观测当且仅当 $|J(n)|\le\varepsilon,\ n=1,\ldots,R$，负 n 和 0 由奇性自动满足。这里每次观测的预算是 $\varepsilon$，两世界之间相差可至 $2\varepsilon$。中心导数 $F'(0)=J'(0)$，公共偶部无贡献。记
$$
V_n(z)=\tfrac15 z U_{n-1}(1-z^2),\qquad
f_*(z)=\tfrac15 z\,D(z^2),\quad
D(x)=\frac{\arcsin\sqrt{x/2}}{\sqrt{x/2}\sqrt{1-x/2}} .
$$
$U_{n-1}$ 为第二类 Chebyshev 多项式，$U_{n-1}(\cos\omega)=\sin(n\omega)/\sin\omega$。于是 $J(n)=\int V_n\,d\lambda$，$F'(0)=\int f_*\,d\lambda$。变号对称允许直接最大化导数。最优值满足
$$
M_R(\varepsilon)=\max_{\|\lambda\|_{\rm TV}\le1,\ |\int V_n\,d\lambda|\le\varepsilon}
\int f_*\,d\lambda
=\min_{p\in\mathbb R^R}
\left(\|f_*-\sum_{n=1}^R p_n V_n\|_{\infty,[0,1]}+\varepsilon\sum_{n=1}^R|p_n|\right).
\tag{1}
$$

不等号 $\le$ 由逐项积分和绝对值直接成立，已足以颁发上界。等号可由有限维分离证明。所有可能的矩与目标组成向量 $\pm(V_1,\dots,V_R,f_*)(z)$ 的紧凸包。取任意 $a>M_R$，该凸包与 $[-\varepsilon,\varepsilon]^R\times[a,\infty)$ 严格分离。令凸包一侧为较小值，则分离法向最后一维非负，且两组的矩投影都含原点，故最后一维严格正。规范成 $(-p,1)$ 即得右侧存在值小于 a。令 a 降到最优值。$V_n$ 次数各异，线性无关，故对偶目标强制有界子水平集，最小值可达。论证含 $\varepsilon=0$。本次只核各自可行的原始、对偶见证，不以候选恰好最优为前提。

## 二、见证和无理预算

整数标度为 $Q=10^{120}, S=10^{160}$。`witness.json` 内 `z` 的整数 $Z_i$ 表示 $z_i=Z_i/Q$，`p` 同理。点必须互异且在 $(0,1]$。`mu` 为非零噪声档的有符号整数 $m_i$，实际原子权取 $m_i/D_*$，其中 $D_*$ 是核验时计算的 `normalizer`。不能把 `mu` 直接按 Q 除完当作可行测度。大整数须原样解析，不可经过二进制浮点中转。

`budget` 把噪声包为 $e_-/S\le\varepsilon\le e_+/S$。两个人工亮度档可精确表示。$q=3-2\sqrt2$ 用 $\lfloor\sqrt{2S^2}\rfloor$ 及相邻整数夹住，逐乘 R 次，每次向外取整。原始端只用 $e_-$，对偶端只用 $e_+$。`intervals.json` 中 `lo, hi, uniform, penalty, eps_lo, eps_hi, arc_error, arithmetic_and_series_error` 均需除 S。`arc_error` 是连续网格余量，已计入 `uniform`。

在 $x\in[0,1]$ 有
$$
D(x)=\int_0^1\frac{dy}{1-x(1-y^2)/2}=\sum_{j=0}^\infty a_j x^j,
\quad a_0=1,\quad a_j/a_{j-1}=\frac{j}{2j+1}.
$$
由正项几何展开和分部积分得到递推，$a_j\le 2^{-j}$。故 $0\le f_*\le2/5$。取 $m=222$，$A_j=\lfloor Sa_j\rfloor$。多项式 $\sum A_j x^j$ 与 $S D(x)$ 的误差至多
$E=m+1+\lceil S/2^m\rceil$。在精确有理节点进行整数 Horner 时，每步下取整，因 $x\le1$ 误差共至多 m 个整数单位。再乘 $z/5$ 下取整，故核验器对 $S f_*$ 的单点预算 $E+m+1$ 充分。

## 三、可行测度下界

**有噪。** 记 $W=\sum |m_i|$。用 $U_0=1,\ U_{-1}=0$ 出发，在 $x_i=1-z_i^2$ 计算递推 $U_j=2x_i U_{j-1}-U_{j-2}$，以 S 为单位每步下取整。一次舍入注入在 k 步后按 $U_k(x_i)$ 放大，模至多 $k+1$，故任一所需阶的总舍入误差小于 $R^2$。令 $\widehat U$ 表示对应整数，取
$$
D_*=\max\left\{W,\left\lceil
\frac{\lceil\max_n|\sum m_i Z_i\widehat U_{n-1}(x_i)|/(5Q)\rceil +WR^2}{e_-}
\right\rceil\right\}.
$$
则归一后总变差不超过 1，所有读数均满足限制。将各点目标乘 $m_i$ 求和，扣除 $W(E+m+1)$，再除 $D_*$ 向下取整，得到以 S 为单位的严格下界。

**无噪。** 这时必须满足精确矩等式。取 $R+1$ 个节点，
$$
d_i=Z_i\prod_{j\ne i}(Z_i^2-Z_j^2),
\quad b_i=\frac{S\max|d_j|}{d_i},\qquad
\lambda_i=\frac{b_i}{\sum_j|b_j|}.
$$
按 Lagrange 插值比较 $X^R$ 项系数，得到对一切次数小于 R 的多项式 P 有 $\sum_i b_i Z_i P(Z_i^2)=0$。故全部 R 个矩严格为零。核算目标时才用 $\lfloor b_i\rfloor$，每点权重误差小于 1，目标单点模小于 S。于是再扣 $(R+1)S$，分母取 $\sum|\lfloor b_i\rfloor|+R+1$。程序先核分子为正。被证明可行的是上述精确有理测度。

## 四、连续频带上界

直接对 $f_*-\sum p_n V_n$ 的振荡大项作浮点相减不可靠。`residual` 先在整数域生成
$$
P(z)=\sum_{j=0}^m B_j z^{2j+1}
=z\left[\sum_{j=0}^m A_j z^{2j}-\sum_{n=1}^R S p_n U_{n-1}(1-z^2)\right].
$$
因 $Q\mid S$，对偶项所有系数都是精确整数。$P$ 与 $5S(f_*-\sum p_n V_n)$ 之间的误差至多 E。

设 $T(\theta)=P(\cos\theta)$，$0\le\theta\le\pi/2$。精确余弦系数和曲率界为
$$
C_k=\sum_{j=k}^m B_j 4^{-j}{2j+1\choose j-k},\qquad
\|T''\|_\infty\le C_*=\left\lceil\sum_k(2k+1)^2|C_k|\right\rceil .
$$
先合并同频项再取绝对值，这一步保留了极小残差的抵消。取二次幂 N，网格 $\theta_i=i\pi/(2N)$。端点在网格中，内部绝对峰值若非零则一阶导数为零，最近网点角距至多 $\pi/(4N)$。于是连续最大值比网点最大值至多多出 $\pi^2 C_*/(32N^2)<5C_*/(16N^2)$，零曲率时直接取等号上界。核验器自动加密至这项除以 $5S$ 后不超过原始下界的千分之一。

**网点本身也有误差。** 从 $\cos(\pi/2)=0$ 起用 $\cos(\alpha/2)=\sqrt{(1+\cos\alpha)/2}$ 和整数平方根逐次下取整。该映射在 $[0,1]$ 导数小于 $1/2$，步进余弦 c 的绝对误差小于 $2/S$。用 $T_i(c)$ 递推网点，每步再下取整。由 $|T_i'|\le i^2$，再用上一节的第二类多项式传播舍入，网点总误差至多 $3N^2/S$。夹回 $[0,1]$ 不增误差。P 在这段的 Lipschitz 常数至多 $\sum_j(2j+1)|B_j|$，故 `node` 直接包住角度网点的影响。网点有理平方精确，Horner 和最末乘法合计至多 $m+1$ 个整数单位。

最后以网点观测绝对峰值加曲率余量、节点误差、Horner 预算和 E，再除 5 向上取整，得 `uniform`。补上 $e_+\sum|p_n|$ 向上取整得到总上界。连续频率已全部覆盖，求解阶段如何取点不影响此证书。
