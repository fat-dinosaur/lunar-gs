# E023-N　临界噪声的一维首项与显式交替误差

[预设问题](PLAN.md) · [双场模型](../bandlimited_upper/) · [R066](../../06_实验与结果/reviews/R066/) · [R070](../../06_实验与结果/reviews/R070/)

以下是推导稿。对数级别为预设猜想，首项、受限类加法常数和显式合成是后续加强。独立审查 R071 在交流前也得到临界首项为 1 的结论，这里用不同的误差构造和系数审计。以下保留所有乘在噪声主项前的常数。

## 1　结论

一维，或二维中沿格轴的运动。固定角带宽 $0<B<\pi$，单位为弧度每格。记
$$
L=\sin^2(B/2),\quad h=\cos(B/2),\quad q=\tan^2(B/4),\qquad 0<t\le1/2.
$$
每个候选世界的物面在 $[0,1]$，允许有界函数的分布频谱，支撑在 $[-B,B]$（二维为半径 B 的圆盘）。先施加 $\sigma=3/4$ 高斯和单位箱平均。两世界得到光学场 F 与 G。首帧均在 $|n|\le R$ 的整数上，次帧分别在 $n+t,n-t$，每项误差绝对值不超过 $\epsilon$。两世界能产生**同一对**观测当且仅当
$$
|D(n)|\le2\epsilon,\qquad |E(n)|\le2\epsilon,\qquad
D=F-G,\qquad E=F(\cdot+t)-G(\cdot-t).
$$
取逐项中点即可。$M_R(\epsilon)$ 表示这些双场中 $|F'(0)|$ 的上确界。

**定理 A。** 对充分大的 R，有常数 $c_B,C_B>0$，只依赖 B，使
$$
\epsilon\left(\log R+\kappa_B-\frac{C_B}R\right)
\ \le\ M_R(\epsilon)\ \le\
\epsilon\left(\log R+\kappa_B+\frac{C_B}t\right)+C_B q^R ,
\qquad 0\le\epsilon\le c_B\sqrt R\, q^R.
$$
上界对所有噪声仍有效。因而固定 t、$\epsilon=q^R$ 时
$$
\boxed{\displaystyle\lim_{R\to\infty}\frac{M_R(q^R)}{q^R\log R}=1.}
$$
对数取自然对数。$q^R=o(\epsilon\log R)$、$t\log R\to\infty$ 且满足上行噪声范围时，除以 $\epsilon\log R$ 同样趋于 1。小于临界很多时，下界可能远弱于无噪结构歧义，不能以此否定 [R066 的下界](../../06_实验与结果/reviews/R066/)。二维格轴上界取过原点的行或列，下界用仅沿该轴变化的场。一般斜向的首项未由此式证明。此定理没有要求同一个物面同时实现正反向位移，也不要求首帧真实梯度为算法所知。

**定理 B。** 在第 5 节的奇函数测度子模型，若光学奇函数的频谱总变差预算为任一固定的充分小正常数，$\epsilon=q^R$ 时可把不确定余项进一步收紧。记这个子类的上确界为 $M_R^{\rm odd}$。有
$$
\frac{M_R^{\rm odd}(q^R)}{q^R}=\log R+\kappa_B+O_B(R^{-1/2}) .
$$
常数 $\kappa_B$ 由第 3 节的绝对收敛级数给出。子模型中的两世界满足 $E=D$，噪声主项按原预算计，无任何与去卷积有关的缩放。此式的加法常数没有宣称适用于任意有界物面。

## 2　有限带内微分器

先写一条具体的正弦多项式。令 $x\in[0,\pi]$ 为频率，$s=(\cos x-1+L)/L$。带内 $s\in[-1,1]$。取
$$
\gamma(u)=\operatorname{arcosh}((\cosh u+1-L)/L),\qquad \gamma(0)=-\log q .
$$
由 $y=\tanh(u/2)$ 的代换和 Poisson 核，
$$
\frac{x}{\sin x}=\int_0^\infty \frac{du}{\cosh u+\cos x}
 = \sum_{k\ge0} c_k T_k(-s),\qquad
c_k=\frac{2-\mathbf1_{k=0}}{L}\int_0^\infty
\frac{e^{-k\gamma(u)}}{\sinh\gamma(u)}\,du .
$$
此等式在 $x=0$ 取连续极限，带内一致绝对收敛。对 $k\ge1$，$c_{k+1}<c_k$，另有 $c_2<2c_0$。本文的微分器取
$$
P_R(x)=\sin x\sum_{k=0}^{R-1}c_k T_k(-s)
      =\sum_{n=1}^R a_n\sin(nx),\qquad
\Lambda(P)=\sum_n(-1)^{n-1} a_n(P).
$$
对整数采样，$iP_R$ 对应权 $\pm a_n/2$，两边合计的绝对权和为 $\sum |a_n|$。

因为 $\sinh\gamma(0)=2h/L$，
$\gamma(u)=\gamma(0)+u^2/(4h)+O_B(u^4)$。端点 Laplace 展开给出
$$
c_k=q^k\sqrt{\frac{\pi}{h k}}\big(1+O_B(k^{-1})\big).
$$
可直接在原点附近令 $z=\sqrt{\gamma(u)-\gamma(0)}$。反函数的导数在零点为 $2\sqrt h$，余项 $O_B(z^2)$，由高斯矩积分得到相对误差。其余部分指数更小。立即有
$$
\sup_{|x|\le B}|x-P_R(x)|\le C_B q^R/\sqrt R.
$$

## 3　权重恰好交替，绝对权和的主项恰为一

**符号。** 令 $z=\cos y$，$x=\pi-y$。此时 $-s=z+(1/L-1)(1+z)$。将 $T_k$ 在 z 处作有限 Taylor 展开。每个 $j\ge1$ 项乘 $\sin y$ 后，作为 y 的正弦多项式，系数全非负。因为 $T_\ell'(\cos y)=\ell\sin(\ell y)/\sin y$ 有非负的余弦系数，逐次求导让 $T_k^{(j-1)}$ 成为非负的切比雪夫组合，最后一次求导乘 $\sin y$ 成为非负的正弦组合。再乘 $(1+\cos y)^j$ 保持性质，由逐次倍角加法即可见到。剩余 $j=0$ 项为 $\sin y\sum_{k<R}c_k\cos(ky)$。频率 1 的系数为 $c_0-c_2/2$，其余为 $(c_{n-1}-c_{n+1})/2$，下标超出截断视为零。因此 $(-1)^{n-1}a_n\ge0$。

**总和。** 对每个正整数 n 有 $\int_0^\pi\sin(ny)\cot(y/2)\,dy=\pi$，可由狄利克雷核或有限等比和直接积分。记
$$
J_k=\Lambda(\sin x\,T_k(-s))
=\frac1\pi\int_0^\pi(1+\cos y)
  T_k\left(\frac{\cos y+1-L}{L}\right)dy .
$$
在 y 近零处，$\operatorname{arcosh}((\cos y+1-L)/L)
=\gamma(0)-y^2/(4h)+O_B(y^4)$。在该小邻域外，第 k 个多项式至多按严格小于 $1/q$ 的底数增长，因为自变量不会低于 −1。使用同样的变量替换及 $T_k(\cosh v)=\cosh(kv)$ 可得
$$
J_k=q^{-k}\sqrt{\frac{h}{\pi k}}\big(1+O_B(k^{-1})\big).
$$
所以 $c_kJ_k=1/k+O_B(k^{-2})$。增益常数中的 h 和 $\pi$ 完全抵消。若 $\gamma_E$ 表示 Euler 常数，则
$$
\kappa_B=c_0J_0+\gamma_E+
             \sum_{k=1}^\infty(c_kJ_k-1/k),\qquad
A_R:=\sum_{n=1}^R|a_n|=\Lambda(P_R)
 =\sum_{k<R} c_kJ_k=\log R+\kappa_B+O_B(R^{-1}).
$$

## 4　用这个权和控制两世界的真导数

以下需要区分频率均匀逼近和有界信号上的算子范数。先引述并给出 [R066 的差分论证](../../06_实验与结果/reviews/R066/SKELETON.md)在这里的版本。设乘子在带内用 $T_k(-s)$ 展开，亦可另乘 $\sin x$。若 $|b_k|\le C_B q^k/\sqrt{k+1}$，可用次数至多 R 的微分或插值算子达到有界信号误差 $O_B(q^R)$。这里取**原系数直接截断**，不是把改基后的系数截断。证明如下。

对带宽为 B 的有界信号，$T_k(-s)$ 本身的乘子范数为 $O_B(\sqrt{k+1})$。一种推导是在 $[-B,B]$ 上直接估计变化率，并在两个端点附近分层延拓。具体令 $\delta(x)=B-|x|$。用 $\sin(k\theta)/\sin\theta$ 的界，在靠近端点有
$$
|\partial_x T_k(-s)|\le C_B\min(k^2,k/\sqrt{\delta(x)}).
$$
在 0 附近潜在的另一平方根由 $\sin x$ 抵消，故导数为 $O_B(k)$。将区间中央取固定光滑截断。两端分别按距端点为 $d=2^{-j}d_0$ 的尺度作光滑二进分割，止于 $d\asymp k^{-2}$。中间各片长度 $O(d)$、截断导数 $O(1/d)$，完整片的 $L^2$ 模和导数模分别为 $O_B(\sqrt d)$ 和 $O_B(k+1/\sqrt d)$。最小一片向带外延伸 $O_B(k^{-2})$，保持原多项式，随后平滑截掉，端点外由双曲余弦公式可知振幅仍为 $O_B(1)$，导数 $O_B(k^2)$，同样满足两项界。由加权 Cauchy–Schwarz 和 Plancherel，逆变换的 $L^1$ 模至多为两模乘积的平方根。每片因此至多 $O_B(\sqrt k\, d^{1/4})$，几何求和即证。低阶用原三角多项式。每一片合起来在闭频带的开邻域内保留了乘子，故允许分布谱。各解析级数在闭带的某个开邻域内连同各固定阶导数一致收敛，原因是 $q<1$ 而切比雪夫多项式在缩小的复邻域内的指数增长底数可取任意接近 1。因此先按有限和作用于分布再取极限合法。尾和从 $k=R$ 起，乘 $\sin x$ 只需两次平移，故所述算子误差成立。

下面约定 $e^{iax}$ 对应移位 a。方向导数由
$$
\widehat{F'}=
\tfrac{ix}2\widehat D
-\tfrac x2\cot(tx)\widehat D+
\tfrac{x}{2\sin(tx)}\widehat E
$$
给出，奇点取可去值。它是 $E-D(\cdot-t)=F(\cdot+t)-F(\cdot-t)$ 的直接改写。奇项用 $iP_R/2$，已知样本模至多 $2\epsilon$，代价恰为不超过 $\epsilon A_R$。误差按上段至多 $C_Bq^R$，因为两差场全域模至多 1。

两个偶项只需证明，去掉常数 $\pm1/(2t)$ 后，带内切比雪夫系数 $d_k$ 满足
$$
|d_k|\le C_B t\,q^k/(1+k),\qquad
\sum_{k\ge0}|d_k|q^{-k}\le C_B t .
$$
取 $u=\sin^2(x/2)=L(1-s)/2$。两个函数
$(1-tx\cot(tx))/(2t)$ 和 $(tx/\sin(tx)-1)/(2t)$ 的 u 幂系数非负。由余切展开或正弦乘积得到第一个的正性，第二个可用 $z/\sin z=\prod_{j\ge1}\sec(z/2^j)$，又有 $x=2\arcsin\sqrt u$。两者于 $u=1$ 的总和各为 $O(t)$。每个 $u^\ell$ 在变量 −s 的切比雪夫系数非负，代入 $-s=2/L-1$ 有 $T_k=(q^{-k}+q^k)/2$。用单调求和即得第二个界。为得第一个界，注意每个函数都是 $t$ 乘以 $x^2$ 的解析函数，其一阶导（对 $x^2$）的非负级数在 $x^2=\pi^2$ 一致可和。又
$$
\frac{d x^2}{du}=
4\frac{\arcsin\sqrt u}{\sqrt u}\,(1-u)^{-1/2}.
$$
前一因子在 1 绝对可和，后一因子逐项不超过 1。因此两函数对 u 求导的各幂系数至多为 $C t$。用 $1/(1-u)$ 的非负切比雪夫展开控制，导数的切比雪夫系数至多 $C_Bt q^k$。逐项积分利用 $\int T_k=(T_{k+1}/(k+1)-T_{k-1}/(k-1))/2$（$k\ge2$），即得第一个界。

最后，作为格上卷积，$T_k(-s)$ 的系数绝对值和等于 $T_k(2/L-1)$。把 x 平移 $\pi$，用第 3 节的 Taylor 展开，未乘正弦时全是非负余弦系数。因此两个偶项合计的误差为 $O_B(t q^R+\epsilon/t)$。连同奇项即给出定理 A 的上界。实际上在上述界中可将 $\log R+\kappa_B$ 换为 $A_R$，再用 $O_B(\epsilon/R)$ 并入余项。

## 5　用显式测度实现临界噪声

这一步不必假设未知物面的谱是测度。只需在这个较小的合法子类构造两个世界。令 $\mu$ 是 $[0,B]$ 上的实有限符号测度，定义
$$
J(z)=\int\sin(xz)\,d\mu(x),\qquad
C(z)=-\int \tan(tx/2)\cos(xz)\,d\mu(x),\qquad
F=\tfrac12+C+J,\quad G=\tfrac12+C-J .
$$
三角加法即给 $D=E=2J$，$F'(0)=\int x\,d\mu(x)$。核的频响为 $H(x)=e^{-9x^2/32}\sin(x/2)/(x/2)$，在带内至少为 $H(B)>0$。将两积分除以此频响得到物面。只要 $\|\mu\|_{\rm TV}\le H(B)/4$，两物面均在 $[0,1]$，因为 $|\tan(tx/2)|\le1$。定理 B 采用这个总变差预算，也可固定更小的正值，此时常数还依赖该预算。

**显式极端噪声。** 在 $0\le\phi\le\pi$ 上取
$$
x(\phi)=2\arcsin(\sqrt L\sin(\phi/2)),\qquad
W_k(\cos\phi)=\frac{\sin((k+1/2)\phi)}{\sin(\phi/2)}
 =1+2\sum_{j=1}^k\cos(j\phi).
$$
这时 $s=\cos\phi$。记 $B_k(x)=\sin x\,W_k(s)$ 和
$$
\ell_k=\Lambda(B_k)=J_0+2\sum_{j=1}^k(-1)^jJ_j .
$$
$B_k$ 为次数 $k+1$ 的正弦多项式，故 $B_0,\ldots,B_{R-1}$ 是至多 R 阶正弦多项式的一组基。定义 $\mu$ 为下列密度通过 $x(\phi)$ 的推前测度
$$
d\nu_R(\phi)=\frac{\epsilon}{\pi\sqrt L}
\frac{\sum_{k=0}^{R-1}\ell_k \sin((k+1/2)\phi)}
     {\sqrt{1-L\sin^2(\phi/2)}}\,d\phi .
$$
由半整数正弦的正交性，$\int B_j\,d\mu=\epsilon\ell_j$。于是
$$
J(n)=\epsilon(-1)^{n-1}\quad(1\le n\le R),\qquad
\int P_R\,d\mu=\epsilon A_R .
$$
负 n 由奇性决定，$J(0)=0$。两世界在所有非中心点上都恰好用足误差预算，且两帧同号。由第 3 节 $|J_k|\le C_B q^{-k}/\sqrt{k+1}$，两次前缀和仍然有同样的阶。故
$$
\|\mu\|_{\rm TV}\le C_B\epsilon\, q^{-R}/\sqrt R .
$$
取充分小的 $c_B$ 即满足定理 A 的物面要求。再由带内一致逼近，
$$
\left|F'(0)-\epsilon A_R\right|\le
\|\mu\|_{\rm TV}\,C_Bq^R/\sqrt R\le C_B\epsilon/R .
$$
这给出定理 A 下界。对任一受限子类的可行 $\mu$，直接用 $|J(n)|\le\epsilon$ 和固定的总变差预算得到 $|F'(0)|\le\epsilon A_R+C_Bq^R/\sqrt R$，故定理 B 也成立。

**额外推论。** 对任一至多 R 阶正弦微分器 Q，上述同一测度给出
$$
\|Q\|_{\ell^1}\ge\Lambda(Q)
\ge A_R-C_B/R-C_Bq^{-R}\|x-Q(x)\|_{\infty,[0,B]}/\sqrt R .
$$
所以只要带内残差为 $O_B(q^R)$，降低噪声放大的余地至多是趋零的加法量。这里 $\ell^1$ 指正弦系数绝对值之和。一般实微分器取反对称部分不增加该代价或带内一致误差。

## 范围与先例

局部过采样的指数率有直接先例。[Huang 和 Zhang 的论文](https://arxiv.org/abs/2611.11461)讨论带限信号的最优恢复，给出同一个 q 因子。此处的目标是有界物面、同一双帧可行性以及逐点确定性噪声。这里没有将 q 或切比雪夫逼近本身作为新发现。临界常数、邻近噪声区间、不同函数类之间的可移植性仍需对照原文复核。
