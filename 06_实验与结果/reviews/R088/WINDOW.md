# R088 · 精确阈值、临界窗轮廓和阈值内的次项

记
$$
h=\cos(B/2),\quad q=\tan^2(B/4),\quad
T=\pi(1-q^2)/\sqrt q,\quad C_*=\pi\sqrt q,\quad
\tau_R=\epsilon_R/(R q^R).
$$
全节为单列实限幅单位球，符号见 [UNIFORM](UNIFORM.md)。使用 [PROFILE](PROFILE.md) 的两个权 $p(x)=2hx e^{-hx^2}$、$f(x)=2e^{-hx^2}/x$ 及 [CARRIER](CARRIER.md) 的样本截面定理。设 $P_R$ 为普通临界截断，$A_R=\|P_R\|_{\mathcal A}$，
$$
A_R=\log R+\kappa_B+\frac{\alpha_B}R+O_B(R^{-2}),\qquad
\kappa_B=\gamma_E-\log h,\quad \alpha_B=\frac{1-2h+3h^2}{4h}.
$$
取 $p_{\epsilon_R}$ 为任一线性最优奇微分器，即 [标量稿 sc:dual](../../../01_基础知识/sampling_manuscript/scalar.tex) 的任一最小值点。写 $N_R(\epsilon_R)=\|p_{\epsilon_R}\|_{\mathcal A}$。有限 R 不要求唯一。

## 一　对任意奇样本的统一可行半径

定义 $\rho_R$ 为最大的 $\rho$，使正指标 $1,\ldots,R$ 上任意模不超过 $\rho$ 的实目标都可由某个实奇带限单位球函数精确达到。则
$$
\boxed{\rho_R\sim T Rq^R,\qquad
 \sup_{p_0\ne0}\frac{\|p_0\|_{\mathcal A}}{\|S_{p_0}\|_{X_B^*}}
 \sim\frac{q^{-R}}{T R}.}
\tag{1}
$$
先固定 $\tau<T$，$\tau>0$。若无限多 R 有目标不满足第一式的下侧，按 $(-1)^{n-1} Rq^R d_{R,n}$ 归一，其中 $|d_{R,n}|\le\tau$。取子列使
$$
m_R=\sum_{n=1}^R \pi_{R,n} d_{R,n}\to m,\qquad
\pi_{R,n}=R^{-1/2}p(n/\sqrt R).
$$
$\sum\pi_{R,n}\to1$，故 $|m|\le\tau<T$，截面定理给精确插值，矛盾。反过来，固定 $\tau>T$ 取 $d_{R,n}=\tau$，则 $m_R\to\tau>T$，充分大 R 不可行。故第一式成立。单位球奇函数在有限格点上的像为紧凸集，紧性可由固定光滑频域截断给等度连续性、对角取局部一致极限及分布闭支撑得到。它包含半径 $\rho$ 的立方体等价于所有方向的支撑函数支配这个立方体的支撑函数，即 $\|S_{p_0}\|\ge\rho\|p_0\|_{\mathcal A}$。由此得第二式。此处 $p_0$ 遍历所有次数至多 R 的实正弦多项式。

## 二　整段临界窗的常数损失

设 $\epsilon_R>0$ 且 $\tau_R\to\tau\in[0,\infty)$。令
$$
 E_1(y)=\int_y^\infty e^{-s}\,\frac{ds}{s},\qquad
 y(\tau)=\log\frac2{1-T/\tau}\quad(\tau>T),
$$
$$
 \mathcal L(\tau)=
 \begin{cases}
 0,&0\le\tau\le T,\\
 2E_1(y(\tau)),&\tau>T .
 \end{cases}
$$
则
$$
\boxed{\frac{D_R(\epsilon_R)-D_R(0)}{\epsilon_R}
=\log R+\kappa_B-\mathcal L(\tau)+o(1).}
\tag{2}
$$
$\tau=0$ 由第一版定理直接给出。以下 $\tau>0$。取奇函数并选择正的目标方向。写
$$
g(n)=(-1)^{n-1}\epsilon_R \sigma_n,\qquad
-1\le\sigma_n\le1,\quad z_n=1-\sigma_n\in[0,2].
$$
归一的导数为
$$
 g'(0)/\epsilon_R=A_R-\sum_{n=1}^R a_{R,n} z_n+O_B(1/(R\tau_R)),
\tag{3}
$$
其中 $a_{R,n}=(-1)^{n-1}[P_R]_n\ge0$。余项来自载波证明式 (3) 对第 R 项起尾部的统一控制。由截面定理，任意可行序列满足
$$
 \liminf_R \sum_n\pi_{R,n} z_n\ge 1-T/\tau .
\tag{4}
$$
若违背，沿子列 $m_R=\tau_R\sum\pi_{R,n}(1-z_n)$ 有极限大于 T。

若 $\tau>T$，取 $y=y(\tau)$，$u_*=\sqrt{y/h}$，$\lambda=1/y$。由 $0\le z_n\le2$，
$$
 \sum_n a_{R,n}z_n
 \ge\lambda\sum_n\pi_{R,n} z_n
     -2\sum_n(\lambda\pi_{R,n}-a_{R,n})_+ .
$$
最后的正部和趋于 $\int_0^\infty(\lambda p(x)-f(x))_+\,dx$。在任意远离零的尾段用 [PROFILE 式 (3)](PROFILE.md)，靠零段用 $\lambda\pi_{R,n}$ 控制即可。由于 $f(x)/p(x)=1/(hx^2)$ 递减，正部恰取在 $x>u_*$。而
$$
 2\int_{u_*}^\infty p(x)\,dx=2e^{-y}=1-T/\tau .
$$
故 (4) 给出的最小可能损失至少为
$$
 2\int_{u_*}^\infty f(x)\,dx=2E_1(y).
$$
若 $\tau\le T$，非负性已给足够上界。

为达下界，$\tau<T$ 时取全部 $\sigma_n=1$。$\tau>T$ 时选固定 u 略小于 $u_*$，当 $n>u\sqrt R$ 令 $\sigma_n=-1$，其余为 1。则 $m_R\to\tau(1-2e^{-hu^2})$ 严格落在 $(-T,T)$ 中。可行性由截面定理保证，(3) 的实际损失趋于 $2E_1(hu^2)$。最后令 $u\uparrow u_*$。当 $\tau=T$，同样先取充分大的固定 u，再令 $u\to\infty$。由 $D_R(0)/\epsilon_R=O_B(1/(R\tau_R))$ 得 (2)。反转发生在正指标的一个尾段，非中心每点只用一次误差。

**最优微分器本身。** 对每个正有限 $\tau$，有
$$
\boxed{
 N_R(\epsilon_R)=A_R-
 \begin{cases}
 0,&0<\tau\le T,\\
 2E_1(y(\tau))+\dfrac{T}{\tau y(\tau)},&\tau>T
 \end{cases}
 +o(1).}
\tag{5}
$$
这是因为 $J_R(x)=D_R(x Rq^R)/(R q^R)-x A_R$ 是凹函数，任一最优微分器给超梯度 $N_R(x Rq^R)-A_R$。由 (2)，$J_R(x)\to-x\mathcal L(x)$ 对固定正 x 成立。极限可微，$x>T$ 时 $\mathcal L'(x)=T/(x^2 y(x))$，在 $x=T$ 处右导数亦为零。故用左右割线夹住超梯度，即得 (5)。对移动 $x_R\to x>0$，可用 $[x-2\eta,x-\eta]$、$[x+\eta,x+2\eta]$ 两条固定割线再令 $\eta\downarrow0$。$\tau=0$ 的权和由下节更精确的式子给出。故 T 既是统一插值首常数，也是这个尺度上绝对权和出现非零常数损失的分界。

## 三　阈值以下的精确二阶项

设 $\tau_R\to\tau\in[0,T)$。若 $\epsilon_R>0$，则
$$
\boxed{\displaystyle
\frac{D_R(\epsilon_R)-D_R(0)}{\epsilon_R}
=\log R+\kappa_B+
 \frac{1+2h-h^2-(1-h^2)\tau/T}{4hR}
 +o_B(1/R).}
\tag{6}
$$
而所有最优权和（允许 $\epsilon_R=0$）满足
$$
\boxed{\displaystyle
 N_R(\epsilon_R)=A_R+
 \frac{2q}{(1-q^2)R}\bigl(1-q-\tau/T\bigr)+o_B(1/R).}
\tag{7}
$$
这里的余项指固定 B 及所述收敛序列，不主张对逼近 T 的参数一致。

**固定内部参数。** 定义凹函数
$$
G_R(x)=D_R(x Rq^R)/q^R - x R A_R,\qquad
G(x)=C_*\bigl[1-(x/T)^2+2(1-q)x/T\bigr].
$$
则 $G_R(x)\to G(x)$ 对每个 $0\le x<T$ 成立。下极限由截面定理取 $d_{R,n}=x$。若 $x=0$，这已是全部约束。若 $x>0$，任取距离最优值 $o(q^R)$ 的场。由 (3) 的一致余项及刚得的下界，
$$
 \sum a_{R,n}(1-\sigma_n)=O_{B,x}(1/R).
\tag{8}
$$
故 $\sum\pi_{R,n}(1-\sigma_n)\to0$。确实，在任一固定紧段 $0<u\le n/\sqrt R\le M$ 上，$p/f$ 有界，用 [PROFILE](PROFILE.md) 式 (3) 可将 (8) 换成相应的 p 权损失趋零。靠零和无穷远部分分别以 p 的两端积分控制。于是 $m_R\to x$，由截面定理的上侧得到结论。此处即使个别样本翻转，导数尾部也不能在极限中得益。

$G_R$ 在 $x>0$ 的超梯度为 $R[N_R(x Rq^R)-A_R]$，与 (5) 一样的割线夹逼给任一 $\tau_R\to\tau\in(0,T)$ 处的极限 $G'(\tau)$。凹性还给内段函数值的局部一致收敛，或直接用邻近固定点的割线和弦作上下界。因 $C_*/T=q/(1-q^2)$，
$$
G'(\tau)=\frac{2q}{1-q^2}(1-q-\tau/T),\qquad
\frac{G(\tau)-G(0)}{\tau}
=\frac{q}{1-q^2}\bigl[2(1-q)-\tau/T\bigr].
\tag{9}
$$
结合 $A_R$ 的展开，得到 (6)、(7) 的正参数部分。

**零端须另证。** 内点凹性不足以排除零端极窄斜率层。取任一无噪最优微分器 $p_0=\sum b_{R,n}\sin(nx)$。由 [UNIFORM](UNIFORM.md) 末段，
$\|p_0-P_R\|_{\mathcal A}=O_B(1/R)$。令 $\sigma_n=(-1)^{n-1}\operatorname{sgn}(b_{R,n})$，零系数取 0。于是
$$
0\le \Delta_R=\sum a_{R,n}(1-\sigma_n)
\le2\|p_0-P_R\|_{\mathcal A}.
$$
同 (8) 后的论证得 $\sum\pi_{R,n}\sigma_n\to1$。固定 $0<s<T$，取**反向**目标 $d_{R,n}=-s\sigma_n$，故 $m_R\to-s$。截面定理给精确达到目标的场，导数残差至少为 $q^R[G(-s)-o(1)]$，这里 $G$ 沿用上式的二次多项式。无噪规则的残差范数满足
$$
\begin{aligned}
 D_R(0)/q^R
 &\ge [g'(0)-S_{p_0}(g)]/q^R\\
 &\ge G(-s)-o(1)+s R\left[N_R(0)-A_R+\Delta_R\right].
\end{aligned}
$$
故 $\limsup R[N_R(0)-A_R]\le[G(0)-G(-s)]/s$。令 $s\downarrow0$ 得 $G'(0)$。相反下界来自 $G_R$ 在 $[0,s]$ 的割线。对任意 $\tau_R\downarrow0$ 或正数列趋零，$G_R$ 在 $\tau_R$ 的所有最优超梯度和从零到 $\tau_R$ 的割线都夹在刚得的零端权上界与 $[s,2s]$ 割线之间，先取 R 极限再令 $s\downarrow0$ 即可。因而 (6)、(7) 同样覆盖 $\epsilon_R\ll q^R$。这里未用任何关于 $D_R(0)/q^R$ 收敛速度的假设。

**未断言的部分。** 恰在 $\tau=T$ 的 $1/R$ 级余项尚未闭合。判据 (5) 描述权和的常数级损失，(7) 描述内段的更早微小变化。两者都不等于某个有限 R 下各项权重第一次变号的精确预算。
