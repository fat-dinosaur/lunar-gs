# 两点与增长阵列

符号见 [局部定理](LOCAL.md)。所有集合都是显式有限集，没有从任意给定过程的渐近极限交换上确界。这里“阶最优”指所述整个类上的统一保证，不要求每个成员都达到该误差。

## 一、两点。原始阶与三次宽度因子

固定 $u>0$，对 $c>u$ 取

$$
a_\pm=(\rho,\pm u/c),\qquad \rho=\sqrt{1-u^2/c^2},\qquad
v=\sqrt{2/\pi}\,u .
$$

由共同平移或直接积分得 $J(c)=2\Phi(u)$。令 $l=\log(2\Phi(u)),\ k=\phi(u)/\Phi(u)$。按胜者分解，密度比为 $B(x)=2\Phi(ux/(c\rho))$。于是

$$
\begin{aligned}
\lim c^2(R-J(c)) &=2u\phi(u)(1+u^2/2),\\
\lim c^2\{R-1-H_c(J(c)-1)\}&=2u\phi(u)(1+u^2/2)-(2\Phi(u)-1),\\
\lim c^3\{q-c-l/c\}&=uk(1+l+u^2/2)-l-l^2/2 .
\end{aligned} \tag{15}
$$

**计算。** 试取 $x=c+l/c+s/c^3$，$|s|\le S$，下文大 $O$ 的常数也允许依赖 $S$。条件于标准正态 $Z>x$，令 $T=x(Z-x)$，则 $T$ 在非负轴上的密度为 $H_x\exp(-T-T^2/(2x^2))$，均值 $1+O(x^{-2})$，二阶矩有界。故

$$
E[B(Z)\mid Z>x]
=2\Phi(u)+\frac{2u\phi(u)}{c^2}(1+l+u^2/2)+O_u(c^{-4}).
$$

先把 $x$ 直接取成 $c$ 就给出前两式。一般情形再乘尾比，利用

$$
\log\frac{Q(x)}{Q(c)}
=-l-\frac{s+l+l^2/2}{c^2}+O_u(c^{-4}),
$$

上式可由 $Q(y)=\phi(y)/(yH_y)$ 得到。总尾比对数的二阶系数为第三式右边减 $s$，在候选常数两侧各取任意固定小偏移，单调性给出真根极限。

记 $a_1=\sqrt{2/\pi}$。将 (15) 三个右端在 $u\downarrow0$ 展开，分别为

$$
a_1u+O(u^5),\qquad
\frac{a_1}{6}u^3+O(u^5),\qquad
\frac{a_1(1-4/\pi)}6u^3+O(u^4).
$$

最后一式可用 $k=l'$ 和 $l=a_1u-a_1^2u^2/2+(2a_1^3-a_1)u^3/6+O(u^4)$ 核对。三个首系数均非零。对任意 $K>0$，可固定足够小的 $u$ 使 $v\le K$，故原始二阶和三阶均不能换为一致小 $o$。先选 $u_j\downarrow0$，再对每个 $u_j$ 选充分大的 $c_j$ 使缩放误差距其极限小于 $u_j^4$，就得到 $v_j\to0$ 的联合序列。故原始尾差的 $v/c^2$、校正尾差的 $v^3/c^2$、临界值差的 $v^3/c^3$ 也不能在整个小宽度区换成一致小 $o$。此处不声称固定 $u$ 的展开已对所有趋零速率一致。

## 二、同一有界宽度内尾差可以反号

取 $n\ge2$，独立标准正态 $Z_i$，$N_n=\max_{1\le i\le n}Z_i$，$m_n=E N_n\to\infty$。固定 $v>0$，取

$$
a_i=\sqrt{1-r^2/c^2}\,e_0+(r/c)e_i,\qquad r=v/m_n .
$$

当 $n$ 充分大时有意义，且恰好 $cV=v$。固定 $c$ 先令 $n\to\infty$。由 [旋转矩界 (3)](LOCAL.md#L44-L52) 得 $rN_n\to v$ 在二次均值下成立，指数也一致可积。故

$$
J(c)=e^{-r^2/2}E e^{rN_n}\longrightarrow e^v,\qquad
R\longrightarrow Q(c-v/c)/Q(c).
$$

沿任意 $c\to\infty$ 可选有限 $n(c)$ 使两误差各小于 $c^{-4}$。直接展开正态尾，得

$$
c^2(R-J(c))\longrightarrow e^v(v-v^2/2).
$$

取 $v>2$ 为负，而同 $v$ 下两点族的第一式为正。因此不可对所有有界宽度的类断言单向尾比界。这不冲突于 [临界值的单侧界](GLOBAL.md)。

## 三、任意发散上限都会破坏原两阶保证

下例同时覆盖任意慢增长、常正宽度和增长宽度。固定 $0<\beta<1$，取任意 $u=u(c)\to\infty$ 且 $u=o(c^2)$。这里 $u$ 是宽度的目标尺度，与第一节的两点参数分开。记

$$
m=\sqrt{u/\beta},\quad n=\lceil1/Q(m)\rceil,\quad
\sigma=\sqrt{1-\beta u/c^2},\qquad
a_i=\sigma e_0+(\beta m/c)e_i,\quad 1\le i\le n .
$$

都是单位向量。写 $U=m(N_n-m)$、$\psi(s)=\log E e^{sU}$，两者随 $c$ 变化。于是

$$
M=\sigma Z_0+(u+\beta U)/c,\qquad
\log J(c)=(1-\beta/2)u+\psi(\beta),\qquad
v=cV\sim u.
\tag{16}
$$

为验证最后一式，$P(U>x)\le 2e^{-x}$ 对 $x\ge0$ 成立，由并集界与 $Q(m+x/m)/Q(m)\le e^{-x}$ 得出。故 $E(N_n-m)_+\le2/m$。任意固定 $0<\varepsilon<1$，$nQ((1-\varepsilon)m)\to\infty$，所以 $P(N_n\ge(1-\varepsilon)m)\to1$。$E(N_n)_-$ 由单个正态负部控制，于是 $EN_n/m\to1$。另有 $P(U\ge0)\ge1-e^{-1}$。因此在任一紧子区间 $I\subset(0,1)$，$\psi$ 和 $\psi'$ 一致有界。正尾用上述指数界，负侧用 $|x|^j e^{sx}$ 在 $x\le0$ 上一致有界。无需假设极值收敛速率。

**尾比换元引理。** 对 $y\to\infty,\ \theta\in I$ 及有界 $s$，

$$
E\frac{Q(y+(s-\theta U)/y)}{Q(y)}
=e^{-s+\psi(\theta)}+O_I(y^{-2}).
\tag{17}
$$

常数还允许依赖 $s$ 的上界与下界。事实上 $0<\lambda'(x)<1$，前一不等式见 [全局比较](GLOBAL.md)，后一式由 $1-\lambda'(x)=\mathrm{Var}(Z\mid Z>x)>0$ 直接分部积分得到。令 $z=s-\theta U$。尾比对数与 $-z$ 的差介于 $-(\lambda(y)/y-1)z-z^2/(2y^2)$ 与 $-(\lambda(y)/y-1)z$ 之间，且 $0<\lambda(y)/y-1\le y^{-2}$。故尾比与 $e^{-z}$ 的差的绝对值不超过

$$
y^{-2}(|z|+z^2/2)\exp(-z+z_-/y^2).
$$

上述正尾估计允许把指数参数稍微放大而仍小于一，故可一致积分。这也处理了条件阈值偶尔变负的事件。

**临界值。** 试探阈值 $\sigma c+(u+\sigma s)/c$。相应尾比恰为 (17) 在 $y=c,\theta=\beta/\sigma$ 时的左端，$\theta$ 最终落在某个固定 $I$ 内。用两个固定常数夹住根，再在此区间对 (17) 取对数，得到 $s=\psi(\beta/\sigma)+O_\beta(c^{-2})$。从而

$$
\begin{aligned}
 c(q-c)-\log J(c)
 &=-\tfrac12c^2(1-\sigma)^2+\sigma\psi(\beta/\sigma)-\psi(\beta)+O_\beta(c^{-2})\\
 &=-\frac{\beta^2 u^2}{2(1+\sigma)^2c^2}+O_\beta\big((1+u)/c^2\big).
\end{aligned}
$$

**原始尾。** 令 $y=(c-u/c)/\sigma\sim c$。条件于 $U$，在 (17) 中取 $s=0,\theta=\beta y/(c\sigma)$。用正态尾展开及 $\theta-\beta=O_\beta(u/c^2)$ 得

$$
\begin{aligned}
\log(R/J(c))
 &=\tfrac12(c^2-y^2)-(1-\beta/2)u+\log(c/y)
     +\psi(\theta)-\psi(\beta)+O_\beta(c^{-2})\\
 &=-\frac{(1-\beta)^2u^2}{2\sigma^2 c^2}+O_\beta\big((1+u)/c^2\big).
\end{aligned}
$$

因此对这族有两个同时成立的严格等价式

$$
\boxed{\quad c+\log J(c)/c-q\sim\frac{\beta^2V^2}{8c},\qquad
\log(J(c)/R)\sim\frac{(1-\beta)^2V^2}{2}.\quad}\tag{18}
$$

结论按宽度解释如下。

- 对任意沿 $c\to\infty$ 无界的非负容许上限 $v\le K(c)$，取 $K(c)\to\infty$ 的子列并令 $u=\min(\sqrt{K(c)},\sqrt c)$，其他位置取单点。沿子列 $v\sim u$，终有 $v\le K(c)$，同时 $c^3(c+\log J(c)/c-q)$ 和 $c^2|R-J(c)|$ 都发散。后者用 $V\to0,\ J(c)\ge1$。故以宽度上限定义的整个类上，原两个误差阶要求上限最终有界。个别阵列不受此逆命题约束。
- 取 $u=V_0 c$，任意 $V_0>0$，则 $V\to V_0$，$R/J(c)$ 不能趋于一，临界值余项也不能为 $o(c^{-1})$。结合 (11) 和 (13)，对按 $V$ 上限截取的类，保证这两个弱结论的共同尖锐条件是上限趋零。取 $c\ll u\ll c^2$（两个相邻比值均趋零），(11)、(13) 中的大宽度二次项的阶也有见证。
- 若取 $u=\kappa c^2$，$\kappa>0$ 固定且足够小使 $\beta<\sigma$，则临界值的同一推导仍成立，$\sigma=\sqrt{1-\beta\kappa}$ 固定。此时 $(q-c)/(\log J(c)/c)$ 趋于 $1-\beta^2\kappa/(2(1+\sigma)^2(1-\beta/2))<1$。连临界增量的相对首项也不能无条件保留。

## 四、固定有限集为何不同

固定 $A$，去重后 $n\ge2$，最近两点距离为 $d_*>0$。按胜者分解，条件于第 $i$ 个投影取值 $t>0$，每个竞争者超过它的概率至多 $Q(td_*/2)$，直接用 [两点条件概率](LOCAL.md#L54) 即得。故 $0\le n-R\le n(n-1)Q(cd_*/2)$。另将 $J(c)$ 写成各中心高斯密度之最大值的积分，总和与最大值之差不超过所有两两最小值之和。沿中心连线积分，每对的重叠为 $2Q(c\|a_i-a_j\|/2)$，故 $0\le n-J(c)\le n(n-1)Q(cd_*/2)$。

此时 $cV\to\infty$，但 $R-J(c)$ 指数小。令 $l_n=\log n$，由第一节的尾展开在 $l=l_n$、$s=-l_n-l_n^2/2$ 处得到试探阈值，其对数尾误差为 $O_A(c^{-4})$。在真根和试探值处均可用上述 $R$ 界将最大值尾替换为 $nQ$，再用 $\lambda(x)\ge c$ 对 $x\ge c$ 成立，得到

$$
q=c+\frac{\log J(c)}c-\frac{l_n+l_n^2/2}{c^3}+O_A(c^{-5}).
$$

所以宽度上限的必要性针对允许所有维数与基数的统一误差。固定集已能违反逐阵列的“原误差阶必需 $cV$ 有界”说法，且固定集上临界值的三阶误差仍可非零。
