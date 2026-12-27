# 不限制宽度时的比较

沿用 [局部定理](LOCAL.md) 的符号。以下推导只用有限维高斯积分，维数和点数可以任意变化。先给结论，再分别证明。

**定理 2。** 记 $a=\sqrt{\pi/2}$，$L(c)=\log J(c)$，$\Delta=q-c$。对任意上述集合及 $c>0$，

$$
0\le L'(c)\le V,\qquad |R-J(c)|\le a J'(c)\le a VJ(c),\qquad
-4V-2V^2\le\log R-L(c)\le\log(1+a V).
\tag{11}
$$

而且

$$
0\le\Delta\le L(c)/c\le V,\qquad
0\le L(c)-c\Delta\le 4V+2V^2+\Delta^2/2+\log(1+\Delta/c).
\tag{12}
$$

若有至少两个不同向量，则 $\Delta<L(c)/c$。从而 $c\ge1$ 时

$$
0\le c+L(c)/c-q\le (5V+\tfrac52 V^2)/c.
\tag{13}
$$

特别是 $V=o(1)$ 时，不要求 $cV$ 有界，仍有 $R/J(c)\to1$ 和 $q=c+L(c)/c+o(c^{-1})$。这是对整个宽度范围的充分条件，个别集合可能在更宽的条件下也成立。[增长阵列](SHARPNESS.md) 说明不能对所有有界 $V$ 承诺上述两个极限。小宽度区 (13) 比局部式 (1) 粗，未断言它处处最优。

## 1. 最近中心的高斯残差

去重并令 $C_i=\{x:a_i^\top x=\max_j a_j^\top x\}$。取参数 $t\ge0$。按密度

$$
\frac{1}{J(t)}\mathbf1_{C_i}(x)\phi_d(x-ta_i)\,dx
$$

同时抽取索引 $i$ 和向量 $x$。这的确是概率律，因为等长中心的最近点判据正是上述最大值判据，分界面为零测集。记 $Z=x-ta_i$，期望记作 $E_t$。

对任何光滑凸函数 $f$ 且一、二阶导数有界，单元内高斯分部积分给出

$$
\begin{aligned}
J(t) E_t[Z^\top\nabla f(Z)-\Delta_z f(Z)]
=-\sum_{i<j}\int_{C_i\cap C_j}\phi_d(x-ta_i)
\big(\nabla f(x-ta_i)-\nabla f(x-ta_j)\big)^\top n_{ij}\,dS\le0.
\end{aligned}\tag{14}
$$

只计余维一的公共面，$n_{ij}=(a_j-a_i)/\|a_j-a_i\|$ 指向 $C_i$ 的外侧。面上两密度相等，两个残差之差为 $t\|a_j-a_i\| n_{ij}$，凸性使内积非负。三个不同球面点不共线，所以多重交界无额外面项。可先截到大球再去截断，无穷远边界由高斯衰减消失。一维时用端点求和。

令 $G$ 为独立标准高斯，$0<s<1$，$f_s(z)=E f(\sqrt s z+\sqrt{1-s}G)$。它仍凸。对 $G$ 分部积分，再用 (14) 得

$$
\frac{d}{ds}E_t f_s(Z)=\frac1{2s}E_t[Z^\top\nabla f_s(Z)-\Delta_z f_s(Z)]\le0 .
$$

取两端即 $E_t f(Z)\le E f(G)$。对凸 Lipschitz 函数可先高斯平滑再取极限，因此特别适用于 $f(z)=\max_j a_j^\top z$。按固定单元积分求导，便有

$$
L'(t)=E_t[a_i^\top Z]\le E_t\max_j a_j^\top Z\le V .
$$

此处 $i$ 与 $Z$ 不独立。只比较每个固定方向的方差不足以直接得到最大值的估计。下界 $L'\ge0$ 见下一步。由 $J(0)=1$ 可知 $J(t)\le e^{tV}$。

## 2. 同一单调函数上的两种平均

令 $Y_i$ 为 $a_i^\perp$ 上标准高斯，置

$$
B(t)=\sum_i P\big((a_j-a_i)^\top Y_i\le t(1-a_i^\top a_j)\ \text{对所有 }j\big).
$$

它有界、非减、右连续。条件于 $a_i^\top g=t$ 并按胜者分解，得 $M$ 的密度几乎处处为 $\phi(t) B(t)$。相反向量在 $t=0$ 处可能造成跳跃，以下用 Stieltjes 测度 $dB$，不要求密度比可微。令 $Z_1$ 为一维标准正态，则

$$
J(c)=E B(c+Z_1),\qquad R=E[B(Z_1)\mid Z_1>c],\qquad
J'(c)=\int\phi(t-c)\,dB(t)\ge0 .
$$

对阈值 $t\le c$，前两种平均在指标 $\mathbf1_{[t,\infty)}$ 上相差 $Q(c-t)$。若 $t=c+r\ge c$，则差的绝对值为 $|Q(c+r)/Q(c)-Q(r)|\le Q(r)$。确实高斯风险率 $\lambda(x)=\phi(x)/Q(x)$ 递增，因为 $\lambda'=\lambda(\lambda-x)>0$，故 $Q(c+r)/Q(c)\le2Q(r)$。对 $r\ge0$ 有 $Q(r)\le a\phi(r)$。积分即得 $|R-J|\le aJ'$。

若 $V\le 1/(2a)$，则 $\log R\ge L(c)-2aV$。更大宽度时令 $h=2V+1$。若 $c<h$，直接用 $R\ge1$ 及 $L(c)\le cV<hV$。若 $c\ge h$，由 $L'\le V$ 得 $J(c-h)\ge e^{-hV}J(c)$。把 $J(c-h)=E B(c-h+Z_1)$ 在 $Z_1=h$ 处分开。$Z_1\le h$ 部分至多 $B(c)$，而 $Z_1>h$ 部分按 $u=Z_1-h>0$ 换元，$\phi(u+h)\le e^{-h^2/2}\phi(u)$。于是

$$
R\ge B(c)\ge J(c-h)-e^{-h^2/2}J(c)
\ge e^{-hV}(1-e^{-h/2})J(c).
$$

因 $V>1/(2a)$ 时 $-\log(1-e^{-1/2})<3V$，合并即得 (11)。

## 3. 分位映射凸性与全局单侧界

给出所用高斯凸集性质在本题的证明。设 $F_M(r)=P(M\le r)$，$H(x)=F_M^{-1}(\Phi(x))$。在分布内部 $F_M$ 连续严格递增。确实连续齐次函数 $M(g)$ 的值域为全实轴或 $[0,\infty)$，任一内部开区间的原像为非空开集。下面证明 $H$ 凸。

以 $m_\beta(x)=\beta^{-1}\log\sum_i e^{\beta a_i^\top x}$ 平滑最大值。固定 $k,\beta>0$，$p=(x,r)$，令

$$
u(t,p)=\Phi^{-1} E\Phi\big(k(r-m_\beta(x+\sqrt t G))\big),\qquad 0\le t\le1.
$$

初值凹。对 $x$ 的热方程及链式法则给

$$
2u_t=\Delta_x u-u\|\nabla_x u\|^2 .
$$

$u$ 在 $p$ 上一致 Lipschitz。事实上初值梯度模至多 $\sqrt2 k$，对期望求导后用 $y\mapsto\phi(\Phi^{-1}(y))$ 的凹性（导数为 $-\Phi^{-1}(y)$），分子中的平均密度至多 $\phi(u)$。于是 $|u(t,p)|\le C(1+\|p\|)$，常数允许依赖当前有限问题。微分合法，因为固定参数下初始光滑函数的一、二阶导数有界，$\Phi^{-1}$ 在每个有限点的取值处光滑。

令 $D=u(t,(p+p')/2)-(u(t,p)+u(t,p'))/2$。对任意 $\varepsilon>0$，考虑 $D+\eta(1+\|p\|^2+\|p'\|^2)$，其中 $\eta=\varepsilon e^{Lt}$。若首次达到零，位置有限，时间正，因为惩罚在无穷远一致占优。在该点时间导数非正。沿两点共同的 $x$ 方向取二阶导数之和，得

$$
\Delta_x u_{\rm mid}-(\Delta_x u_p+\Delta_x u_{p'})/2\ge-4d\eta .
$$

两端 $x$ 梯度分别与中点梯度相差 $4\eta x$、$4\eta x'$。于是非线性项 $-u\|\nabla_xu\|^2$ 的中点差至少为

$$
-D\|\nabla_x u_{\rm mid}\|^2-C\eta(1+\|p\|^2+\|p'\|^2).
$$

首项非负，第二项用一致梯度界和线性增长即得。取 $L>2d+C+1$ 与时间导数非正矛盾。令 $\varepsilon\downarrow0$ 得中点凹性，连续性给凹性。这里 $L$ 仅是固定有限维证明用的辅助常数，不出现在概率界中。

取 $x=0,t=1$，先 $\beta\to\infty$ 再 $k\to\infty$。无原子性保证在分布内部得到递增凹函数 $\Phi^{-1}F_M$。故逆函数 $H$ 凸。

记 $\delta(x)=H(x)-x\ge0$，非负性由 $M\ge a_0^\top g$ 得到。由分位变换与高斯平移，

$$
J(c)=E\exp\big(c\delta(c+Z_1)\big)\ge e^{c\delta(c)}=e^{c\Delta}.
$$

这里用两次 Jensen。若取等，则 $\delta$ 在全实轴为常数，$M$ 为平移正态。若 $V>0$，这与 $P(M>t)\le |A| Q(t)$ 及 $Q(t-V)/Q(t)\to\infty$ 矛盾。因此只有单点取等。

最后，$R(q,A)=Q(c)/Q(q)$，且对 $x>0$ 有 $x<\lambda(x)\le x+1/x$（分部积分后将 $1/t^2$ 以 $1/x^2$ 代替）。故

$$
\log R(q,A)\le c\Delta+\Delta^2/2+\log(1+\Delta/c).
$$

结合 $L(c)\le L(q)$ 与 (11) 在 $q$ 处的下界，得 (12) 和 (13)。
