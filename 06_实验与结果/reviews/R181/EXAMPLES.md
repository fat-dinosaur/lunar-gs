# 有限集合的反例与尖锐量纲

记 $L=cV$，$q$ 是 $\Pr(M>q)=Q(c)$ 的解，$J=J(cA)$。以下每个 $c$ 用有限点集，不将连续球的上确界直接用作有限集合。记 $\phi,\Phi$ 为标准正态密度及分布函数，$Q=1-\Phi$，$h=\phi/Q$。用到的通用界和密度表示见 [比较证明](BOUNDS.md)。

## 1. 固定二维两点已经要求二阶修正

取 $a_\pm=(\sqrt{1-r^2},\pm r)$。则 $V=r\sqrt{2/\pi}$。写 $S_s$ 表示标准正态条件于超过 $s$ 的随机变量。给定一方向投影为 $s$，该方向获胜概率为 $\Phi(rs/\sqrt{1-r^2})$。由条件胜率表示，

$$
R=2\mathbb E\Phi(r S_c/\sqrt{1-r^2}),\qquad J=2\Phi(cr).
$$

取 $r=k/c$，$k>0$ 固定。$X=c(S_c-c)$ 的尾至多 $e^{-x}$，均值 $1+O(c^{-2})$，后一式由 $h(c)=c+1/c+O(c^{-3})$ 得到。此展开只需将 $Q(c)$ 分部两次得到 $Q(c)/\phi(c)=1/c-1/c^3+O(c^{-5})$。以 $k$ 为中心 Taylor 展开即得

$$
R-J=\frac{2\phi(k)}{c^2}(k+k^3/2)+O_k(c^{-4}).
$$

特别 $R>J$，且 $L$ 有界时 $O_K(c^{-2})$ 不能一般改小。以下再证每个正预算 $K$ 下临界值余项也不能改进。记 $b=\log(2\Phi(k)),\ d=\phi(k)/\Phi(k)$。对有界 $y$，把 $S_c$ 改为 $S_{c+y/c}$，得

$$
\log R(c+y/c)=b+c^{-2}kd(1+y+k^2/2)+O_k(c^{-4}).
$$

另一方面 $\log[Q(c)/Q(c+y/c)]=y+(y+y^2/2)c^{-2}+O(c^{-4})$。由并界 $0\le c(q-c)\le\log2$，两式相等给

$$
q-c-b/c=c^{-3}\{kd(1+b+k^2/2)-b-b^2/2\}+O_k(c^{-5}).
$$

令 $p=\sqrt{2/\pi}$，由 $b=pk-p^2k^2/2+(p^3/3-p/6)k^3+O(k^4)$、$d=b'$，花括号为 $p(1-2p^2)k^3/6+O(k^4)<0$（充分小的固定 $k$）。因而任意 $K>0$ 内临界余项也可达到 $c^{-3}$ 阶。

## 2. 独立小位移造成近乎确定的平移

取 $n$ 个方向 $a_i=t e_0+r e_i$，$t=\sqrt{1-r^2}$。令 $H_n$ 是 $n$ 个独立标准正态的最大值，$\mu_n=\mathbb E H_n$，另有独立标准正态 $Z$。有

$$
M=tZ+rH_n,\qquad V=r\mu_n,\qquad J=e^{-c^2r^2/2}\mathbb E e^{crH_n}.
$$

给定 $0<L=o(c^2)$，取 $n$ 足够大使 $r=L/(c\mu_n)$ 满足 $cr\le c^{-4}$。这只需有限个点，因为 $\mu_n\to\infty$。写 $X=H_n-\mu_n$，则 $\mathbb E e^{sX}\le e^{s^2/2}$，证明见 [比较证明](BOUNDS.md)。Jensen 和该界给 $\log J=L+O(c^{-8})$。

置 $z=(c-L/c)/t$。正态风险率满足 $0<h'<1$，分别由 $h(x)>x$ 和截断正态的方差 $1-h'(x)>0$ 得到。故

$$
h(z)\,rX/t-(rX/t)^2/2
\le\log\frac{Q(z-rX/t)}{Q(z)}
\le h(z)\,rX/t .
$$

下界取指数后用 Jensen，上界用矩母函数，得 $\log\Pr(M>c)=\log Q(c-L/c)+O(c^{-8})$，包括把 $z$ 换为 $c-L/c$ 的误差。由 $h(x)=x+1/x+O(x^{-3})$ 在两端之间积分，得

$$
\log(R/J)=-\frac{L^2}{2c^2}-\log(1-L/c^2)
              +O(L/c^4+c^{-8}).
$$

- $L$ 固定时，$c^2(R-J)\to e^L(L-L^2/2)$。取 $L=1,3$ 给出异号。在同一 $L=3$，第 1 节的两点给正号，本节给负号。单靠 $L$ 连误差的符号也无法决定。
- $L\to\infty,\ L=o(c)$ 时，$J-R\sim e^L L^2/(2c^2)$。任意慢发散都足以破坏统一的 $O(c^{-2})$ 绝对误差。若 $L=2\log c-2\log\log c+s$，则 $J-R\to2e^s$。要在全部 $cV\le K(c)$ 中保证绝对差趋零，必要有 $e^{K(c)}K(c)^2/c^2\to0$，否则沿子列在预算内取上述临界窗即可。
- $L/c\to v>0$ 时 $R/J\to e^{-v^2/2}$，若 $L/c\to\infty,\ L=o(c^2)$，则 $R/J\to0$。不存在普适的正比例下界。要在全部 $cV\le K(c)$ 内保证相对误差趋零，必须 $K(c)=o(c)$。

## 3. 临界竞争时的正误差与临界值负误差

仍用第 2 节的有限集合，改成 $u\to\infty,\ u=o(c)$，$n=\lceil1/Q(u)\rceil$，$r=(u+a)/c$，$a$ 是固定实数。此时 $H_{n-1}-u\to0$ 于概率。对每个 $\epsilon>0$，上侧用 $nQ(u+\epsilon)\to0$，下侧用 $(n-1)Q(u-\epsilon)\to\infty$。同理 $H_n-u\to0$，且方差有界，故 $\mu_n=u+o(1)$。于是 $L\sim u^2$，$\log n\sim u^2/2$。

给定 $tZ+r Z_i=s$，该坐标的独有分量 $Z_i$ 的条件分布为 $N(rs,t^2)$，其余独有分量独立。代入条件胜率式，指数倾斜时再用 $t^2+r^2=1$，得

$$
\frac{R(s,A)}n=\mathbb E\Phi((rS_s-H_{n-1})/t),\qquad
\frac{J}n=\mathbb E\Phi(cr-H_{n-1})\to\Phi(a).
$$

取 $s=c$。以 $c$ 代替 $S_c$ 付出 $O(r/c)=o(r^2)$，因为 $\mathbb E(S_c-c)\le1/c$。对 $\Phi(x/\sqrt{1-r^2})$ 按 $r^2$ 展开，二阶余项一致为 $O(r^4)$，各导数都是有界高斯多项式乘有界比例因子。故对 $a\ne0$，

$$
R/J-1\sim \frac{a\phi(a)}{2\Phi(a)}\frac{L}{c^2}.
$$

尤其 $a>0$ 时正相对偏差达到 $V/c$ 阶。若取 $u^2=(4+\epsilon)\log c$，$0<\epsilon$ 固定，则 $R-J\to+\infty$，因为 $J\sim n\Phi(a)$。

**移动门槛必须重新计算。** 令 $D=c(q-c)$。并界和 $h(x)>x$ 给 $0\le D\le\log n=O(u^2)$。上面同一条件胜率式给

$$
\left|\frac{R(q,A)-J}{n}\right|
=O\big(r(q-c+1/q)+r^2\big)=O(u^3/c^2).
$$

两者除以 $n$ 后均有正常数下界，因为 $R(q,A)\ge R(c,A)$。于是 $\log R(q,A)-\log J=O(u^3/c^2)$。又由风险率积分，

$$
\log R(q,A)=\log\frac{Q(c)}{Q(q)}
 = D+\frac{D^2}{2c^2}+O(D/c^2)=\log n+O(1).
$$

故 $D\sim u^2/2$，并且

$$
q-c-\frac{\log J}{c}\sim-\frac{u^4}{8c^3}\sim-\frac{L^2}{8c^3}.
$$

这允许 $L$ 以任意慢速度发散。给定任意增长至无穷的预算，可将 $u^2$ 取为预算的一半与 $c$ 的较小者，最终仍在预算内。若 $a>0$，同一例同时有 $R>J$ 和 $q<c+\log J/c$。固定阈值的误差方向不能用来推断移动临界值的误差方向。

## 4. 全局相对上界可达

取 $n=\lfloor1/(cQ(c))\rfloor$ 个互相正交方向。$nQ(c)\to0$，故 $R/n\to1$。另一方面 $J/n=\mathbb E\Phi(c+Z)^{n-1}$。固定 $Z=z>0$ 时 $nQ(c+z)\to0$，固定 $z<0$ 时趋于无穷。支配收敛给 $J/n\to1/2$，达到 [通用上界](BOUNDS.md) 的常数 2。再由 $1-\Phi(q)^n=Q(c)$ 得 $nQ(q)\sim Q(c)$，所以 $q/c\to\sqrt2$，而 $1+\log J/c^2\to3/2$。无任何宽度限制时，候选门槛连相对于 $c$ 的首项都可能出错。
