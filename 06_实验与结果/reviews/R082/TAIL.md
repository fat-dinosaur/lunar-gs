# 下界，保留 Taylor 余项中随距离变化的对数

[预案](PLAN.md) · [尺度和上界](FILTER.md) · [此前的单斜率证明](../R079/SLACK.md)。本节同时覆盖一维和二维的奇测度子问题，并允许在格点上扣去 [R079 的中心扰动](../R079/SMALL_T.md) 已用的噪声。维度记作 $p\in\{1,2\}$。保留 $B,q,\ell,a,d,L,V$ 的定义，$\epsilon>0$。

## 一　待证的有限对偶界

记 $\mathcal B$ 为闭球，$|v|_2=1$，$w=\|v\|_1$。$\delta>0$ 为固定的光学正弦测度总变差预算。取格点占用量 $\tau_\nu$，$\nu\in\mathbb Z^p\setminus\{0\}$，满足 $0\le\tau_\nu<1$ 且 $\tau_\nu=O((1+|\nu|)^{-2})$，关于格轴反射不变。可取全零。下文常数可依赖 B、$\delta$ 和固定的 $\tau$。对
$$
P(\xi)=\sum_{0<\|\nu\|_\infty\le R}a_\nu\sin(\nu\cdot\xi),
\qquad A=\sum_\nu(1-\tau_\nu)|a_\nu|,
\qquad Z=\epsilon^{-1}\|v\cdot\xi-P(\xi)\|_{\infty,\mathcal B}
$$
证明
$$
\boxed{A+\delta Z\ \ge\ w V-C.}
\tag{1}
$$
可取正负格点各一项或只取每对中的一个。由实 Hahn–Banach 距离对偶，左侧对全部 P 的下确界，乘以 $\epsilon$，恰为实有符号测度在
$$
\|\mu\|_{\rm TV}\le\delta,\quad
|J(\nu)|\le\epsilon(1-\tau_\nu),\qquad
J(z)=\int_{\mathcal B}\sin(\xi\cdot z)d\mu(\xi)
$$
下的最大 $\partial_v J(0)$。理由是取 $C(\mathcal B)\oplus\mathbb R^{\mathcal I}$ 上的范数 $\delta\|f\|_\infty+\epsilon\sum(1-\tau_\nu)|a_\nu|$，求 $(v\cdot\xi,0)$ 到 $(P_a,-a)$ 子空间的距离。消去泛函的第二分量就是各个正弦矩，所有非中心权重严格正。中心恒为零，已删除。原始标量误差对偶的来源和适用范围见[文献复核](../../../03_参考文献/有噪局部恢复/README.md)。这里只要求测度子类给出下界。

## 二　单切片与加权余量

反射坐标后 $v_j\ge0$。在二维写 $\nu=(n,m)$，$P_1=\sum a_{nm}\sin(nx)\cos(my)$，$P_2=\sum a_{nm}\cos(nx)\sin(my)$。固定小 $u>0$，
$$
Q_u(x)=P_1(x,u)+P_2(u,x),\qquad b=\sqrt{B^2-u^2}.
$$
一维令 $m=0$、$Q_u=P$、$b=B$。两种情形均有 $\|Q_u(x)-wx\|_{[-b,b]}\le2\epsilon Z$，由反射投影得到。记 $m'=(-1)^{n+m}m,\ k=n+m'$。单项在 $Q_u(\pi-s)$ 中除系数及 $(-1)^{n+1}$ 外为
$$
\sin(ns)\cos(m'u)+\cos(nu)\sin(m's).
$$
当 $s=u$ 时恰为 $\sin(ku)$。在实段 $|s|\le u$ 它的模至多 $2\min(1,|k|u)$，因为 $m'=-n$ 时为零且关于 $m'$ 的导数模至多 $2u$。这样两条轨道用同一份成本。

取 $0<h\le u_0/2$，$\phi(u)=1-u/u_0$ 在 $[0,u_0]$。记
$$
T_h(k)=\frac2\pi\int_h^{u_0}\phi(u)\sin(ku)\frac{du}{u}.
$$
对足够小的 $u_0$，由 [R079 逐点权重界](../R079/SMALL_T.md) 第四节，
$$
1-\tau_\nu-|T_h(k)|\ge c\min(1,h|k|).
\tag{2}
$$
为明确一般 $\tau$ 的适用性，简述关键点。$k\ge0$ 时，$1-T_0(k)=\frac2\pi\int_{ku_0}^\infty(1-\cos z)z^{-2}dz\ge c/(1+ku_0)$。若 $kh\le\pi/2$，去掉的首段至少 $2kh/\pi^2$，至多 $2\operatorname{Si}(\pi/2)/\pi<1$。若 $kh>\pi/2$ 则 $|T_h(k)|\le8/\pi^2$。故 $1-|T_h(k)|\ge c[(1+u_0|k|)^{-1}+\min(1,h|k|)]$。因 $|k|\le\|\nu\|_1$，大指标的 $\tau_\nu$ 可用第一项吸收。对有限个小指标缩小 $u_0$，利用 $|T_h(k)|\le 2|k|u_0/\pi$ 即可。

以 $S=\sum |a_\nu|(1-\tau_\nu-|T_h(k)|)$ 表示未用的成本。于是
$$
A\ge S+\frac2\pi\int_h^{u_0}\phi(u)Q_u(\pi-u)\frac{du}{u},
\qquad
|Q_u(\pi-s)|\le C (u/h) S
\quad(h\le u\le u_0,\ |s|\le u).
\tag{3}
$$

## 三　加强外推

目标是对 $h\le u\le u_0$ 且 $Ru^2\ge1$ 证明
$$
\begin{aligned}
|Q_u(\pi-u)-w(\pi-u)|
&\le C[1+(u/h)S]e^{-cRu^2}\\
&\quad+C(1+Z)\exp\{\ell-cRu^2\log(1/u)\}.
\end{aligned}
\tag{4}
$$
第二个指数里的 $\log(1/u)$ 是本节的关键。直接将其换成常数，只会得到 [R079](../R079/SLACK.md) 的较弱尺度。

取比较多项式 $P_*$ 为 [FILTER](FILTER.md) 的 $K=0$ 截断，带宽 b，令 $q_b=\tan^2(b/4)$，$\gamma_b=-\log q_b$。它全周期一致有界，带内误差 $O_B(q_b^R/\sqrt R)$。当 $0<u\le u_0$，有 $|P_*(\pi-u)-(\pi-u)|\le C_B e^{-c_B R u^2}$。确实，带外集中核归一后至多 $C_B\sqrt R e^{-c_B R r^2}$，$r=\pi-|x|$，从 b 积分到 $\pi-u$ 即可。以上常数对 b 在 B 附近紧区间一致。

令 $l_b=\sin^2(b/2)$，
$$
g_b(s)=\operatorname{arcosh}\frac{\cos s+1-l_b}{l_b},\qquad
F(s)=[Q_u(\pi-s)-wP_*(\pi-s)]\sin s\,e^{-Ng_b(s)},\quad N=R+1.
$$
在固定小复盘 $|s|\le r_0$ 取实端正的解析分支。缩小 $u_0$，取固定 $a_0,d_0,D>0$，则对小实 s 有
$$
a_0 s^2\le\gamma_b-g_b(s)\le d_0 s^2,\qquad
0\le\gamma_b-\gamma\le D u^2,\quad\gamma=-\log q .
$$
这用到了 $B-b=O_B(u^2)$。$[Q_u(x)-wP_*(x)]\sin x$ 为 $\cos x$ 的至多 N 次多项式，带内界 $C q^R(1+Z)e^\ell$。把 $\cos x$ 从 $[\cos b,1]$ 映到 $[-1,1]$，再作 $-(\zeta+\zeta^{-1})/2$ 代换乘 $\zeta^N$。由单位盘最大模原理，取 $\zeta=e^{-g_b(s)}$ 得
$$
\max_{|s|\le r_0}|F(s)|\le Cq^R(1+Z)e^\ell .
$$
在实段 $|s|\le\theta u$ 则由 (3) 得
$$
|F(s)|\le Cu[1+(u/h)S]e^{-N\gamma_b+Nd_0\theta^2u^2}.
$$

选 $0<\theta<1$ 使 $d_0\theta^2<a_0/4$，令 $J=2/\theta$，选 $\lambda>0$ 使 $\lambda\log J<a_0/4$。取 $K'=\lceil\lambda N u^2\rceil$ 阶 Taylor 多项式，在 $|s|\le u\le r_0/2$ 的尾界为 $C q^R(1+Z)e^\ell(u/r_0)^{K'+1}$。多项式从实段外推到 u 放大至多 $J^{K'}$。乘回 $e^{Ng_b(u)}/\sin u$ 后，实段项贡献 (4) 的第一项。Taylor 余项额外的一次 u 与分母抵销，$q^R e^{N\gamma_b}\le C_B e^{DNu^2}$。故其贡献至多
$$
C(1+Z)\exp\left\{\ell+Nu^2[D-\lambda\log(r_0/(Ju))]\right\}.
$$
缩小固定 $u_0$ 使方括号不超过 $-(\lambda/2)\log(1/u)$。加回比较多项式尾项得到 (4)。

## 四　选择 h，支付整个噪声区间

若 $\ell\ge R$，则 $d=1$，$V\le\log2$，(1) 已成立。以下 $\ell=a<R$。取
$$
Rh^2=K_0 L
$$
其中 $K_0$ 为待定大常数。若 $h>u_0/2$，则 $V\le\log(1+4K_0/u_0^2)$，(1) 仍成立。否则可设 $u_0<e^{-1}$。此时
$$
\ell\le Ld\le L[1+\log(R/L)]
=L[1+\log K_0+2\log(1/h)] .
$$
第二步用 $L\le1+a$ 和 $R/L>1$。取 $K_0$ 足够大且与 R、$\epsilon$ 无关，便有 $\ell\le (c/2)Rh^2\log(1/h)$，因为 $\log(1/h)\ge1$，$K_0$ 超过固定倍数的 $1+\log K_0$ 即可。$u^2\log(1/u)$ 在该段递增，故 (4) 第二项至多 $C(1+Z)e^{-c'Ru^2}$。

代入 (3)，目标项的积分为 $2w\log(1/h)+O_B(1)$。将 $s=u/h$ 代入，误差至多
$$
C\int_1^\infty (1+Z+sS)e^{-c'K_0 Ls^2}\,\frac{ds}{s}
\le 1+\tfrac12\delta Z+\tfrac12 S ,
$$
最后一步再增大 $K_0$，利用 $L\ge1$。因 $2\log(1/h)=\log(R/L)-\log K_0$，(1) 得证。常数允许依赖所取固定正测度预算和格点占用函数，未随 R、噪声和方向变化。
