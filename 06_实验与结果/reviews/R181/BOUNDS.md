# 不依赖维数的比较

采用 [R178 记号](../R178/PLAN.md#L7)，$c>0$，$L=cV$，简写 $R=R(c,A),\ J=J(cA)$。$\Phi,\phi,Q$ 分别为标准正态分布函数、密度和右尾。以下常数均为绝对常数，除非另标。取 $c\to+\infty$，集合允许依赖 $c$，但对同一集合求移动门槛时保持集合不变。先删重复方向。有限集合为单点时 $R=J=1$，临界值为 $c$。下文所有期望均取标准高斯输入。

## 一、全范围的两条单向界

**密度换测度。** 记 $\Lambda(x)$ 为各方向给定其自身投影等于 $x$ 后获胜的条件概率之和。条件于 $a_i^\top g=x$ 时，胜出要求对所有 $j\ne i$ 有
$(a_j-\langle a_i,a_j\rangle a_i)^\top g\le(1-\langle a_i,a_j\rangle)x$。故 $\Lambda$ 非减，反向共线产生的单点取值可按右连续版本处理。按赢家分解密度得 $f_M(x)=\phi(x)\Lambda(x)$。令 $S_c$ 服从标准正态给定超过 $c$ 的分布，则

$$
R=\mathbb E\Lambda(S_c),\qquad J=\mathbb E\Lambda(c+Z),\qquad Z\sim N(0,1).
$$

因此 $R$ 随门槛非减。对 $s\ge c$，由正态风险率 $h=\phi/Q$ 递增有 $Q(s)/Q(c)\le 2Q(s-c)$。对 $s<c$，右端至少为一。对 $\Lambda$ 的增量积分得 **$R\le 2J$**。常数 2 可逼近，[反例第 4 节](EXAMPLES.md) 给出实现。

**分位数上界。** 记 $f(x)=F_M^{-1}(\Phi(x))$。它凸、非减且 1-Lipschitz，证明在文末。$f(x)\ge x$，$b(x)=f(x)-x$ 非增、非负且凸，$b(0)\le \mathbb E b(Z)=V$。在每个正 $s$，$\Lambda(s)>0$，因为条件噪声在零的邻域可使当前方向严格获胜。故 $q=f(c)$ 是唯一正临界值，$c\le q\le c+V$。由高斯平移与 Jensen，

$$
J=\mathbb E\exp(c b(c+Z))\ge\exp(c b(c)),\qquad
q\le c+\log J/c .
$$

这个方向全范围成立，即便 $R>J$ 也成立。

## 二、正偏差与可发散预算

设 $V<c$，$u=f^{-1}(c)\in[c-V,c]$。取 $f$ 在 $u$ 的支撑线 $c+\sigma(x-u)$，其中 $0\le\sigma\le1$。取期望及指数矩，分别有

$$
V\ge c-\sigma u,\qquad
\log J\ge (c^2-u^2)/2+(c\sigma-u)^2/2 .
$$

正态 Mills 界 $x<h(x)<x+1/x$ 对 $x>0$ 成立，由尾积分分部一次即得。故 $h(x)/x$ 递减。置 $D=(c\sigma-u)_+$，由 $R=Q(u)/Q(c)$ 得

$$
\log(R/J)\le\log(c/u)-D^2/2,\qquad R/J\le c/(c-V).
$$

又 $c(c-V)\le u^2+uD$，于是

$$
\log(R/J)\le-\tfrac12\log(1-V/c)+\frac1{8(c-V)^2}.
$$

这里使用 $\log(1+D/u)\le D/u$ 并对 $D$ 配方。若 $L\to\infty,\ V=o(c)$，正向相对误差至多 $(1/2+o(1))V/c$。[临界竞争例](EXAMPLES.md) 证明阶数可达，未证明系数 $1/2$ 最优。

**正向绝对差。** 当 $R\ge J,\ V\le c/2$，上式给 $D\le\sqrt{2\log(c/u)}\le2\sqrt{V/c}$，进而 $c^2-u^2\le L+uD\le L+2\sqrt L$。结合 $R\le(c/u)\exp((c^2-u^2)/2)$ 与 $1-J/R\le V/c$ 得

$$
(R-J)_+\le 2(L/c^2)\exp(L/2+\sqrt L).
$$

因此若 $L\le(4-\epsilon)\log c$，正向绝对差一致趋零。取 $u_{\rm ex}^2=(4+\epsilon/2)\log c$ 代入反例第 3 节，预算最终小于 $(4+\epsilon)\log c$，正向差却趋于无穷。常数 4 只判断首阶。

**相对误差与临界值。** 当 $-c\le Z\le0$ 时，凸性给 $c[b(c+Z)-b(c)]\le V|Z|$。$Z\ge0$ 时左端非正。若 $Z<-c$，则 $f(c+Z)\le f(0)\le V$。在这个区间积分得

$$
0\le\log J-c b(c)
\le\log\big[\mathbb E e^{V|Z|}+\tfrac12e^{cV-c^2/2}\big]
\le C(V+V^2)+e^{-c^2/4}\qquad(V\le c/4).
$$

最后一步用 $\mathbb E e^{V|Z|}=2e^{V^2/2}\Phi(V)$。又 $c-u=b(u)\ge b(c)$，故 $\log R\ge(c^2-u^2)/2\ge c b(c)-V^2/2$。因此 $V\to0$ 足以保证 $R/J\to1$，且 $V=o(\sqrt c)$ 足以保证 $c+\log J/c-q\to0$。作为对全部 $cV\le K(c)$ 的统一保证，两者分别要求 $K=o(c)$、$K=o(c^{3/2})$，必要性由反例第 2、3 节给出。若预算在某子列超过常数乘 $c^{3/2}$，取 $u_{\rm ex}^2$ 为该常数一半乘 $c^{3/2}$ 即可。此为最坏集合的必要性，不要求每个单独序列都如此。

## 三、小宽度的精细比较

先给所需的两个有限高斯计算。对有限向量组 $B=(b_i)$，写

$$
J_B(s)=\mathbb E\max_i\exp(s b_i^\top Y-s^2\|b_i\|^2/2),\qquad
W_B=\mathbb E\max_i b_i^\top Y .
$$

若每对距离都不缩小，$J_B(s)$ 不减。为核实此点，令 $X_i=s b_i^\top Y$，协方差 $C$，用
$F(x)=(\sum_i e^{p x_i})^{1/p}$ 逼近 $\max e^{x_i}$，$p>1$。沿两协方差的线性插值，求 $\mathbb E F(X-\operatorname{diag}(C)/2)$ 的导数。高斯分部积分给 $\frac12\sum_{ij}\dot C_{ij}\mathbb E F_{ij}-\frac12\sum_i\dot C_{ii}\mathbb E F_i$。因 $\sum_j F_{ij}=F_i$，这等于

$$
-\tfrac14\sum_{ij}(\dot C_{ii}+\dot C_{jj}-2\dot C_{ij})\mathbb E F_{ij}\ge0 .
$$

非对角 $F_{ij}=(1-p)F\,\pi_i\pi_j\le0$，$\pi_i=e^{px_i}/\sum_j e^{px_j}$。可用两独立向量的平方根权重混合实现插值，故奇异协方差不碍事。令 $p\to\infty$ 得结论。同法用 $p^{-1}\log\sum e^{p x_i}$ 且不扣方差，行和为零，得 $W_B$ 也按距离单调。

对原单位集，$W_A=V$，$J_A(c)=J$，有 $0\le(\log J_A)'(s)\le V$，$s>0$，零点取右导数。下界由距离单调性。上界所需的高斯矩计算如下。任意 $D$-Lipschitz 的有限线性式最大值 $U$ 满足

$$
\operatorname{Cov}(U,e^{sU})
=\int_0^1\mathbb E\langle\nabla U(Y),s e^{sU(Y_r)}\nabla U(Y_r)\rangle\,dr
\le sD^2\mathbb E e^{sU},
$$

其中 $Y_r=rY+\sqrt{1-r^2}Y'$，$Y'$ 为独立副本。对 $\mathbb E U(Y)e^{sU(Y_r)}$ 求导并对 $Y,Y'$ 分部即得，可先用光滑最大值再取极限。取 $U=M,D=1$ 得上界，特别 $\log J\le L$。一般情形积分得 $\mathbb E e^{s(U-\mathbb EU)}\le e^{s^2D^2/2}$。负 $s$ 可将上式用于 $-U$，同一推导适用。

**投影到锚点的垂直空间。** 令 $d_A=\operatorname{diam}(A)\le\sqrt{2\pi}V$，来自最远两项的平均最大值。以下取 $V$ 小到 $d_A\le1/2$。取锚 $a_0$，写 $a_i=\rho_i a_0+b_i$，$b_i\perp a_0$，$\rho_i\ge\rho=1-d_A^2/2>0$。$b_0=0$，$\|b_i\|\le d_A$。归一球面图 $b\mapsto(\sqrt{1-\|b\|^2},b)$ 在半径 $\sqrt{1-\rho^2}$ 的投影球中 Lipschitz 常数至多 $1/\rho$。于是

$$
J_A(c\rho)\le J_B(c)\le J_A(c),\qquad
0\le\log J-\log J_B(c)\le Ld_A^2/2.
$$

**关键是控制投影后赢家的偏移。** 在标准高斯 $Y$ 的分布上以 $\max_i e^{c b_i^\top Y-c^2\|b_i\|^2/2}/J_B(c)$ 作密度，记新期望为 $\mathbb E_*$。取最大指标 $i=i(Y)$，令 $U=b_i^\top(Y-cb_i)$。对任意 $s>0$ 有

$$
\mathbb E_*\exp(\pm sU-s^2\|b_i\|^2/2)
 \le J_B(c\pm s)/J_B(c)\le e^{sW_B}.
$$

第一步将同一赢家用于新参数再放宽为最大值。第二步用 $J_B$ 的偶性及 $\log J_B$ 在非负轴上的增量界。证明该界只需将上面的单位集计算扩至任意 $B$。取大半径 $T$，把 $b_i$ 提升成 $(b_i,\sqrt{T^2-\|b_i\|^2})$，等长情形直接由单位集缩放得到。整体减去末坐标 $T$，各点对距离不变，故 $J$ 和宽度都不变。令 $T\to\infty$，固定有限集合和两个参数时由支配收敛得所需的增量界。这一步先固定集合取极限，所得常数不含维数。又 $W_B\le V$。取 $s=1/V$，由 $d_A\le\sqrt{2\pi}V$ 得 $\mathbb E_* e^{\pm U/V}\le e^{1+\pi}$，所以 $\mathbb E_*U^2\le C V^2$。

给定 $Y$，锚点坐标为独立标准正态。用第 $i$ 项时所需锚点阈值为 $x=(c-b_i^\top Y)/\rho_i=c\rho_i-U/\rho_i$。若 $x\le c$，风险率积分给 $Q(x)/Q(c)\ge e^{(c^2-x^2)/2}$。若 $x>c$，直接用锚点保证比值至少为一。又

$$
(c^2-x^2)/2=c b_i^\top Y-c^2\|b_i\|^2/2-U^2/(2\rho_i^2).
$$

积分和 Jensen 给 $R\ge J_B(c)\mathbb E_*\exp(-U^2/(2\rho_i^2))\ge J_B(c)e^{-CV^2}$。合并上界，对于 $c\ge1$ 和充分小的 $V$ 得

$$
-C(1+L)V^2\le \log(R/J)\le 2V/c .
$$

**推论。** $L\le K$ 时 $J\le e^K$，故 $|R-J|\le C_K c^{-2}$。更一般地，当 $0<V$ 充分小，

$$
(J-R)_+\le C e^L (1+L)L^2/c^2 .
$$

于是 $L\le(2-\epsilon)\log c$ 下负向绝对差一致趋零。反例第 2 节说明首阶常数 2 不能增大。负向次项还差一个 $L$ 因子，未证临界窗的充分条件。

令 $D_q=c(q-c)$。由第一节分位数上界 $0\le D_q\le\log J\le L$。因 $R(q,A)\ge R(c,A)$，有

$$
\log R(c,A)\le\log[Q(c)/Q(q)]
\le D_q+(D_q^2/2+D_q)/c^2 .
$$

故 $0\le \log J-D_q\le C((1+L)L^2+L)/c^2$，证明 $O_K(c^{-3})$ 的临界值余项。同预算两阶均有 [两点尖锐例](EXAMPLES.md)。

## 四、何时没有尾比代价

若 $L\to0$ 且 $V>0$，所有方向减去锚点后距离不变，方向长度至多 $d_A$。由 Jensen 得 $L-c^2d_A^2/2\le\log J\le L$，故 $J-1\sim L$。上节对数误差是 $O((1+L)V^2+V/c)=o(L)$，所以 $R-1\sim L$。允许单点时仍有 $R\to1$。

反之若 $R\to1$，由最远两点的精确式 $R\ge 2\Phi(cd_A/2)$ 得 $cd_A\to0$。反向共线时也满足此不等式。于是可用投影比较，哪怕 $L$ 很大。对投影集合直接用 Jensen 得 $\log J_B(c)\ge cW_B-c^2d_A^2/2$。由于锚点方向的系数只在 $[\rho,1]$，有 $0\le V-W_B\le(1-\rho)/\sqrt{2\pi}$。故 $\log R\ge L-o(1)$，推出 $L\to0$。

在压缩集合中不能改用可见宽度。取两个方向的可见投影为 $e,\ (1-c^{-2})e$，补足非负末坐标到单位长度。此时 $cW=1/(c\sqrt{2\pi})$，但 $cd_A=\sqrt2$，$L=1/\sqrt\pi$，$R\to2\Phi(1/\sqrt2)>1$。

## 附证　分位数凸性

给出所需高斯凸集凹性的一个自足证明。令 $x=(t,y)$，$k_N(x)=N(t-\max_i a_i^\top y)$ 为凹 Lipschitz 函数，$N>0$ 固定。令

$$
u(s,x)=\Phi^{-1}\mathbb E\Phi(k_N(t,y+\sqrt s\,Z_d)),\qquad 0\le s\le1.
$$

$Z_d$ 为标准高斯向量。对 $h\ge0$，$p\mapsto\Phi(\Phi^{-1}(p)+h)$ 的导数为 $e^{-h\Phi^{-1}(p)-h^2/2}$，故其凹。Jensen 保持 $k_N$ 的 Lipschitz 常数，互换两点即可得双边界。于是 $|u|\le C_N(1+|x|)$，常数在本段可依赖集合和维数。对 $s>0$，沿 $y$ 光滑，热方程给

$$
2\partial_su=\Delta_y u-u|\nabla_yu|^2 .
$$

记 $\mathcal D=u(s,(x+x')/2)-(u(s,x)+u(s,x'))/2$，加屏障 $b=\epsilon e^{Ks}(1+|x|^2+|x'|^2)$。初时 $\mathcal D+b>0$，无穷远由线性增长知一致正。若有首次零点，则在该点 $s>0$，$\mathcal D=-b$，两端的 $y$ 梯度与中点梯度差分别至多 $4\epsilon e^{Ks}|y|,4\epsilon e^{Ks}|y'|$。令 $\mathscr L=2\partial_s-\sum_j(\partial_{y_j}+\partial_{y'_j})^2$。同步平移使中点的二阶项也正好是其 Laplacian。故在零点

$$
\mathscr L\mathcal D=-\mathcal D|\nabla_y u(s,(x+x')/2)|^2+O_N(b)\ge-C_N' b,
\qquad
\mathscr L b\ge(2K-4d)b .
$$

这里误差由上述梯度差乘统一梯度界及线性增长界控制。取 $2K>4d+C_N'$ 与首次零点处 $\mathscr L(\mathcal D+b)\le0$ 矛盾。令 $\epsilon\downarrow0$ 得中点凹性，连续性给凹性。只在 $y$ 方向取导，无须对 $t$ 光滑。

取 $s=1,y=0$，再令 $N\to\infty$，由有限最大值无原子，得到 $H(t)=\Phi^{-1}F_M(t)$ 在 $0<F_M(t)<1$ 的区间凹。该区间上严格递增，因为连续函数 $g\mapsto M(g)$ 的值域为区间，任一非空开原像具有正高斯概率。由 $Q(t)\le\Pr(M>t)\le |A|Q(t)$ 得 $H(t)/t\to1$，此步对每个有限集合单独进行。因此每一割线斜率至少为一，反函数 $f$ 凸且 1-Lipschitz。本文没有把单个集合的远尾收敛速率用作一致界。
