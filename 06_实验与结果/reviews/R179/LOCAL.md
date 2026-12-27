# 局部定理与两次缩放

## 问题与结论

记 $\phi,\Phi,Q=1-\Phi$ 为标准正态密度、分布函数及右尾。任意有限非空单位向量集 $A\subset\mathbb R^d$ 和标准高斯向量 $g$ 给出

$$
M=\max_{a\in A}a^\top g,\quad V=E M,\quad v=cV,\quad
R=\frac{P(M>c)}{Q(c)},\quad
J(t)=E\exp(tM-t^2/2)\quad(t\ge0).
$$

$J(t)$ 对应 [R178 题面](../R178/PLAN.md) 的 $J(tA)$。若将 Wills 积分写作 $\int_{\mathbb R^d}\exp(-\pi\,\mathrm{dist}(x,K)^2)\,dx$，则这里取 $K=tA/\sqrt{2\pi}$，由变量替换直接核对。全篇用有限集合本身，不取凸包。重复向量可先去重。

对 $c>0$，存在唯一 $q=q(c,A)\ge c$ 使 $P(M>q)=Q(c)$。确实，有限个连续边缘使最大值无原子，任意正开区间 $(l,r)$ 都由某个样本点方向上长度在该区间的向量及其小邻域命中，故正半轴尾严格下降。又 $M\ge a_0^\top g$。定义

$$
H_c=\frac{\phi(c)}{cQ(c)}.
$$

以下常数不含维数或基数。$O_K$ 表示对每个固定 $0<K<\infty$，存在仅依赖 $K$ 的 $C_K,c_K$ 使界对所有 $c\ge c_K$ 和 $0\le v\le K$ 同时成立。

**定理 1。** 在 $v\le K$ 上有

$$
\boxed{\quad R=1+H_c(J(c)-1)+O_K(v^3/c^2),\qquad
q=c+\frac{\log J(c)}c+O_K(v^3/c^3).\quad} \tag{1}
$$

在 $c\ge1$ 上另有绝对常数 $b_0>0$ 使 $R-1\ge b_0\min(v,1)$。所以对任意变化的集合、维数和基数，沿 $c\to\infty$，

$$
R\to1\quad\Longleftrightarrow\quad v\to0,\qquad
R-1=v\big(1+O(v+c^{-2})\big)\quad(0\le v\le1).
\tag{2}
$$

写成相对等价时沿 $v>0$ 的项取极限。$V=0$ 时集合只有一个不同向量，$R=J=1,\ q=c$。全程不要求集合嵌套。原问题的 $O_K(c^{-2})$、$O_K(c^{-3})$ 由 (1) 推出。更准确地，$R-J(c)=(J(c)-1)c^{-2}+O_K(v/c^4+v^3/c^2)$。这是小 $v$ 的估计，固定非小 $v$ 时余项仍可能是二阶。[锐性例](SHARPNESS.md) 将两类情况分开。

## 1. 必要性与隐藏坐标

取 $D=\mathrm{diam}(A)$。任意两点最大值的均值为其距离除以 $\sqrt{2\pi}$，因为 $\max(X,Y)=(X+Y+|X-Y|)/2$。故 $D\le\sqrt{2\pi}V$。

以下使用一个无维数矩界。若 $f$ 是 $L$-Lipschitz 的有限仿射最大值，$X,Y$ 为独立标准高斯，则

$$
E e^{s(f(X)-Ef(X))}\le E e^{s(f(X)-f(Y))}
\le \exp(\pi^2s^2L^2/8).
\tag{3}
$$

第一步是 Jensen。第二步将差写作沿 $X_\theta=X\cos\theta+Y\sin\theta$ 的导数负积分，区间为 $[0,\pi/2]$，对归一积分再用 Jensen。几乎处处 $X_\theta$ 与 $X'_\theta$ 独立且均为标准高斯，条件导数为方差至多 $L^2$ 的中心正态。等价地可先平滑再取极限。由此 $\mathrm{Var} f(X)\le\pi^2L^2/4$。

若 $cD\ge1/10$，取最远两点。设 $0<D<2$，在第一点投影等于 $t>c$ 时，第二点不超过第一点的条件概率是 $\Phi(tD/\sqrt{4-D^2})$。按胜者求和即知 $R\ge2\Phi(1/20)>1$。$D=2$ 时这两点给出尾比 2。

若 $0<cD<1/10$，取任意 $a_0\in A$，写

$$
g=Z a_0+Y,\quad a_i=\rho_i a_0+u_i,\quad
b_i=1-\rho_i=\tfrac12\|a_i-a_0\|^2,\quad U=\max_i u_i^\top Y .
$$

$Y$ 为正交补上的标准高斯，独立于 $Z$。集合包含锚点，故 $U\ge0$。由 Jensen 和逐点上界有

$$
EU\le V=E\max_i(u_i^\top Y-b_i Z)
\le EU+\frac{D^2}{2\sqrt{2\pi}}.
$$

于是 $EU\ge(1-D/2)V$，由 (3) 得 $EU^2\le C V^2$。Cauchy 不等式给 $P(U\ge V/2)\ge b_1>0$。所有 $\rho_i>0$，条件尾为 $Q(c-T)$，其中 $T=\max_i (u_i^\top Y-cb_i)/\rho_i\ge0$。在上述事件上 $T\ge V/2-cD^2/2\ge V/4$。在 $[c-\min(V/4,1/c),c]$ 上密度至少为 $\phi(c)$，又 $\phi(c)/Q(c)\ge c$，故 $R-1\ge b_1\min(cV/4,1)$。这已证明 (2) 所需的全局下界，与固定集合极限无关。

**压缩坐标。** 只用 [R168 给出的定义](../R168/main.tex#L69-L73) 和 [宽度记号](../R168/main.tex#L142-L149)。若 $a_i=(\ell_i,r_i)$，$W=E\max_i\ell_i^\top g$ 且 $b=\max r_i-\min r_i$，分别对两部分条件 Jensen，再将最大值分开，得到

$$
\max(W,b/\sqrt{2\pi})\le V\le W+b/\sqrt{2\pi}.
$$

故充分必要条件是 $cW\to0$ **并且** $cb\to0$。取二维 $u_1=(1,0)$、$u_2=(\cos(1/c),\sin(1/c))$，仅第一维可见。此处 $cW\to0$，但 $cV\to 1/\sqrt{2\pi}$。由下文平移公式及两点计算，尾比趋于 $2\Phi(1/2)>1$。若所有 $r_i\ge r_*>0$，由平方差得 $b\le \mathrm{diam}(\{\ell_i\})/r_*\le\sqrt{2\pi}W/r_*$，这是仅凭 $cW\to0$ 就足够的一种情形。

## 2. 将两个概率问题化为同一个一元函数

固定 $c$，在 $v\le K$ 时取 $c$ 充分大，使 $\rho_i\ge1/2$。仍取上述分解，定义

$$
p_i=\frac{cu_i}{\rho_i},\quad s_i=\frac{c^2 b_i}{\rho_i}
=c^2\left(\sqrt{1+\|p_i\|^2/c^2}-1\right),\qquad
L(x,Y)=\max_i(p_i^\top Y-s_i x).
$$

记 $P_0=\max_i\|p_i\|\le 2\sqrt{2\pi}v$，$S_0=\max_i s_i\le P_0^2/2$。由上式求梯度，$|s_i-s_j|\le P_0\|p_i-p_j\|$。又 $L\ge0$，$L_0=L(0,Y)\le2cU$，故 $EL_0\le2v$。令

$$
F(x)=E_Y\int_0^{L(x,Y)}\exp(xr-r^2/(2c^2))\,dr .
$$

给定 $Y$，$M>cx$ 等价于 $Z>cx-L(x,Y)/c$。将条件正态尾减去 $Q(cx)$，精确得到

$$
P(M>cx)-Q(cx)=\frac{\phi(cx)}{c}F(x),\qquad
R-1=H_c F(1),\qquad J(c)-1=E F(1+Z/c).
\tag{4}
$$

最后一个等式用 $M\ge a_0^\top g$ 和 Tonelli 对两指数之差积分。具体地，尾差乘 $c\exp(ct-c^2/2)$ 后在 $t\in\mathbb R$ 上积分，密度平移为 $\phi(t-c)$。等式需要全轴，不能在 $t=0$ 截断。以下只控制 $F$ 的二阶差，不对随维数变化的胜者作形式 Taylor 展开。

## 3. 无维数的二阶控制

对任意固定 $j\ge0$ 及 $y\ge0$，(3) 和 Cauchy 不等式给

$$
E L_0^j e^{y L_0}\le C_j v^j \exp(Cyv+C y^2 v^2).
\tag{5}
$$

这里先对 $L_0/v$ 用 (3) 控制固定阶矩，$v=0$ 已单列。用 $L_\beta=\beta^{-1}\log\sum_i\exp(\beta(p_i^\top Y-s_i x))$ 平滑，只在本节以 $l=L_\beta$ 代替 $L$，记对应积分为 $F_\beta$。对每个有限问题先取 $\beta$ 足够大使 $\log|A|/\beta\le v$。有

$$
0\le l\le L_0+v+S_0 x_-,\quad |l_x|\le S_0,\quad
\|\nabla_Y l\|\le P_0,\quad Y^\top\nabla_Y l\le L_0 ,
$$

其中 $x_\pm=\max(\pm x,0)$。记指数归一化权重为 $\pi_i$。两个二阶导数为加权方差，用两份独立指标写方差得

$$
0\le l_{xx}=\beta\mathrm{Var}_{\pi}(s_i)
\le P_0^2\beta\,\mathrm{tr}\,\mathrm{Cov}_{\pi}(p_i)=P_0^2\Delta_Y l.
\tag{6}
$$

记 $w(x,r)=e^{xr-r^2/(2c^2)}$。高斯分部积分消除带 $\beta$ 的 Hessian，

$$
E\,w(x,l)\Delta_Y l
=E\,w(x,l)\big[Y^\top\nabla_Y l-(x-l/c^2)\|\nabla_Y l\|^2\big]
\le E\,w(x,l)\big[L_0+(|x|+l/c^2)P_0^2\big].
\tag{7}
$$

对每个固定有限问题，平滑后微分及分部积分合法，尾部由高斯乘线性指数控制。直接求导得

$$
\begin{aligned}
F_\beta'(x)&=E\left[\int_0^l r w(x,r)\,dr+w(x,l) l_x\right],\\
F_\beta''(x)&=E\left[\int_0^l r^2 w(x,r)\,dr
+w(x,l)\{2l l_x+(x-l/c^2)l_x^2+l_{xx}\}\right].
\end{aligned}
$$

对 $0\le r\le l$ 有 $w(x,r)\le e^{x_+(L_0+v)}$。结合 (5)–(7)，积分项由 $l^3$ 控制，边界项依次由 $2lS_0$、$(|x|+l/c^2)S_0^2$ 以及 (7) 的右端乘 $P_0^2$ 控制。因此对全实轴有

$$
|F_\beta''(x)|\le C_K v^3 (1+|x|^3)\exp(C_K(x_++x_+^2)),\qquad
\sup_{1\le x\le2}|F_\beta'(x)|\le C_K v^2 .
\tag{8}
$$

没有随 $\beta$、点数或维数增长的因子。对 $1+Z/c$ 作积分余项的一阶 Taylor 展开，线性项均值为零。沿线段 $|x|\le1+|Z|/c$，取 $c_K$ 足够大即可将 (8) 乘 $Z^2$ 后统一可积。令 $\beta\to\infty$，用 $F_\beta(x)\le E[(L_0+v+S_0x_-)e^{x_+(L_0+v)}]$ 及 (5) 支配。故

$$
|EF(1+Z/c)-F(1)|\le C_K v^3/c^2,\qquad
|F(x)-F(1)|\le C_K v^2|x-1|\quad(1\le x\le2).
\tag{9}
$$

平滑参数可依赖该次有限阵列，极限后的常数完全不依赖阵列。这一步同时处理大量平局附近的换点效应。

## 4. 临界值反演与小宽度

由 $cQ(c)/\phi(c)=\int_0^\infty e^{-r-r^2/(2c^2)}\,dr$ 得 $H_c=1+c^{-2}+O(c^{-4})$，误差由指数函数的一次展开及四次矩控制。(4)、(9) 已给出 (1) 的尾比式。另有

$$
J(c)=\int\max_i\phi_d(z-ca_i)\,dz
=E\exp\max_i\{c(a_i-a_0)^\top g-c^2\|a_i-a_0\|^2/2\},
$$

由共同平移换元而得。故 $J(c)\ge e^{v-\pi v^2}$。上界可用 (3) 对 $\max_i c(a_i-a_0)^\top g$ 得到 $J(c)\le e^{v+C v^2}$。这给出 $J(c)=1+v+O_K(v^2)$，结合全局下界即得 (2)。

反演时保留尾差。写 $h=c(q-c)\ge0$。利用 (4) 在 $x=q/c$ 处的值以及 $Q(c)-Q(q)$ 的积分，得到

$$
F(1+h/c^2)=\int_0^h\exp\left(h-r+\frac{h^2-r^2}{2c^2}\right)dr .
\tag{10}
$$

右边至少为 $e^h-1$。由 (5) 有 $\sup_{1\le x\le2}F(x)\le C_K v$。将 $h$ 暂取为 $(C_K+1)v$ 比较两边，左边较小，等价于试探尾概率小于 $Q(c)$，所以真根为 $O_K(v)$。此时 (10) 右边与 $e^h-1$ 之差为 $O_K(h^3/c^2)$，左边由 (9) 与 $J(c)-1$ 相差 $O_K((v^2 h+v^3)/c^2)$。故 $|e^h-J(c)|\le C_K v^3/c^2$。两者均至少为一，取对数即得 (1)。

此反演让一、二次小宽度项自动抵消。仅将两个各带 $O_K(c^{-2})$ 误差的对数相减不会给出这一抵消。
