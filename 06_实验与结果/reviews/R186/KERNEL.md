# 共同分量和一维核

采用 [R181](../R181/README.md) 记号。设有限单位向量族有表示

$$
a_i=\tau e_0+r v_i,\quad v_i\perp e_0,\quad \|v_i\|=1,\quad
b=cr,\quad \tau=\sqrt{1-r^2}.
$$

$H=\max_i v_i^\top g$，则 $M=\tau Z+rH$，$Z$ 是独立标准正态，$L=cV=b\mathbb EH$。以下 $0<b=o(c)$。本页允许任意内层几何，包含多级候选。这个表示带有半径限制，不能把 $b^2$ 擅自换成 $L$。

## 一、两种测度

按 [R181 条件胜率](../R181/BOUNDS.md#L5)，$H$ 密度为 $\phi(x)\Lambda(x)$，$\Lambda$ 非减。令 $\nu=d\Lambda$，在 $-\infty$ 补上 $\Lambda(-\infty)$ 的质量，记 $Q=1-\Phi$。于是 $Q(x)d\nu(x)$ 是概率，且 $\int\phi(x)d\nu(x)=\mathbb E H$。取 $S_c$ 为给定超过 $c$ 的标准正态，$Z'$ 独立标准正态，定义 $W=c(S_c-c)$。则

$$
J=\int Q(x-b)d\nu(x),\qquad
R-J=\int D_b(x)d\nu(x),
$$

$$
D_b(x)=\Pr(rS_c+\tau Z'>x)-Q(x-b)
      =\mathbb E\Phi\left(\frac{b-x+bW/c^2}{\tau}\right)-\Phi(b-x).
$$

第一式将指数矩移位，第二式把 $H$ 的密度代入尾概率，反过来条件于 $\tau Z+rZ_1>c$ 后 $Z_1$ 的分布就是 $rS_c+\tau Z'$。在 $-\infty$ 取 $D_b=0$。风险率 $h=\phi/Q$ 满足 $h(y)>y$，故 $W$ 的右尾至多 $e^{-w}$，$\mathbb EW=1+O(c^{-2})$ 由 Mills 展开给出。

## 二、正贡献只来自一次交叉以前

令 $Y=rS_c+\tau Z'$。密度 $f_Y(t)=\phi(t)Q((c-rt)/\tau)/Q(c)$。相对于 $N(b,1)$ 的对数密度比是

$$
\log Q((c-rt)/\tau)-\log Q(c)-bt+b^2/2 .
$$

因 $h'>0$ 严格凹，且两端趋于负无穷。归一化强制正值集合为非空有界区间。因此密度差依次为负、正、负，尾差 $D_b$ 从正到负恰交叉一次。

对 $y=b(x-b)$，当 $b\to\infty,\ b=o(c)$，在任意固定有界 $y$ 区间上有

$$
D_b(b+y/b)=\frac{b\phi(0)}{c^2}(1-y/2+o(1)).
$$

这是因为 $\Phi$ 的参数从 $-y/b$ 增加了
$w=b[W-y/(1+\tau)]/(\tau c^2)$，二次误差至多常数乘 $\mathbb E w^2$。因此交叉点为 $b+(2+o(1))/b$。此式中 $1$ 来自过线后的平均超量，不能删去。全实轴另有

$$
|D_b(x)|\le C b(1+|y|)/c^2,\qquad
|D_b(x)|\le C(b+b^2)/c^2 .
$$

前者用 $\Phi$ 的 Lipschitz 界。后者先去掉 $W$，再用 $\sup_z |z|\phi(z)<\infty$ 控制尺度变化。

**小参数的一致性。** 任意固定 $B>0$，$0<b\le B$ 时最终在 $x\ge b+4/b$ 有 $D_b(x)<0$。为核实 $b\downarrow0$ 时的非紧端点，取 $z=x-b\in[0,4/b]$。对任意实 $w$ 有

$$
|\Phi(-z+w)-\Phi(-z)-w\phi(z)|
 \le C\phi(z)e^{zw_+}(z w^2+|w|^3).
$$

沿积分段用 $|e^{zs-s^2/2}-1|\le e^{zw_+}(z|s|+s^2/2)$ 即得。代入上面的 $w$，此处 $0\le y\le4$，指数矩由 $W$ 的尾界一致控制。得到

$$
D_b(x)=\phi(z)\frac{b}{\tau c^2}
\{1-y/(1+\tau)+O_B(c^{-2})\}.
$$

在 $y=4$ 已为负，再用一次交叉。对 $0\le z\le4/b$，$\phi(z)/Q(b+z)\le C_B(1+z)$，在 $z<0$ 时 $Q(b+z)\ge Q(B)$。因此 $\sup_x(D_b(x))_+/Q(x)=O_B(c^{-2})$。这并不要求内层点数有界。

## 三、半径给定时的上界

设 $b\to\infty,\ b=o(c)$。由 $Q(x)d\nu(x)$ 是概率，

$$
(R-J)_+\le\sup_x\frac{(D_b(x))_+}{Q(x)}
\le (e/2+o(1))\frac{b^2 e^{b^2/2}}{c^2}.
$$

事实上只需 $y\le3$。当 $x\ge0$ 时，归一化后的比值至多 $C(1+|y|)\exp((x^2-b^2)/2)$，对 $y<0$ 指数至多 $y/2$。$x<0$ 时用全实轴第二界。故只需有界 $y$，Mills 公式给极限轮廓 $(1-y/2)_+e^y$，最大值 $e/2$ 在 $y=1$ 取得。未证明这个上界常数可达。

改用概率 $Q(x-b)d\nu(x)/J$ 则得尖锐的相对界

$$
(R/J-1)_+\le (C_*+o(1))\,b^2/c^2,\qquad
C_*=\max_{a\ge0}\frac{a\phi(a)}{2\Phi(a)} .
$$

确实，以 $a=b-x$ 表示，在 $a\ge0$ 上，$W$ 只付 $O(b/c^2)$，关于 $r^2$ 一致展开 $\Phi(a/\sqrt{1-r^2})$，二阶导数由有界高斯多项式控制。分母至少 $1/2$。在 $a<0$ 的正贡献区间，$a\ge-3/b$，前述紧段展开足够。最优 $a$ 是 $1-a^2=a\phi(a)/\Phi(a)$ 在 $(0,1)$ 内的唯一根，因为 $(1-a^2)\Phi(a)-a\phi(a)$ 的导数为 $-2a\Phi(a)$。取 [R181 的竞争族](../R181/EXAMPLES.md#L62)，$b=u+a$，即给等号的渐近实现，此时 $b^2/L\to1$。

## 四、能换成预算的情形

若 $K\to\infty$，$K=O(\log c)$，在 $L\le K$ 外另要求存在上述表示且 $b^2\le K+C_0$，其中 $C_0$ 固定，则全类正偏差为 $O_{C_0}(K e^{K/2}/c^2)$。在 $C_0\ge0$ 时，[正交构造](ORTHOGONAL.md) 的 $b^2=K+o(1)$ 可通过将目标 $b$ 略下调同时满足两项不等式，所以尺度可达。由此该类的绝对误差临界窗在 $4\log c-2\log\log c+O(1)$。相对系数 $C_*$ 在 $b^2\le(1+o(1))L$ 的增长族中最优。若同时要求 $b^2\le K$，也可在竞争族直接取 $b=\sqrt K,\ u=b-a$，此时 $L<K$ 且 $L/K\to1$。

一般集合不能由 $L\le K$ 推出这个半径条件。例如取三个位于二维同一单位圆、角度为 $0,h,2h$ 的不同点。仿射包是整个平面，故任意共同分量分解的最小半径为一，即便 $h$ 极小。半径界与不限制几何的预算定理必须分开。
