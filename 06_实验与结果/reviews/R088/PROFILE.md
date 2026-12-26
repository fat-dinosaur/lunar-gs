# R088 · 窗边矩与微分权使用两种不同的高斯权

[第一版无条件定理](UNIFORM.md) 的 $B,h,b,q,s,\omega$ 沿用。记
$$
r_j(x)=\sin x\,T_j(-s(x)),\qquad
P_R(x)=\sum_{j<R}c_jr_j(x),\qquad
A_R=\|P_R\|_{\mathcal A}.
$$
这里 $c_j$ 是 $x/\sin x$ 对 $T_j(-s)$ 的系数。[R073](../R073/README.md) 给出
$$
c_j=q^j\sqrt{\pi/(hj)}(1+O_B(j^{-1})),\qquad
A_R=\log R+\kappa_B+\frac{1-2h+3h^2}{4hR}+O_B(R^{-2}).
\tag{1}
$$
记任意实正弦多项式的第 n 项系数为 $[p]_n$，超阶补零。按交替符号改写为
$$
b_{j,n}=(-1)^{n-1}[r_j]_n,\qquad
a_{R,n}=(-1)^{n-1}[P_R]_n=\sum_{j<R}c_j b_{j,n}.
$$
逐个 $b_{j,n}$ 不必非负。但合并后的 $a_{R,n}\ge0$，见 [R073 第一节](../R073/README.md) 或 [E023-N](../../../01_基础知识/bandlimited_noise/THEOREM.md)。简要说明如下。$y=\pi-x$，$-s=\cos y+(b^{-2}-1)(1+\cos y)$。展开 $\sin y T_j(-s)$，Taylor 正阶项有非负正弦系数，因为切比雪夫导数为非负切比雪夫组合，最后一次求导乘 $\sin y$ 化为非负正弦组合，$1+\cos y$ 保持该性质。零阶项合并依赖 $c_j>c_{j+2}$（$j\ge1$）和 $2c_0>c_2$，均由正积分表示成立。

## 一　两个极限密度

定义 $c_*=\sqrt{h/\pi}$，
$$
p(x)=2hx e^{-hx^2},\qquad f(x)=2e^{-hx^2}/x,\qquad x>0.
$$
$p$ 是概率密度，f 在零端不积。下列两个收敛均按格点绝对和理解，
$$
\sum_{n\ge1}\left|\sqrt j\,q^j b_{j,n}
-\frac{c_*}{\sqrt j}p(n/\sqrt j)\right|\longrightarrow0,\tag{2}
$$
$$
\sum_{n\ge u\sqrt R}\left|a_{R,n}
-\frac1{\sqrt R}f(n/\sqrt R)\right|\longrightarrow0
\quad\text{对每个固定 }u>0 .
\tag{3}
$$

证明 (2)。正弦系数积分为
$$
b_{j,n}=\frac2\pi\int_0^\pi
 \sin y\,T_j((1-b^2+\cos y)/b^2)\sin(ny)\,dy.
$$
写 $g(y)=\operatorname{arcosh}((1-b^2+\cos y)/b^2)$ 在零点附近取实值，则
$g(y)=-\log q-y^2/(4h)+O_B(y^4)$。在 $y=t/\sqrt j$ 下，$j q^j b_{j,n}$ 的振幅（未乘 $\sin(nt/\sqrt j)$）在 $L^1(0,\infty)$ 收敛到 $\pi^{-1}t e^{-t^2/(4h)}$。这由固定小邻域的高斯控制和余段的指数衰减给出。故对一切 n 一致有
$$
j q^j b_{j,n}=c_* p(n/\sqrt j)+o(1),
$$
因为 $\pi^{-1}\int_0^\infty t e^{-t^2/(4h)}\sin(xt)dt=c_*p(x)$。先求和到 $M\sqrt j$，余项用 [UNIFORM](UNIFORM.md) 的导数估计及 Parseval，
$$
\sum_{n>M\sqrt j}|b_{j,n}|
 \le C (M\sqrt j)^{-1/2}\|r_j'\|_2
 \le C_B q^{-j}j^{-1/2}M^{-1/2}.
\tag{4}
$$
再令 $M\to\infty$，即得 (2)。

证明 (3)。对 $j\le\eta R$、$n\ge u\sqrt R$，同一尾估计给
$$
\sum_{1\le j\le\eta R} c_j \sum_{n\ge u\sqrt R}|b_{j,n}|
 \le C_B(u\sqrt R)^{-1/2}\sum_{j\le\eta R}j^{-3/4}
 \le C_B u^{-1/2}\eta^{1/4}.
$$
零阶项终将不在区间内。对 $\eta R\le j<R$，由 (1)、(2) 可用 $j^{-3/2}p(n/\sqrt j)$ 代替 $c_j b_{j,n}$，绝对和误差 $o(1)$，因为 $\sum_{j\ge\eta R}^{R-1}j^{-1}=O_\eta(1)$。在 $u\le n/\sqrt R\le M$ 上按 $j/R$ 作 Riemann 和，$(M,\infty)$ 上仍有 $O_B(M^{-1/2})$ 的统一尾界。最后令 $\eta\downarrow0$，极限为
$$
\int_0^1 s^{-3/2}p(x/\sqrt s)\,ds=2e^{-hx^2}/x .
$$
由非负性在 $[u,\infty)$ 上可用单调收敛，得 (3)。特别地，若数据只在 $\sqrt R$ 尺度的尾段改符号，付出的微分权正由 f 的尾积分给出。

## 二　从任意样本到负下标矩

设实奇场的目标值为
$$
g(n)=(-1)^{n-1} R q^R d_{R,n},\quad 1\le n\le R,\qquad
\sup_{R,n}|d_{R,n}|<\infty.
$$
这些是实际目标，未要求 $d_{R,n}$ 非负。记
$$
m_R=\frac1{\sqrt R}\sum_{n=1}^R p(n/\sqrt R)d_{R,n}.
\tag{5}
$$
对 $k<R$，样本唯一决定
$$
u_k=S_{\sin x\,T_k(s)}(g)
=(-1)^k R q^R\sum_n b_{k,n}d_{R,n}.
$$
取 $m_R\to m$ 的子列。则对固定整数 $j\ge1$，
$$
\frac{(-1)^R u_{R-j}}{\sqrt R}\longrightarrow c_*m(-q)^j .
\tag{6}
$$
确实，(2) 用于 $k=R-j$，把 $p(n/\sqrt k)/\sqrt k$ 改成 $p(n/\sqrt R)/\sqrt R$ 的绝对和误差趋零。另有对 $1\le j\le R$ 一致的
$$
 |u_{R-j}|/\sqrt R\le C q^j\sqrt{R/(R-j+1)}
 \le C q^j\sqrt{1+j}.
\tag{7}
$$
第一步用 [UNIFORM](UNIFORM.md) 的单基成本估计。由此，窗内低阶矩在极限中只给出一个标量 m，且相对第 R 项有几何尾。这也使[载波构造](CARRIER.md)中可以把所有低阶矩的剩余误差一次补齐。
