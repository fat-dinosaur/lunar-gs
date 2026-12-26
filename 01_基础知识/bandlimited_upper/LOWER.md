# 有限正弦构造匹配指数率，及离散差分的例外

[主结论](README.md) · [指数率上界](RATE.md)

固定 $0<B<\pi$，$0<t<1/2$ 和单位 v，比较 $\pm tv$。取整数方窗 $\|n\|_\infty\le R$。本页所有下界都用同一个连续辐射场。记
$$
L=\sin^2(B/2),\quad Q(x)=\frac{1-\sqrt{1-x}}{1+\sqrt{1-x}},\quad
q=Q(L)=\tan^2(B/4).
$$

## 一　有限个带正负号的频率

取 $|v_j|=\|v\|_\infty$ 的一条轴，记 $\delta=t|v_j|$。只沿此轴变化，频率在闭盘中。令
$$
N=R+2,\quad
\theta_k=\pi k/N,\quad
u_k=L(1+\cos\theta_k)/2,\quad \xi(u)=2\arcsin\sqrt u ,
$$
$$
\mathcal D[\phi]=\frac1{2N}\sum_{k=0}^{2N-1}(-1)^k\phi(u_k).
$$

这个带符号平均消去次数小于 N 的所有多项式。对任意整数 $l\ge0$，
$$
\mathcal D[u^l]=
(L/4)^l\sum_{s\in\mathbb Z}\binom{2l}{l-(2s+1)N}\ge0 ,
$$
越界二项式系数取 0。这由 $u^l=L^l\cos^{2l}(\theta/2)$ 和等距指数和直接得到。若 $0<s<1$，展开几何级数或用 Poisson 核可得
$$
\mathcal D\!\left[\frac{u}{1-su}\right]
=\frac{2Q(sL)^N}{s\sqrt{1-sL}\,[1-Q(sL)^{2N}]}
\ \ge Q(sL)^N .
\tag{1}
$$

一维核频响 $H(\xi)=e^{-9\xi^2/32}\sin(\xi/2)/(\xi/2)$ 在 $[0,B]$ 上正且递减。取 $a=\delta H(B)/2$，构造

$$
f(x)=\tfrac12+a\mathcal D\!\left[
\frac{u\sin(\xi(u)x_j)}{\sin(\delta \xi(u))H(\xi(u))}
\right].
$$

零频项取零。因为 $\sin(\delta \xi)\ge 2\delta \xi/\pi$ 且 $u=\sin^2(\xi/2)\le \xi/2$，相对半亮幅度至多 $\pi/8$。真实光学场 F 正好去掉 H 分母。次帧两种位移在格点 n 的差，除去常数和方向符号后是
$\mathcal D[u\cos(n_j\xi(u))]$。
由于 $\cos(n_j\xi)=T_{|n_j|}(1-2u)$，该多项式次数至多 $R+1<N$。故两世界严格同像。构造只用至多 $2(R+2)$ 项正弦。它不要求把连续梯度也作为观测。

## 二　真实方向导数的定量下界

在中心点
$$
|\partial_v F(0)|=a|v_j|
\left|\mathcal D\!\left[\frac{u\xi(u)}{\sin(\delta\xi(u))}\right]\right|.
$$

如[上界](RATE.md)所述，$x/\sin x$ 的幂级数系数非负。仅保留 $1+x^2/6$ 即可，因 $\mathcal D$ 对非负幂系数级数非负。用
$$
(\arcsin\sqrt u)^2
=\sum_{l\ge1}\frac{4^l}{2l^2\binom{2l}l}u^l
$$
（对 $(\arcsin x)^2$ 代入 $(1-x^2)y''-xy'=2$ 比较系数得到），每个系数至少 $1/(2l^2)$。令 $s=1-1/N$，由 $x^2e^{-x}\le1$ 得 $l^{-2}\ge s^l/N^2$。常数乘 u 被消去，依 (1) 有

$$
\boxed{|\partial_v F(0)|\ \ge\
\frac{|v_j|\delta^2 H(B)}{6N^2} Q((1-1/N)L)^N .}
$$

以 R 次方根取极限，下界趋于 q，恰好匹配[上界](RATE.md)。对第二帧的方向导数上确界，交换两帧并将各自的场平移到其原次帧坐标即可。若要求两世界的辐射确实不相同，可先保留少量幅度余量，再对其中一个场加非零的带内三角多项式，使其在两帧所需有限个光学节点上取零。这可通过使用多于方程数的不同带内余弦得到，按上确界缩放即可，原场一侧的下界保留。

## 三　中心差分的完整方向区分

定义 $D^c_kF(n)=(F(n+e_k)-F(n-e_k))/2$。只讨论**普通各轴单位步长中心差分的投影** $v\cdot D^c F$。

**坐标轴或正方形对角线。** 一维与平面坐标轴显然是沿 v 的真实导数的线段平均。平面 $v=(1,\pm1)/\sqrt2$ 时，把四项两两配对。以正对角为例，$F(e_1)-F(-e_2)$ 和 $F(e_2)-F(-e_1)$ 都是沿 v 的长度 $\sqrt2$ 的线段积分，相加再除以 $2\sqrt2$。负对角由反射得到。故[上界](RATE.md)对固定的这一小块实坐标给同样的指数率。

下面证同一组下界正弦对差分也没有指数损失。中心投影的模为
$a|v_j|\,|\mathcal D[u\sin\xi/\sin(\delta\xi)]|$。
令 $\beta=2\delta\in(0,1)$，
$$
P(u)=\frac{\sin(\beta\arcsin\sqrt u)}{\beta\sqrt u}
=\sum_{l\ge0} b_lu^l,\qquad
b_0=1,\quad \frac{b_{l+1}}{b_l}=
\frac{(2l+1)^2-\beta^2}{(2l+2)(2l+3)} .
$$

递推由 $(1-x^2)y''-xy'+\beta^2 y=0$ 得到。比值严格递增且小于 1。写
$1-\sqrt{1-u}=\sum_{l\ge1} r_l u^l$，
$1-\sqrt{1-u}/P(u)=\sum_{l\ge1} c_l u^l$。
于是 $Pc=P-1+\sum r_l u^l$，这里 c 表示整个级数。$c_1>0$。假定之前的 c 系数非负，则对 $l\ge2$，

$$
\begin{aligned}
c_l
&= b_l+r_l-\sum_{j=1}^{l-1} b_{l-j}c_j\\
&\ge b_l+r_l-\frac{b_{l-1}}{b_{l-2}}(b_{l-1}+r_{l-1})\\
&\ge r_{l-1}\left[\frac{2l-3}{2l}
-\frac{(2l-3)^2}{(2l-2)(2l-1)}\right]
\ \ge\ \frac1{32l^4}.
\end{aligned}
$$

最后用 $r_k=\binom{2k}k/[(2k-1)4^k]\ge1/(4k^2)$。该递推还给 $c_l\le b_l+r_l$，故在 $[0,L]$ 绝对收敛。由
$\sin\xi/\sin(\delta\xi)=\sqrt{1-u}/(\delta P(u))$
和 $x^4e^{-x}<5$，仿照 (1) 得

$$
|v\cdot D^c F(0)|\ \ge\
\frac{a|v_j|}{160\delta N^4}\,Q((1-1/N)L)^N .
$$

于是上述特殊方向的离散投影指数率也是 q。这个证明同时排除了下界构造的第一帧恰为常数的可能性。

**其余斜方向。** 设 $v_1v_2(v_1^2-v_2^2)\ne0$。取
$f(x)=1/2+(1/2)\sin(s(v_2x_1-v_1x_2))$，$0<s<B$。它沿 v 完全不变，任意窗中任意正负位移均同像。中心差分投影除去严格正的光学频响及幅度后为
$$
v_1\sin(sv_2)-v_2\sin(sv_1)
=\tfrac16s^3v_1v_2(v_1^2-v_2^2)+O(s^5).
$$
取一个足够小的固定 s 即得非零常量。因此此投影一般没有随窗增长趋零的上界。真实方向导数仍为零。只要只取这个投影就不能用带限条件消除普通差分的方向偏差。

## 四　噪声项不能任意压低

沿 v 取单频 $Bv$，记 $H_v=\prod_j H(Bv_j)$。可取光学场
$F=G=1/2+\alpha\sin(Bv\cdot x)$，
$\alpha=\min(H_v/2,\varepsilon/\sin(Bt))$。其辐射合法，第二帧两种解释取中点为共同观测，所需误差逐点至多 $\varepsilon$，第一帧无噪。故无论窗口多大，

$$
|\partial_vF(0)|=B\alpha\ge\min(BH_v/2,\varepsilon/t).
$$

与[稳定上界](STABILITY.md)合看，对固定 B、小噪声及足够大窗，$\varepsilon/t$ 的尺度不可消去。若 $\varepsilon_R^{1/R}\to\lambda\in[0,1]$，把本式与无噪构造取较大，结合[上界](RATE.md)的多项式因子即得最坏真实方向导数的 R 次方根趋于 $\max(q,\lambda)$。
