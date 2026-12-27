# R153 · 退化乘积与变量网格

以下逐段对应 `c7d05a9` 的 [mesh.tex](../R151/mesh.tex)。$\ell=r^3$，$L=\pi/2$。所有大常数可依赖固定的 $C_0$ 和构造参数，不依赖平移、评价点、$R,t$。核验目标是势差绝对有界。仅得相对误差或 $O(\log r)$ 不够。

## 第 2–28 行 · 连续抵消

$\Re\operatorname{sech}(x+iy)$ 和 $|\Im\tanh(x+iy)|$ 分母同为 $\cosh^2 x-\sin^2 y$，分子分别为 $\cos y\cosh x$ 和 $\cos y|\sin y|$。相减消因子后得到第 10 行。以 $0<y<L$ 为例，
$$
 \partial_y g_y(x)=-\frac{\sin y\cosh x}{\sinh^2x+\sin^2 y},\qquad
 g'_0(s)=-\operatorname{csch}s .
$$
第一式积分为 $-\pi$，再用 $g_L=0$ 和单调收敛。第二个卷积用 $\partial_vg_0(x-v)=\operatorname{csch}(x-v)$，在 $v=x$ 挖洞后以 $\tanh v-\tanh x$ 分部积分，洞边项为 $O(\epsilon|\log\epsilon|)$。余项为
$(\tanh x-\tanh v)/\sinh(x-v)=\operatorname{sech}x\operatorname{sech}v$，积分为 $\pi\operatorname{sech}x$。因此 $d_*\ell\operatorname{sech}x+g_0*\rho_0=D\ell$，未漏 $\pi$ 或半宽因子。

## 第 29–55 行 · 零质量与三分之一尺度

由 $d_*=\kappa+O(r^{-2})$ 得
$$
 \rho_0(v)=\frac{\ell(\alpha-d_*)}{\pi}
         +\frac{\ell d_*}{\pi}\tanh^2 v,\qquad
 |\ell(\alpha-d_*)|\lesssim r .
$$
中心 $|v|\lesssim1/r$ 内二次项至多与 $r$ 同阶，而 $r$ 乘该宽度有界。可从偶截断函数减去支撑在 $1<|s|<2$ 的两个对称光滑小峰以实现零积分。先固定形状与 $M$，再取 $T$ 充分大，最后要求 $r\gg T$。在 $|v|\ge T/r$，$\ell\tanh^2 v\gtrsim T^2 r$，足以吸收负瓣及常数项并保留二次项的固定比例。其内直接用 $b=1$。故 $\rho\asymp r+\ell\tanh^2v=1/h(v)$。

置 $a=T/r$，$p=g_0*(Mr\,b(\cdot/a))$，则
$$
 p(x)=MT\int b(s)g_0(x-as)\,ds,\qquad
 p'(x)=Mr\int b'(s)g_0(x-as)\,ds .
$$
第二式把导数放在光滑密度上。$|x|\le4a$ 时两个积分均可先减去常数 $\log(1/a)$，余核为 $\log(2/|x/a-s|)+O(a^2)$，在 $[-2,2]$ 上的绝对积分对 $|x/a|\le4$ 一致有界。$|x|>4a$ 时第一式减 $g_0(x)$ 后用 $|g_0'|\le1/|\cdot|$ 得 $O(a/|x|)$，导数直接界为 $O(1/|x|)$。因而 $p=O(1),p'=O(r)$。反查若 $\int b\ne0$，则 $p(0)=MT(\int b)\log r+O(1)$，在 $x=1$ 却只有 $O(1)$。仅加正地板会改变估计，不能以重定乘积常数消掉两处的差。

## 第 57–80 行 · 乘积及边界读法

$\sup\rho\lesssim\ell$ 给固定 $R$ 时 $|v_j|\gtrsim |j|/\ell$（大指标）。取适当实符号后，裸乘积各尾因子与 1 之差在紧集上为 $O_K(e^{-|v_j|})$。裸乘积可局部延至任一有限边界点，在 $\Im u=\pm L$ 各因子模为 1。实节点互异且简单。

**完整 $J$ 在 $\pm iL$ 没有连续边界值。** 在 $u=iL+w$，$\operatorname{sech}u=-i/w+O(w)$。从条带内取 $w=-ix$ 和 $w=x-ix^2$，$x\downarrow0$，实部分别趋 $+\infty$ 和 1。裸乘积的模均趋 1，因此 $|J|$ 的两极限分别为 0 和 $e^{-d_*\ell}>0$。共轭给另一个点。第 64–66 行若只指无穷双曲正切乘积则成立。应显式限定裸乘积。这两点在原坐标对应无穷远，谱移线用增长界，留数围道完全在开条带内。

## 第 83–120 行 · 二阶求积

令 $X=q^{-1}$，$s=q(v)$。$|v|\le1$ 时置 $y=r|v|$，则
$$
 |s|\asymp y+y^3,\quad \rho(v)\asymp r(1+y^2),\quad
 |\rho'(v)|\lesssim r^2(1+y).
$$
故 $|\rho'|/\rho^2\lesssim (1+|s|)^{-1}$。$|v|\ge1$ 时 $|s|\asymp\ell |v|$，$|\rho'|/\rho^2\lesssim e^{-2|v|}/\ell$，同样足够。于是
$$
 X'(s)\asymp [r\min((1+|s|)^{2/3},r^2)]^{-1},
 \qquad |X''|/X'\lesssim(1+|s|)^{-1}.
$$

设 $a=q(x),s_j=j+\theta,m=|s_j-a|\ge3$。对格内 $s$，以 $s$ 到 $a$ 间 $X'$ 的下界估计距离。截顶函数 $\min(z^{2/3},r^2)$ 在较大自变量与较小自变量上的比不超过原幂之比。由 $1+|a|\le1+|s_j|+m$，
$$
 \frac{X'(s)}{|X(s)-x|}
 \lesssim \frac1m\left(1+\frac{m}{1+|s_j|}\right)^{2/3}
 \lesssim U_j=\frac1m+\frac1{(1+|s_j|)^{2/3}m^{1/3}}.
$$
$g'_0=-\operatorname{csch}$，$g''_0=\operatorname{csch}\operatorname{coth}$，所以复合函数二阶导数的绝对值被 $C(U_j^2+U_j/(1+|s_j|))$ 控制。单位中点格消去一次项。关键是
$$
 \sum_{m\ge3} U_j^2\le 2\sum_{m\ge3}m^{-2}
                      +2\sum_j(1+|s_j|)^{-4/3}=O(1),
$$
这里求和按 $j$，每一单位距离壳至多有常数个节点。另一项配 $\sum_j(1+|s_j|)^{-2}$ 用 Cauchy–Schwarz 即可。此处一致于 $a$，包括跨中心、跨饱和区的格。

$m<3$ 的格只有常数个。$|X(s)-x|\asymp h(x)|s-a|$，故每格积分为 $\log(1/h(x))+O(1)$。除最近点外，点值也有该估计。最近点可任意大，但只用其下界 $\log(1/h(x))-O(1)$ 就得到 $|J(x)|\lesssim e^{-D\ell}$。在节点删除该点时，余势恰为 $D\ell-\log(1/h(x))+O(1)$，乘回被删因子的导数 $1/2$，得 $|J'(v_j)|\asymp e^{-D\ell}/h(v_j)$。任意实点的双侧势误差有界并不成立，原稿并未要求。

## 第 122–141 行 · 局部导数及移动

令 $H=h(v)$。有 $|h'|=2r|\tanh v|\operatorname{sech}^2v/(1+r^2\tanh^2 v)^2\le1$。$|x-v|\le cH$ 时，$h\asymp H$，选 $c,c'$ 足够小后删去 $v$ 的节点集在 $|y-x|<c'H$ 内为空。该段连续主值积分减去 $\rho(x)$ 常数项，余量至多 $C H^{-2}\cdot H=O(1/H)$。余段以节点计数与密度积分的区间差 $O(1)$ 做分部求和。导核两段的总变差及端值均为 $O(1/H)$。最后加回外因子与连续势导数，余 $O(r)\le O(1/H)$。删因子后还需算 $\partial_x\log|\tanh((x-v)/2)/(x-v)|=\operatorname{csch}(x-v)-1/(x-v)$，它是 $O(H)$。

令位移上限 $\epsilon_R=C e^{4\ell}/R$。所有新点在计数坐标满足
$$
 |q(\widetilde v_j)-s_j|\le C'\ell\epsilon_R=o(1).
$$
因此相邻计数距为 $1+o(1)$，区间计数差仍有界，删点导数证明不变。求积始终在**原计数格**上做。在新评价点取 $a=q(x)$，近格除原最近指标外均有 $|a-q(\widetilde v_j)|\ge1/2-o(1)$。当 $x=\widetilde v_j$ 时该指标恰为唯一原最近指标。远格的移动路径距 $x$ 至少 $c/\ell$，单项变化 $O(\ell\epsilon_R)$。全体移动节点 $O(\ell^2)$ 个，故总变化 $O(\ell^3 e^{4\ell}/R)=o(1)$。这同时覆盖删点导数、移动后的主权和实轴单侧界。
