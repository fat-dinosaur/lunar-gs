# R103　从半轴整函数反向构造可用的解析滤波器

接 [PRODUCT](PRODUCT.md) 的 $A,D,c_n,\Pi,E,\mathcal F,J$。本页把半轴极值逼近到 [GLOBAL](GLOBAL.md) 可处理的滤波器上，但允许零频有一个额外的平方根奇性。下页单独处理其对全实轴误差的影响。以下用 $H_0$ 表示 [TRANSFER](TRANSFER.md) 的显式有理函数，$f_0=U_{H_0}$。本页不调用 R102 的局部界。

**命题。** 给定任意 $f\in\mathcal F$，$1/25\le J(f)<0.49$，以及任意 $\varepsilon>0$，存在实对称解析函数 H（域为 $\operatorname{Re}s>0$），具有以下性质。

1. $H(s)=H_0(s)+B(s)/\sqrt s$，B 在右半平面有界、连续至虚轴，$t\mapsto B(it)$ 在每个紧段为 $C^6$。平方根取主支。这里 B 仅为辅助函数，不指带宽。
2. 有实数 $\gamma$ 满足 $|\gamma-J(f)|<\varepsilon$，且
\[
 \begin{split}
 H(s)&=1+\gamma/s+o(s^{-1})\qquad(s\to+\infty,\ s\text{ 实}),\\
 H(it)&=1-i\gamma/t-0.756/t^2+O(t^{-3})\qquad(t\to+\infty).
 \end{split}\tag{30}
\]
第二式的余项在第 j 阶 t 导数下为 $O_j(t^{-3-j})$，$0\le j\le6$。特别对充分大 t，$|H(it)|\le1-0.5/t^2$。
3. [TRANSFER](TRANSFER.md) 的积分 $U_H(c)$ 对全部实数 c 成立，且每个固定紧集上 $\sup|U_H|<1$。

## 1　固定参考场和半轴增长界

按 [AIRY](AIRY.md) 的 Fourier 约定，直接合并正负 t 得
\[
 \widehat f_0(t)=\sqrt\pi\,(it)^{1/2}H_0(it)e^{-it^3/3}.
\]
该等式可先截断后按温和分布取极限，实空间积分的尾由单调一阶导估计在任一紧集上一致趋零。去掉三次相位后，$(it)^{1/2}$ 的反变换是 $u_+^{-1/2}/\sqrt\pi$ 的分布导数，这由带 $e^{-\delta u}$ 的 Laplace 积分令 $\delta\downarrow0$ 得到。有理函数 $H_0$ 的反变换为零点质量加四个正半轴指数核的组合。因此 $f_0\in\mathcal F$，$H_{f_0}(s)=H_0(s)$ 对正实 s 成立，$J(f_0)=1/25$。此外 [TRANSFER](TRANSFER.md) 给出每个紧段上的严格余量。

以下整函数均使用 [PRODUCT 式 (18)](PRODUCT.md) 型界
\[
 |g(z)|\le C(1+|z|)^m\exp[-(2/3)\operatorname{Re}(-z)^{3/2}]. \tag{31}
\]
$f,f_0$ 已有此界。$\Pi$ 亦满足，因在 $|\arg z|\ge\pi/6$ 用 (21)，在其余扇形用 (22) 及两个旋转因子的 (21) 即得。由 Cauchy 估计，取半径 $(1+|x|)^{-1/2}$ 的圆，实轴导数有
\[
 |g^{(l)}(x)|\le C_l(1+|x|)^{m+l/2}
                   \exp[-(2/3)(-x)_+^{3/2}].
 \tag{32}
\]
原因是该圆上指数实部变化有界。对 $\Pi$ 在正实轴还有精确表示
\[
 \Pi(c)=2D c^{-1/2}\sin(2c^{3/2}/3)\,
          \exp(2\operatorname{Re} E(c e^{i\pi/3})),\qquad c>0 .
 \tag{33}
\]
指数因子等于 $1+O(c^{-1})$，余项每求一阶导多一个 $c^{-1}$，由 (20) 及闭扇形的 Cauchy 估计成立。

## 2　有理加权和可消极点

称实整函数 g 的系数为 $\gamma_g$，若
\[
 \sqrt r\,\bigl(2e^{2r^{3/2}/3}g(-r)-1\bigr)\to\gamma_g
 \qquad(r\to+\infty).
 \tag{34}
\]
由 [PRODUCT 式 (28)](PRODUCT.md)，$f,f_0$ 的系数分别为 $J(f),1/25$。先把 f 与 $f_0$ 作任意小的正凸混合，即 $g=(1-\delta)f+\delta f_0$，$\delta>0$ 足够小。则 g 具备 (31)、(34)，其系数任意接近 $J(f)$，且每一实点上 $|g|<1$。

若 g 已有这三条性质，且 $|\gamma_g|<1/2$，定义
\[
 a_M=\frac{g(-M)-f_0(-M)}{\Pi(-M)},\quad
 v_M=f_0+a_M\Pi,\qquad
 \widetilde g(z)=\frac{M g(z)+z v_M(z)}{M+z}.
 \tag{35}
\]
取 $M>0$。$\Pi(-M)>0$，分子在 $-M$ 为零，故 $\widetilde g$ 整且仍有 (31)，常数可依赖 M。由 (21) 与 (34)，
\[
 2D a_M\to\gamma_g-1/25,\qquad
 \gamma_{\widetilde g}=1/25+2D a_M .
 \tag{36}
\]
第二式因固定 M 后 $\widetilde g-v_M=M(g-v_M)/(M+z)$ 在负实无穷远不影响 (34)。

**限幅核验。** 对 $c\to+\infty$ 写 $\phi(c)=2c^{3/2}/3$。由 [TRANSFER](TRANSFER.md) 的右尾驻相余项及
$H_0(it)=1-0.04i/t-0.756/t^2+O(t^{-3})$，
\[
 f_0(c)=\operatorname{Re}\left[
 e^{i\phi(c)}(1-0.04 i/\sqrt c-0.756/c)\right]+O(c^{-3/2}).
\]
相位常数来自 $e^{3\pi i/4}e^{-i\pi/4}=i$，再取虚部。由 (33)，$v_M$ 具有同一展开，只将 $0.04$ 换为 $\gamma_{\widetilde g}$。当 M 足够大使 $|\gamma_{\widetilde g}|\le1/2$，上述余项对 M 一致，主振幅模为
$1-(0.756-\gamma_{\widetilde g}^2/2)/c+O(c^{-2})$。所以对充分大且与 M 无关的 $c_0$，在 $c\ge c_0$ 有 $|v_M(c)|\le1-0.5/c$。正实轴 (35) 是凸组合，故在此段 $|\widetilde g|<1$。在任一固定紧段 $\widetilde g\to g$ 一致。

负实轴令 $c=-r$。若 $r\le M/2$ 或 $r\ge2M$，$M/|M-r|\le2$，由 (31) 对 g、$v_M$ 的统一指数尾界可知所有充分大 r 满足 $|\widetilde g(-r)|<1/2$。当 $M/2<r<2M$，利用 $g(-M)=v_M(-M)$，由 (32) 得
\[
 |\widetilde g(-r)-v_M(-r)|
 \le M\sup_{M/2\le u\le2M}|g'(-u)-v_M'(-u)|\to0 .
\]
结合紧段收敛可知一次变换保留逐点严格限幅。

现在取固定但充分大的整数 N。依次作 N 次 (35)，每步先固定此前各 M，再取新的 M。由 (36) 可让所有系数留在 $(-1/2,1/2)$，且最后的系数 $\gamma$ 与 $J(f)$ 的距离小于 $\varepsilon$。记最终整函数为 $g_*$，$G=g_*-f_0$。在 $c\ge1$ 有
\[
 G(c)=P_N(c)(g(c)-f_0(c))+Q_N(c)\Pi(c),\qquad
 P_N(c)=\prod_{j=1}^N\frac{M_j}{M_j+c}.
 \tag{37}
\]
这里 g 指最初的凸混合，$Q_N$ 为实有理函数，$Q_N(c)=a_{M_N}+O(c^{-1})$，无非负实极点，其余项的各阶导数有对应衰减。这由 (35) 递推得到。取 N 大于初始 $g,f_0$ 在 (31) 中的 m 加 50。由 (32)，(37) 第一项乘 $c\le1$ 时为零、$c\ge2$ 时为 1 的光滑截断后，连同其乘 $c^j$（$0\le j\le6$）的各零至 30 阶导数均绝对可积。负半轴的 G 由 (32) 连同任意固定阶导数指数衰减。截断只用于分项计算，(35) 已消去所有负实极点。

## 3　Fourier 驻相和六阶导数

记 $a_*=a_{M_N}$。由 (33)、(37)，除去上述绝对可积导数的部分后，G 在 $c\ge1$ 是
\[
 b_+(c)e^{i\phi(c)}+b_-(c)e^{-i\phi(c)},\quad
 b_-=\overline{b_+},\qquad
 b_+(c)=-iD a_* c^{-1/2}+O(c^{-3/2}) .
\]
光滑截断并入振幅，余项每求一阶导再乘 $c^{-1}$。其 Fourier 积分在 t 的每个紧段是光滑函数。可用光滑二进分片在 $c\asymp V$ 上分部积分，$V$ 足够大时缩放相位导数模至少为常数乘 $V^{3/2}$，任意固定次数 t 导数只损 V 的幂。故整个 $\widehat G$ 在紧段有至少六阶连续导数。

对 $t\to+\infty$ 有
\[
 \frac{e^{it^3/3}}{\sqrt{\pi it}}\,\widehat G(t)
 = 2 b_+(t^2)+O(t^{-4})
 =-\frac{2iD a_*}{t}+O(t^{-3}), \tag{38}
\]
两处余项在第 j 阶 t 导数下均多衰减 $t^{-j}$，$0\le j\le6$。以下给出细节。

* 绝对可积导数的部分及其前六阶 Fourier 导数均为 $O(t^{-30})$，足以覆盖外部相位导数至多 $O(t^{12})$ 的损失。
* 对两支作 dyadic 分片。除正号支 $c/t^2$ 在 1 的固定小邻域外，$c\asymp V$ 的缩放相位导数模至少为常数乘 $tV+V^{3/2}$，因 $\phi'=\sqrt c$。更高阶导数同阶或更小。切去驻点用光滑函数，过渡区仍有上述下界。反复分部积分可得 $O(t^{-l})$ 对任意固定 l 成立，含有限阶 t 导数，因每次导数只损 V 及 t 的固定幂，求和时 $V\gtrsim1$。
* 驻点段置 $c=t^2 y$，相位（含外部相位）为 $t^3\Psi(y)$，$\Psi=2y^{3/2}/3-y+1/3$。有 $\Psi(1)=\Psi'(1)=0,\ \Psi''(1)=1/2$。振幅 $t b_+(t^2 y)$ 及其任意固定阶 y 导数、$(t\partial_t)^j$ 导数在该紧段一致有界。用带符号平方根 $v=\operatorname{sgn}(y-1)\sqrt{2\Psi(y)}$ 化为二次相位，Jacobian 在 1 为 $\sqrt2$。取 Fourier 变换做高斯积分，主因子给 $2 b_+(t^2)$，剩余乘子为 $e^{-i\zeta^2/(2t^3)}-1$。它以及任意固定次 $t\partial_t$ 作用后的模均由 $C_j t^{-3}(1+|\zeta|)^{2j+2}$ 控制，乘振幅的快速衰减变换可积。主尺度为 $t^{-1}$，故余项及其这些导数均为 $O(t^{-4})$，等价于所述逐阶导数界。

## 4　右半平面的解析性与全域有界

对 $\operatorname{Re}s>0$ 定义
\[
 B(s)=\frac{e^{-s^3/3}}{\sqrt\pi}\int_\mathbb R e^{-sc}G(c)\,dc,
 \qquad H(s)=H_0(s)+\frac{B(s)}{\sqrt s}.
 \tag{39}
\]
积分绝对收敛，且在虚轴有连续边界值
$B(it)=e^{it^3/3}\widehat G(t)/\sqrt\pi$。边界极限可按上节紧段二进积分论证，因为 $e^{-ac}$ 在 $c\asymp V>0$ 的缩放导数对 $a\ge0$ 一致有界。故 (38) 已给出 (30) 第二行及导数，特别 $B(it)$ 在虚轴有界。

仅有虚轴界不足以控制开半平面。为给出必要的增长控制，写 $s=a+it$，$a>0$。把 (39) 的路径从负无穷到 $t^2$ 换为
\[
 z=-(u+it)^2,\qquad +\infty>u\ge0,
\]
从 $t^2$ 至正无穷仍走实轴。在无穷远的连接弧上，对固定 s，(31) 的负实方向衰减压过线性指数。因 G 整，形变成立。抛物线路径上取主支，(31) 的指数与 Laplace 权恰好满足
\[
 \operatorname{Re}\left(-s^3/3-sz-\tfrac23(-z)^{3/2}\right)
      =-(2u+a)(u-a)^2/3.
\]
所以这部分至多为 $1+|s|$ 的某固定幂。确实在 $u\le2a+1$ 上直接估计，余段由三次衰减控制。

实轴余段有 $|e^{-s^3/3-sc}|=e^{-a^3/3-a(c-t^2)}\le1$。直到 $c=4(1+t^2)$ 直接估计。再向右，(37) 的第一项可绝对积分。两振荡项用 $|\pm\sqrt c-t|\ge\sqrt c/2$，在二进片上分部积分，因 $c-t^2\gtrsim c$，权的缩放导数对 a 一致有界。首片若硬切，单调一阶导界仍给 $O(c^{-1})$ 的片界。总计仍至多多项式增长。因此对充分大的固定整数 l 与任意 $\delta>0$，$B(s)/(1+\delta s)^l$ 沿右半圆弧一致趋零。由最大模原理再令 $\delta\downarrow0$，$B$ 在右半平面有界。

对正实 $s\to\infty$，$g_*$ 满足 (34) 且系数为 $\gamma$，$f_0$ 满足同式且系数为 $1/25$。对二者之差使用 [PRODUCT 式 (28) 后的 Laplace 集中计算](PRODUCT.md)，得 $\sqrt s\,B(s)\to\gamma-1/25$，即 (30) 第一行。最后由 (39) 的边界值
\[
 \sqrt\pi\,(it)^{1/2}H(it)e^{-it^3/3}=\widehat f_0(t)+\widehat G(t).
\]
取反变换得 $U_H=g_*$。对每个固定 c 紧段，零处被积式有界，无穷远用 (30) 及单调一阶导估计使振荡尾一致趋零，因此等式逐点成立。由 (35) 的逐点严格限幅及连续性得到第 3 条。
