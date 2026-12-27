# R187 · 最大负偏差能否精确到常数

2026-12-27。承接 [R181](../R181/README.md)。两条独立归约都把负偏差的多余 L 去掉。一条用宽度控制随机子集，另一条用带偏置的指数极大值和面通量。以下主控证明尝试进一步钉住常数。此稿在独立核验前保存，尚未确认先例。符号沿用 [R178](../R178/PLAN.md)。

## 预期结论

全部有限单位向量族，一律允许维数和点数任意增长。$L=cV$。目标为

1. $c\ge1$ 时 $(J-R)_+\le C e^L V^2$，绝对常数。
2. $V\to0,L\to\infty$ 时上界常数可取 $1/2+o(1)$，由 R181 的正交小扰动实现。故临界预算 $K=2\log c-2\log\log c+s$ 内最大负差趋于 $2e^s$。任意预算下绝对误差一致趋零当且仅当 $e^K K^2/c^2\to0$，正偏差沿用 R181。

## 随机子集引理与截断

设 $m=E a_{\arg\max a_i\cdot G}$，$F_z=\{i:(a_i-m)\cdot z\ge r\}$，$\kappa=Q(1)/2$，$\lambda=\kappa r/V$。将对 $G$ 的宽度输入换成 $G+\lambda z$ 并减去 $m$ 对应的公共线性项，增加量 $D(z)$ 非负（沿用原赢家），对独立 $Z$ 平均至多 $\lambda^2 V/2$。故好事件 $D(Z)\le\lambda r/2$ 的补集概率至多 $\kappa$。若子集 $H\subset F_Z$ 非空，好事件上 $W(A_H)\le V-\lambda r/2$。

任意子集 I 和相对原距离伸长至多 $1+\delta$ 的向量组 $b_i$，以 $i$ 在 $\max\exp(c b_j\cdot Y-c^2|b_j|^2/2)$ 获胜时对应的期望权重为 $\mu_i$，不归一。对 $H=I\cap F_Z$，有 $\sum_H\mu_i\le J(c B_H)\le\exp(c(1+\delta)W(A_H))$。好事件且入选对任一 $|a_i-m|\ge r$ 概率至少 $\kappa$。故

$$
\sum_{|a_i-m|\ge r}\mu_i\le \kappa^{-1} \exp[(1+\delta)L-\kappa cr^2/(2V)] .
$$

只处理小 V、$L\ge1$，其他范围沿用 R181。取 $r_0^2=(8/\kappa)(V/c)\log(1/V)$，截断到 $|a_i-m|\le r_0$，损失至多 $C e^L V^4$，R 只会减小。若为空已证。

## 选取切平面的中心

在所留点的凸包中选 y，令 $v=y/|y|$，$\rho_i=\langle a_i,v\rangle$，$b_i=a_i/\rho_i-v$，$x_i=c b_i$。点距只放大且放大倍数至多 $1+O(r_0^2)$（小球图），$\delta L=o(1)$。于是 $J_I\le J(x)$，$w=W(x)\le L+o(1)$。以 $\mu_i/J(x)$ 为权，取 y 为 $a_i$ 按 $\mu_i/\rho_i$ 重新加权的均值的不动点。Brouwer 适用，因不同点在切平面上仍不同，几乎处处无并列。故 $E_*x_i=0$。这里星号指按指数赢家加权后归一。始终有 $|x_i|=O(L)$。

令 $\Delta=w-\log J(x)$。上面的尾引理给 $e^{-L}J(x) E_*|c(a_i-m)|^p\le C_p L^{p/2}$。要传给 $x_i$，可取两个独立赢家比较成对距离，再用 $E_* x_i=0$。于是 $e^{-L}J(x) E_*|x_i|^p\le C'_p L^{p/2}$。若 $e^{-L}J(x)\to0$，用 8 阶矩和 Cauchy 可把加权四阶矩改成 $o(L^2)$。

## 为什么接近上界时赢家向量不能太大

对任意有限向量组 x，令 $H(y)=\max_i(x_i\cdot y-|x_i|^2/2)$，$d\nu=e^H d\gamma/J(x)$。用 [Cordero-Erausquin 2017，预印本式 (20)](https://arxiv.org/pdf/1504.06147#page=10) 的 Brenier 映射 $Y=T(G)$，$D=T(G)-G$。源与目标全空间、密度连续严格正、二阶矩有限。代入熵公式得

$$
\Delta=E[\max_j x_j\cdot G-x_i\cdot G]+E|D-x_i|^2/2+
 E\operatorname{tr}(DT-I-\log DT),
$$

其中 $i$ 为 Y 的赢家。三项非负。故 $E\|DT-I\|_{HS}\le C(\sqrt{\Delta}+\Delta)$，按特征值在 2 附近拆分。用独立高斯副本旋转、积分梯度的向量值 $L^1$ Poincaré，$E|D-ED|\le(\pi/2)E\|DT-I\|_{HS}$，平滑紧支撑逼近即可推广到上述高斯加权 Sobolev 类。因此 $E_*|x_i|\le C(\sqrt{\Delta}+\Delta)$。若 $e^{-L}J(x)$ 有正下界，则 $\Delta=O(1)$，故 $|x_i|/\sqrt L\to0$ 于概率，高阶矩界再给 $E_* |x_i|^4=o(L^2)$。

## 完成常数

令 $U=x_i\cdot(Y-x_i)$。改用同一个赢家比较 $(1\pm t)x$ 的 Wills 泛函，可得
$E_*\exp(\pm tU-t^2|x_i|^2/2)\le\exp(tw)$，$0<t\le1$。取 $t=1/L$ 及 $|x_i|\le C L$ 得 $U/L$ 各阶矩一致有界。若 $e^{-L}J(x)$ 不趋零，取有正下界的子列，再取 $t=L^{-1/2}$，限制 $|x_i|^2\le L$，则 $P_*(|U|>(1+\epsilon)L)\to0$。于是 $e^{-L}J(x) E_*U^2\le(1+o(1))L^2$。

写 $d_i=1/\rho_i-1,\ z=c/\rho_i-b_i\cdot Y=c-[U+c^2d_i(1+d_i)]/c$ 为用该候选过线所需的轴向值。因 Y 是切平面坐标，独立轴向变量标准正态。Mills 给
$$
\log\frac{Q(z)}{Q(c)}
\ge H(Y)+c^2d_i^2/2-\frac{(U+c^2d_i(1+d_i))^2}{2c^2}-\frac{|U|}{c^2}.
$$
$0\le c^2d_i(1+d_i)\le |x_i|^2$。用 $e^{-s}\ge1-s$ 积分。四阶矩和 $U^2$ 先给绝对常数 C。精细估计中，加权四阶矩为 $o(L^2)$，交叉项由 Cauchy 得到同阶，余下的唯一首项至多 $e^L L^2/(2c^2)$。
