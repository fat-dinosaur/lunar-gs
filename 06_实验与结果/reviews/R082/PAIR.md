# 双帧推广与亮度饱和

记号按 [FILTER](FILTER.md) 和 [R071](../R071/README.md)。维数 $p=1,2$，闭球带宽 $0<B<\pi$，$K$ 为标准差 $3/4$ 格高斯与轴对齐单位箱的卷积。物面 $0\le f\le1$，光学场 $K*f$。两个候选世界的光学场 F、G 可不同。令 $|v|_2=1,\ 0<t\le1/2,\ w=\|v\|_1$。窗内同时要求
$$
|F(\nu)-G(\nu)|\le2\epsilon,\qquad
|F(\nu+tv)-G(\nu-tv)|\le2\epsilon
\quad(\|\nu\|_\infty\le R,\ \nu\in\mathbb Z^p).
$$
这是每世界、每帧、每样本误差模不超过 $\epsilon$ 时存在相同读数的充要条件。$M_R(\epsilon)$ 是这些约束下 $|\partial_v F(0)|$ 的上确界。定义不带观测约束的光学上限
$$
D_*(v)=\sup_{f}|\partial_v(K*f)(0)|.
$$
$D_*$ 与一维微分恢复半径 $D_R$ 是不同的量。

## 一　全参数夹界

令 $r=2\epsilon/t$。存在只依赖 B 的常数，对全部 $\epsilon\ge0$、方向、步长及窗宽有
$$
\boxed{\min(D_*,r)\le M_R(\epsilon)
\le\min\{D_*,\ r+\epsilon w V+C_B(q^R+\epsilon)\}.}
\tag{1}
$$
特别地，$r\ge D_*$ 时精确饱和。这里给的是充分条件，未证明这是最早饱和的位置。任给固定 $0<\delta<1$，在 $r\le(1-\delta)D_*(v)$ 上，有匹配的
$$
\boxed{ M_R(\epsilon)=r+\epsilon w V+O_{B,\delta}(q^R+\epsilon).}
\tag{2}
$$
这覆盖预案中的 $t\ge C_0(B)\epsilon$。证明不要求 t 远离零。绝对余量对 $\epsilon\ll q^R$ 保留无噪阶，后文另述一维与格轴可扣除无噪值的情形。

**上侧。** $U=F-G$，$W=[F(\cdot+tv)-G(\cdot-tv)-U]/t$。$W$ 在全域有界，因为 $\|\partial_v K\|_1$ 一致有界。窗内 $|U|\le2\epsilon,\ |W|\le4\epsilon/t$。频率变量 $\xi$，$a_v=v\cdot\xi$。按 [R071 乘子恒等式](../R071/UPPER.md)，
$$
\partial_v F=\tfrac12\partial_v U+\tfrac12 W+
\left[\tfrac{a_v}2\tan(ta_v/2)\right]\!(D)U+
\left[t^{-2}\left(\frac{ta_v}{2\sin(ta_v)}-\tfrac12\right)\right]\!(D)(t^2 W).
$$
式中方括号表示频率乘子。前两项在中心直接用 [FILTER](FILTER.md) 沿各格轴和中心差值，得 $\epsilon w(V+C_B)+C_B(q^R+\epsilon)+r$。轴限制对紧分布谱合法，频率支撑只投影到 $[-B,B]$。最后两个乘子由 [R075](../R075/DISK.md) 与 [R079 复核](../R079/WIENER.md) 具有成本 $O_B(1)$、开谱邻域上的误差测度总变差 $O_B(q^R)$。这项算子结论与噪声大小无关。窗内 $|t^2W|\le4t\epsilon$，合计只需 $O_B(q^R+\epsilon)$。

**第一条下侧。** 平移和亮度互补保持物面类，故任一合法场全域的方向导数模不超过 $D_*$。选任意接近 $D_*$ 的 F。将它关于半亮缩小 $\lambda=\min(1,r/D_*)$ 倍后，选 G 为缩小后场的 $+tv$ 平移。两帧差互为相反数，模至多 $t\lambda D_*\le2\epsilon$。取上确界得 (1)。$D_*$ 有正下界，因为半亮加半幅频率 $Bv/2$ 的正弦给
$$
d_-=(B/4)\min_{\mathcal B}\widehat K>0,\qquad
d_-\le D_*(v)\le d_+=\sup_{|v|=1}\|\partial_v K\|_1.
$$

## 二　把近极值物面局部化，并在非中心格点留下余量

以下固定 $\delta$，$0<r\le(1-\delta)D_*(v)$。证明存在实值有符号物面 g，$\|g\|_\infty\le1/2$，谱在闭球中。令 $A=K*g$。可使
$$
d_0=\partial_v A(0)\ge(1-\delta/4)D_*(v),\qquad
\frac{|\partial_v A(z)|}{d_0}\le\min\{\rho_0,\ C_{B,\delta}(1+|z|)^{-2}\}
\quad (|z|\ge1/2),
\tag{3}
$$
其中 $\rho_0<1$ 与 v 无关。这里无需假设任一极值函数存在或峰值唯一。

**制造严格间隔。** 选非负、径向、积分为 1、支撑在 $|\xi|<B/2$ 的光滑密度 $\chi$。取
$$
g_v(z)=c_0\int\sin(\xi\cdot z)
\frac{(v\cdot\xi)\chi(\xi)}{\widehat K(\xi)}\,d\xi.
$$
$c_0>0$ 足够小可使 $\|g_v\|_\infty\le1/2$。光学方向导数为 $c_0\int\cos(\xi\cdot z)(v\cdot\xi)^2\chi(\xi)d\xi$。在零点为与 v 无关的 $d_h>0$，其他点的模严格更小，因余弦不能在非空开集恒为同一个极值。该导数对 v 一致快速衰减，由紧性有
$$
\sup_{|z|\ge1/2,\ |v|=1}|\partial_v(K*g_v)(z)|\le d_h-\Delta,\quad\Delta>0 .
$$

**保留接近 $D_*$ 的导数。** 选 $\rho=\delta/8$ 和足够小的 $\zeta>0$ 使 $\zeta\le\min(\rho\Delta/4,\delta d_-/8)$。选中心方向导数至少为 $D_*-\zeta/2$ 的有符号物面 f，已减去半亮，$\|f\|_\infty\le1/2$。令 $c(z)=\int e^{i\xi\cdot z}\chi(\xi)d\xi$，
$$
g_0(z)=f((1-\eta)z)c(\eta z).
$$
$|c|\le1$ 且 $c(0)=1$。$g_0$ 的谱支撑半径至多 $(1-\eta)B+\eta B/2$。对固定小 $\eta$，$g_0$ 一致快速衰减。中心导数损失可统一压到 $\zeta/2$ 以内。确实，换元后作用于 f 的积分核为
$$
(1-\eta)^{-p}(\partial_v K)(-y/(1-\eta))
 c(\eta y/(1-\eta)).
$$
它随 $\eta\downarrow0$ 在一范数中趋于 $(\partial_v K)(-y)$，按坐标偏导分开可知对 v 一致。取只依赖 B、$\delta$ 的固定小 $\eta$ 即可。

**混合。** 令 $g=(1-\rho)g_0+\rho g_v$。则 $d_0\ge(1-\rho)(D_*-\zeta)+\rho d_h\ge(1-\delta/4)D_*$。对 $|z|\ge1/2$，导数模至多 $(1-\rho)D_*+\rho(d_h-\Delta)\le d_0-\rho\Delta/2$。又 $g_0$ 及 $g_v$ 一致快速衰减，卷积光学核的导数后同样成立，故有 (3)。

## 三　同一份预算同时给出两项

取 $C_2=\sup_{|v|=1}\|\partial_v^2 K\|_1$，令
$$
\lambda=\frac r{d_0+C_2 t}\le
\frac{1-\delta}{1-\delta/4}\le1-3\delta/4 .
$$
先用有符号物面 $\lambda g$ 及其 $+tv$ 平移。首帧差和次帧差互为相反数。中心点的差模至多 $t\lambda(d_0+C_2t)\le2\epsilon$，第一世界方向导数
$$
\lambda d_0\ge r-\frac{2\epsilon C_2}{d_0}\ge r-C_B\epsilon.
$$
对 $\nu\ne0$ 的格点，连接 $\nu$ 到 $\nu+tv$ 的每一点都满足 $|z|\ge1/2$ 且 $|z|\ge|\nu|/2$。所以由 (3) 得差模至多 $2\epsilon\tau_\nu$，其中
$$
\tau_\nu=\min(\rho_0,C'_{B,\delta}(1+|\nu|)^{-2}).
$$
该权重可对所有方向和窗长统一选择。

接着按 [TAIL](TAIL.md) 取实正弦测度 $\mu$，总变差预算
$$
b=\frac{3\delta}{8}\frac{\min_{\mathcal B}\widehat K}{1+\tan(B/4)}>0 .
$$
将 $J(z)=\int\sin(\xi\cdot z)d\mu$ 与 $E(z)=-\int\tan(tv\cdot\xi/2)\cos(\xi\cdot z)d\mu$ 合成 $E+J,E-J$ 两项。两帧之差均为 $2J$，因为 $\cos u+\sin u\tan(u/2)=1$。中心点 $J(0)=0$，其余格点 $|J(\nu)|\le\epsilon(1-\tau_\nu)$，与前一对场相加不超逐点预算。反滤波时逐项除以 $\widehat K$，物面成本至多 $3\delta/8$。因此连同第一对物面和半亮底，实际取值在单位区间。

E 在中心导数为零，J 在此贡献至少 $\epsilon(wV-C_{B,\delta})$。与 $\lambda d_0$ 相加得
$$
M_R(\epsilon)\ge r+\epsilon w V-C_{B,\delta}\epsilon .
\tag{4}
$$
结合 (1) 即得 (2)。这个证明不需要预先算出 $D_*$，也不依赖物面等于正弦叠加。$\delta$ 很小时，构造的固定间隔和谱余量可以很小，常数不保证对 $\delta\downarrow0$ 一致。

## 四　能扣除多少无噪基线

对一维和二维格轴，若 $t\sqrt R\ge c>0$，则对所有 $\epsilon>0$、$r\le(1-\delta)D_*(v)$，
$$
\frac{M_R(\epsilon)-M_R(0)}{\epsilon}
=V+2/t+O_{B,\delta,c}(1).
\tag{5}
$$
确实，$M_R(0)\le C_Bq^R$。当 $\epsilon\ge c'_Bt\sqrt R\,q^R$，用 (2) 即可。当 $\epsilon$ 更小，用 [R076 增量](../R076/INCREMENT.md) 及 [R079 复核](../R079/README.md)。该范围 $\ell\le\tfrac12\log R+O_B(1)$，$V=\log R+O_B(1)$，而 $K(t)=2/t+O(t)$ 且 $1/(t\sqrt R)\le1/c$，得 (5)。类似地保留余项得到不要求 $t\sqrt R\ge c$ 的 $O_{B,\delta}(1+1/(t\sqrt R))$。格轴限制与常值延拓使极值与一维完全相同。

对一般斜向，(1)、(2) 已给 $\epsilon\ge q^R$ 且离饱和有固定余量时的加法精度。若 $\epsilon<q^R$，固定 t 下由 (4) 和凸组合还得
$$
\frac{M_R(\epsilon)-M_R(0)}{\epsilon}\ge wV+2/t-C_{B,\delta}
$$
只要 $2q^R/t\le(1-\delta)D_*$。这是把无噪近极值对和预算 $q^R$ 的近极值对按比例 $\epsilon/q^R$ 混合，选同号方向导数。一般斜向的这一细尺度尚无对应的统一上侧，直接套 (1) 要多付 $O_B(q^R/\epsilon)$。在 $r<D_*$ 但 $r/D_*\uparrow1$ 的窄区间，仍保留 (1)，未断言 (2) 的常数可一致延伸至饱和边界。
