# 统一上界与奇数据抵消

[参数与预算](SCALE.md) · [质心格](MESH.md) · [下界](LOWER.md)

取上界参数 $A=(1+1/\ell)R$，使用没有移动的格。取实数据 $f_n$，$|f_n|\le1$，写 $a_n=(-1)^n f_n$。$p=1$ 时只考察奇数组，$p=0$ 不加限制。全部格和乘积均与数据无关。令
$$
u=\operatorname{artanh}(z/A),\qquad v=\operatorname{artanh}(n/A),\qquad
H_n(z)=
\begin{cases}
J(u)/J(v),& |v|\le\beta,\\
Q_i(u)/Q_i(v),& v\in I_i,\ |v|>\beta .
\end{cases}
$$
相邻格交点的归属按对称规则固定。重要的是缺口内全用同一个偶乘积，翼上则删掉样点所属格的一个因子。各 $H_n$ 在割域解析，在 $(-A,A)$ 实值，$H_n(n)=1$。由 [式 (7)](MESH.md) 和其余因子的模至多一，
$$
|H_n(z)|\le C e^{-\delta|\Im z|}
\begin{cases}
e^{D\ell+E(v)},&|v|\le\beta,\\
w_i e^{D\ell},&v\in I_i,\ |v|>\beta .
\end{cases}
\tag{10}
$$
这里用了 $\Re\operatorname{sech}u\ge|\Im\tanh u|$。

## 1. 窗外不能用逐点最大预算

先看解析修正
$$
Z(z)=\frac1\pi\sum_{|n|\le R}a_n\,\frac{1-H_n(z)}{z-n}.
$$
全割域内有粗界 $|Z|\lesssim\ell K_0$，其中 $K_0=e^{F\ell}$。在 $|\Re z|\le R+3R/(4\ell)$ 还有 $|Z'|\lesssim\ell^2 K_0/R$。如 [R152 上界](../R152/UPPER.md)，在 n 到 z 的线段上使用半径 $R/(8\ell)$ 的圆作一、二阶估计，其余区域直接用分母。$K_0\le e^\ell X_0^\nu$，故这些界足以控制卷积尾和窗内导数。

为控制外段，取几乎处处的实轴下侧边值（$\pm A$ 两处可任意赋值），$|x|\ge R+R/(4\ell)$。裸分母和为 $O(\log\ell)$。翼项至多 $O(e^{D\ell}h_e\log\ell)=o(e^\ell)$。事实上
$$
D\ell=\ell+\nu\log X_0-K/a_0-\ell\Lambda,\qquad
\log\ell=\log X+3\log(1/a).
$$
由于 $\ell\Lambda\asymp X$，翼项还可吸收任意固定次幂的 $\ell$。

对缺口内 $|n|\le Aa$，$|x-n|\gtrsim A$。一般数据按绝对值求和，奇数据则先把 $\pm n$ 配对。$J(v)=J(-v)$，故两分母之差至多 $C|n|/A^2$。以 $\sigma=n/A$ 记样点，(2) 给出
$$
\frac1A\sum_{|\sigma|\le a}|\sigma|^p e^{E(v)}
\le C e^{\ell\Lambda} w_c^{p+1}.
\tag{11}
$$
取 $p=0$ 时零次幂恒为一。这由步长 $1/A=o(w_c)$ 的高斯和即得。于是外段的缺口修正至多
$$
C e^{F\ell} a^{p+1} X^{-\nu}
\le C e^\ell a^{p+1}e^{-K/a_0}=o(e^\ell).
$$
这一步解释了 [预算表](SCALE.md) 中允许增加的 $\nu\log X_0$。若对奇数据的正负两半事先分别取绝对值，则失去其中的一部分。

## 2. 闭带及样值

记 $G=\sum_n f_n\operatorname{sinc}(\pi(x-n))$，$\operatorname{sinc}(s)=\sin s/s$。用实偶 Schwartz 核 $\psi$，变换光滑，支撑在 $[-1,1]$，在 $[-1/2,1/2]$ 恒为一。置
$$
E_0 f=G-\Im\{e^{i\pi x}(\psi*Z_-)(x)\}.
$$
由 [R146 频谱修复](../R146/EXTEND.md)，(10) 保证 $H_n(z)/(z-n)$ 的下侧边值的谱在 $\xi\le-\delta$。裸分母 $1/(\pi(x-n-i0))$ 的变换为 $2i{\bf1}_{\xi<0}e^{-in\xi}$，经调制与取虚部精确消去 G 在 $\xi>\pi-\delta$ 的部分。负端由实性给出，包含旧端点的邻域也在消去范围内。整个计算在分布意义成立。

在 $|x|\le R+R/(2\ell)$，卷积取近段半径 $R/(4\ell)$，用导数界和 Schwartz 尾得 $\psi*Z_-=Z+o(1)$。外段则由上节的精细估计及同一尾界得 $E_0 f=o(e^\ell)$。在指定整数上近段卷积为实数，故以 T 表示取样，
$\|TE_0-I\|\lesssim \ell K_0(\ell/R)^2$。在奇数据版本先对输出取奇部再执行此逆运算，此投影不增全轴峰值或取样误差。Neumann 级数给精确扩展，因 $\ell K_0$ 至多为 $\log R$ 的固定次幂，调整在全轴为 $o(1)$。只须估计投影前内段的
$$
\sum_n f_n\operatorname{sinc}(\pi(x-n))H_n(x).
\tag{12}
$$

## 3. 给近段保留完整的对数系数

写 $\tau=x/A,\ e=1-\tau^2,\ \Delta=|\tau-\sigma|,\ b_\tau=1/(\ell(a^2+\tau^2))$。内段 $e\gtrsim1/\ell$。当 $\Delta\le c_0 e b_\tau$ 时，$b_\sigma\asymp b_\tau$，$|u-v|\lesssim\Delta/e$。若样点在翼上，其格长不小于常数乘 $b_\sigma$，若在缺口内则 $b_\sigma\asymp h$。由 [局部导数 (8)](MESH.md) 取固定充分小的 $c_0$，得到
$$
H_n(x)=1+O(\Delta/(e b_\tau)).
$$
最近整数的裸 sinc 至多一。近段其他项用倒距离，所有修正总共 $O(1)$。因 $A e b_\tau\gtrsim R/\ell^2$，两侧半调和比较给出
$$
\kappa\log(A e b_\tau)+O(1)\le\kappa\log(Rh)+O(1).
\tag{13}
$$
保留这里的系数，才能分辨与 $\kappa\log R$ 的差。

## 4. 远段分翼与中心

现在 $\Delta>c_0e b_\tau$。翼上样点满足
$$
|H_n(x)|\le C w_i (1+e/\Delta).
$$
若 $|u-v|$ 大于充分大常数乘 $w_i$，由删因子、(7) 及
$|\tanh((u-v)/2)|\ge\Delta/[2(1-\tau\sigma)]$ 得到。更近时 $|H_n(x)|=O(1)$。为看清后一估计，在 $|u-v_i|\le c w_i$ 用 (8)，其余用 $|J(u)|\le C e^{-D\ell}$ 和删因子的分母，此范围 $w_i(1+e/\Delta)\gtrsim1$。

故翼项至多为
$$
\frac C A\sum w_i(\Delta^{-1}+e\Delta^{-2})=O(1+X^{1/3}).
$$
第一项由 $w_i\lesssim h_e$ 给 $O(h_e\log\ell)=o(1)$。第二项当 $\Delta>a$ 时至多 $O(h_e/a)$。当 $\Delta\le a$ 时 $w_i\lesssim X^{1/3} b_\tau$，因为 $|\tau|\le3a$ 时 $h_e/h=X^{1/3}$，其余用 $|\sigma|\asymp|\tau|$ 及 (6)。倒平方求和即得所述界。

对缺口内样点有 $|H_n(x)|\le C e^{E(v)-E(u)}$。若 $|\tau|\le a/4$，则 $E(u)\gtrsim X$。若 $|\sigma|> a/8$，则 $E(v)\le\ell\Lambda-c X$。任一情形的远段缺口绝对和至多
$C e^{\ell\Lambda-c X}(1+\log X)$，因为 $|\tau|\le2a$ 时下限为常数乘 h，$a/h=X$，而 $|\tau|>2a$ 时分母直接远离。

只余 $|\tau|>a/4,\ |\sigma|\le a/8$。这些点均在远段且成对保留。一般数据用 $1/|x-n|\lesssim1/(Aa)$，奇数据配对后的分母差至多 $C|\sigma|/(Aa^2)$。再用 (11) 及 $|J(u)|\lesssim e^{-D\ell}$，总计至多
$$
C a^{-p-1}e^{\ell\Lambda} w_c^{p+1}
=C e^{\ell\Lambda}X^{-\nu}.
$$
合并 (13) 与所有远段，利用 (4) 及 $\mathcal E_p$ 比任意固定次幂的 X 增长快，得到
$$
\mathcal M_R\le\kappa\log(Rh)+C\mathcal E_p
\le\kappa\log(Rr)+C'\mathcal E_p .
\tag{14}
$$
最后用 $h=r X^{-2/3}$。外段 $o(\log R)$ 低于这个上界，不能直接把这个外段余量加到 (14) 上。
