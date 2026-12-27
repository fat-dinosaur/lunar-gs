# 整个记录及窗外的线性上界

[总览](README.md) · [质心格记号](CELLS.md) · [原闭带修复](../R146/EXTEND.md)

先对实数据取上界参数 $A=(1+1/\ell)R,\ \alpha=\kappa-Kr^2$。令 $u=\operatorname{artanh}(z/A)$。对每个整数 $|n|\le R$，令 $v=\operatorname{artanh}(n/A)$，平移质量格使 v 为质心。用该格的乘积 J 定义
$$
H_n(z)=\frac{J(u)}{2J'(v)\tanh((u-v)/2)} .
$$
v 处奇性可去，$H_n(n)=1$。各个 n 的格只依赖 R、带宽与 n，不随待插数组或评价位置而变。由 [质心格式 (2)](CELLS.md)，删去一个因子后其余因子的模均至多一，故
$$
|H_n(z)|\le C h(v)e^{D\ell}e^{-\delta|\Im z|},\qquad
\delta=t/R,\qquad D\ell=\ell-LK/r .
\tag{4}
$$
此处用 $\Re\operatorname{sech}u\ge|\Im\tanh u|$。

## 先精确回到闭带

沿用 [R146 的平顶截止和取样逆](../R146/EXTEND.md)，其中的全域界可取 $K_0=C e^{D\ell}$。为明确 $\epsilon=1/\ell$ 时的代价，记基数和为 G、待插数据为 $f_n$、$a_n=(-1)^n f_n$。引入
$$
Z(z)=\frac1\pi\sum_n a_n\frac{1-H_n(z)}{z-n}.
$$
在 $|\Re z|\le(1+3/(4\ell))R$ 用半径 $R/(8\ell)$ 的圆给 $H_n$ 的一、二阶导数界，在从 n 到 z 的线段积分，得 $|Z|\le C\ell K_0$ 和 $|Z'|\le C\ell^2 K_0/R$。在其余区域用分母得同一 Z 界。令 $\psi$ 为实偶 Schwartz 核，频谱在 $[-1,1]$，在 $[-1/2,1/2]$ 恒为一，$Z_-$ 为下侧边值。则
$$
E_0 f=G-\Im\{e^{i\pi x}(\psi*Z_-)(x)\}
$$
属于 $X_{\pi-\delta}$。这里 $H_n(z)/(z-n)$ 的下侧边值的谱支撑在 $\xi\le-\delta$，而 $1/(\pi(x-n-i0))$ 的变换为 $2i{\bf1}_{\xi<0}e^{-in\xi}$，正好在调制后消去 G 的缺口部分。若 $\delta>0$，这包括 $\pi$ 的邻域。若 $\delta=0$，只需在 $\xi>\pi$ 上成立，闭带允许端点。负侧由实性给出。详见原闭带修复的移线证明。

对 $|x|\le R+R/(2\ell)$，在卷积中以 $R/(4\ell)$ 为近段半径，近段用导数界、远段用 Schwartz 尾，得卷积与 Z 之差是 $o(1)$。各样点上近段卷积为实数，故若 T 表示整数取样，则 $\|TE_0-I\|\le C\ell K_0(\ell/R)^2$。又 $\|E_0\|=O(\log R)$，所以 $E=E_0(TE_0)^{-1}$ 精确插值且全轴改动 $o(1)$。外段 $|G|=O(1+\log\ell)$ 和 $\ell K_0=o(\log R)$，故那里峰值为 $o(\log R)$。内段有
$$
Ef(x)=\sum_n f_n\operatorname{sinc}(\pi(x-n))H_n(x)+o(1)
\tag{5}
$$
一致成立。此处函数的实轴峰值及取样误差都对 $\|f\|_\infty\le1$ 控制。

## 内段的绝对行和

以下 u 为实数，$\tau=x/A,\ \sigma=n/A,\ e=1-\tau^2,\ \Delta=|\tau-\sigma|$。记 $h_\tau=(Q+\ell\tau^2)^{-1}=h(u)$，$h_\sigma=h(v)$。内段 $e\gtrsim1/\ell$。由 (2) 和半角公式有
$$
|H_n(x)|\le \frac{C h_\sigma}{|\tanh((u-v)/2)|}
\le C h_\sigma(1+e/\Delta)\quad(\Delta>0),
\tag{6}
$$
因为 $|\tanh(u-v)|=\Delta/(1-\tau\sigma)$，且 $1-\tau\sigma\le e+\Delta$。

在复圆 $|u-v|=c h_\sigma$ 上，用 (2) 的窄带估计、局部长度的可比性和分母下界，得 $|H_n|\le C$。Cauchy 估计及可去值给出
$$
|H_n(x)-1|\le C\frac{\Delta}{e h_\tau}
\quad\text{当 }\Delta\le c_0 e h_\tau .
\tag{7}
$$
确实此时 $|u-v|\le C\Delta/e$，$h_\sigma\asymp h_\tau$。常数 $c_0>0$ 可取充分小。因此近段替换成一对行和只花 $O(1)$，因为每项误差至多 $C/(A e h_\tau)$。最近整数及两侧调和和给近段上界 $\kappa\log(A e h_\tau)+O(1)$。即使在窗边，$A e h_\tau\gtrsim R/\ell^2\to\infty$。

更一般地，对任意固定 $m_*>0$，$\Delta>m_* e h_\tau$ 的尾和由 (6) 界为
$$
\frac C A\sum_{\Delta>m_* e h_\tau}
 h_\sigma(\Delta^{-1}+e\Delta^{-2}).
\tag{8}
$$
第一项为 $O_{m_*}(Q^{-1}\log\ell)=o(1)$。第二项在 $\Delta\le r$ 时 $h_\sigma\asymp h_\tau$，贡献 $O(1/m_*)$，在 $\Delta>r$ 时用 $h_\sigma\le1/Q$ 得 $O(1/(Qr))$。这里按距离倒平方求和，所有下限乘 A 后趋于无穷。取 $m_*=c_0$，总计
$$
\|E\|\le\kappa\log(R/Q)+O_T(1).
\tag{9}
$$
这里保留了 $e$ 因子。若把窗边局部宽度一直替换为中心宽度，再对核作粗略常数放大，会损失所求的主修正。

## 从较小缺口一侧接近

若 $qr\to+\infty$，取 $\rho_u=1/m(u)$，$\lambda_x=A e\rho_u$，并以 $N_x=\lceil\lambda_x\rceil$ 作比较。在 $|x-n|\le M\lambda_x$ 内，固定 M 时
$$
\frac{u-v}{\rho_v}=\frac{x-n}{\lambda_x}(1+o_M(1)).
$$
这是因为 $|u-v|=O_M(\rho_u)$，$\operatorname{sech}^2$ 在该段相对变化 $o(1)$，而 $\rho_v/\rho_u\to1$ 一致成立，见 [质心格第三节](CELLS.md)。由该节式 (3) 及 $\lambda_x\gtrsim R/\ell^2$，可将 $H_n(x)$ 换为 $\operatorname{sinc}(\pi(x-n)/N_x)$，逐项误差为 $o_M(1)|x-n|/\lambda_x$，乘第一 sinc 求和仍为 $o_M(1)$。其余原核的绝对行和用 (8) 得 $O(1/M)+o_M(1)$，因 $\rho_u\asymp h_\tau$ 且 $Qr\to\infty$。

将替换核补至全整数，用 [R136 的双 sinc 绝对和](../R136/cardinal.tex)，先令 R 趋于无穷再令 M 趋于无穷，得到
$$
\|E\|\le \sup_x\kappa\{\log N_x+\gamma+\log(8/\pi)\}+o(1)
=\kappa\{\log(R/q)+\gamma+\log8\}+o(1).
\tag{10}
$$
上确界仅取内段。此时 $m(u)=\ell(\alpha-d e)/\pi$，最大 $\lambda_x$ 在零点，等于 $\pi A/(\ell(\alpha-d))\sim\pi R/q$。比较时使用的整数 $N_x$ 不进入 E。
