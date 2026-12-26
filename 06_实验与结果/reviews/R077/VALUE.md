# R077　求解固定极值问题

[极限证明](LIMIT.md)将 $M_R(0)/q^R$ 的极限化为 $\sqrt{\pi/h}\,\mathcal J$。下面给出 $\mathcal J$ 的标量积分公式。特别地，无须再求无限维优化。

## 1　公式

沿用 $b=\sin(B/2)$，$h=\cos(B/2)$，$z_0=-q$，$\tau=t\omega$，
$$
 k=\sqrt{\frac{\pi(-\omega'')}{8\omega'}},\qquad
 W=H(\omega)\sin\omega\sin\tau\, k,\qquad
 \omega=2\arcsin(b\sin(\theta/2))\quad(0<\theta<\pi).
$$
端点函数均按角度偶延拓。写
$$
 \langle g\rangle=\frac1\pi\int_0^\pi
 \frac{1-q^2}{1+2q\cos\theta+q^2}\,g(\theta)d\theta
$$
为 $z_0$ 处的 Poisson 平均。若 $tb\le h$，取 $\lambda=1$。若 $tb>h$，取 $0<\lambda<1$ 解
$$
 \left\langle\frac{\cos\tau-\lambda}{1-2\lambda\cos\tau+\lambda^2}\right\rangle=0 . \tag{1}
$$
则
$$
 \boxed{\displaystyle\mathcal J=\exp\left\langle
       \log\frac{W}{|e^{i\tau}-\lambda|}\right\rangle.} \tag{2}
$$
在第一种情形，分式化简为 $H(\omega)\sin\omega\cos(\tau/2)\,k$。在第二种情形解唯一，后文给出论证。分界条件也可写作 $t\tan(B/2)=1$。

## 2　一族可行解析对

对任意 $0\le\lambda\le1$，设 $w_\lambda=W/|e^{i\tau}-\lambda|$。取该模长、在零点为正的外函数
$$
 O_\lambda(z)=
 \exp\left(\frac1{2\pi}\int_{-\pi}^\pi
       \frac{e^{i\theta}+z}{e^{i\theta}-z}\log w_\lambda(\theta)d\theta\right).
$$
实 Taylor 系数由偶性得到。为直接核实边界合规，$w_\lambda$ 在零端的幂为 $5/2$（$\lambda<1$）或 $3/2$（$\lambda=1$），在 $\pi$ 端均为 $-1/2$。除以 $|1-e^{i\theta}|^\beta |1+e^{i\theta}|^{-1/2}$（$\beta$ 取上述零端幂）后为正的光滑圆周函数。后者的对数 Fourier 级数绝对可和，故对应外因子有界且有界可逆。其余因子为 $(1-z)^\beta(1+z)^{-1/2}$，按零点取正值。边界模长正确且可积，径向逼近也在 $L^1$ 收敛。因而 $A=O_\lambda,\ C=\lambda O_\lambda$ 满足 [LIMIT 式 (1)](LIMIT.md) 的两条等式并达到 (2) 右侧。

## 3　上界所需的解析乘子

记 $u_\pm(\theta)=(e^{\pm i\tau}-\lambda)^{-1}$。若能找到解析函数 $U$ 满足 $U(z_0)=0$，边界几乎处处位于 $u_+,u_-$ 的线段上，且至多在 1 处有简单极点，就有上界。确实，对 LIMIT 第 3 节的稠密多项式对，令
$$
 X=A/O_\lambda,\qquad Y=(C-\lambda A)/O_\lambda.
$$
由约束 $|X-u_\pm Y|\le1$，凸性给出 $|X-UY|\le1$。此组合在盘内解析有界，因多项式的公共端点零抵消了所有可能的增大。Poisson 平均或最大模原理给 $|A(z_0)|\le O_\lambda(z_0)$，再由稠密性回到全可行集。仅在多项式对上作除法，避免把边界的一阶奇性误当成可积项。

### 边界解 $\lambda=1$

由于 $(1-q)/(1+q)=h$，可取
$$
 U(z)=\frac12\left(\frac{1+z}{h(1-z)}-1\right).
$$
在边界其实部为 $-1/2$，虚部模为 $|\cot(\theta/2)|/(2h)$。所需线段条件即
$\tan(\tau/2)\le h\tan(\theta/2)$，对 $0<\theta<\pi$ 成立，因为
$$
 \tan(t\arcsin(b\sin y))\le t\tan(\arcsin(b\sin y))\le tb\tan y,
 \qquad y=\theta/2 .
$$

### 内部解 $0<\lambda<1$

(1) 的左侧在 $\lambda=0$ 时为 $\langle\cos\tau\rangle>0$。对 $\lambda>0$ 用
$$
 \Re u_+=\frac{1}{2\lambda}
 \left(\frac{1-\lambda^2}{1-2\lambda\cos\tau+\lambda^2}-1\right).
$$
当 $\lambda\uparrow1$，括号内第一项的 Poisson 平均趋于 $h/(tb)$。理由是在零点附近用 $\tau$ 换元，$\tau'(0+)=tb$，权函数在零点值为 $h$，标准圆周 Poisson 核的质量向零集中，远离零的贡献趋零。故 $tb>h$ 时必有内根。

给定内根，取 $U$ 为边界实部 $\Re u_+$ 的 Schwarz 积分，在原点虚部为零。实部数据为光滑偶函数，故 $U$ 有界并在实轴取实值。(1) 正好使 $U(z_0)=0$。需证边界虚部满足夹逼。归一化 $V=(1-\lambda^2)U-\lambda$，相应的两端点位于单位圆。设 $a=(1+\lambda)/(1-\lambda)$，则
$$
 \Re V(e^{i\theta})=g(\theta)=
 \frac{1-a^2\tan^2(\tau/2)}{1+a^2\tan^2(\tau/2)} .
$$
故只需 $|\Im V|\le\sqrt{1-g^2}$。

**单点比较。** 固定 $\theta_0\in(0,\pi)$，取 $K=a\tan(\tau(\theta_0)/2)/\tan(\theta_0/2)>0$。以 $K\tan(\theta/2)$ 替换 $a\tan(\tau/2)$ 得 $g_0$，这是单位盘自同构
$$
 V_0(z)=\frac{z+\alpha}{1+\alpha z},\qquad
 \alpha=(1-K)/(1+K)
$$
的边界实部。$g,g_0$ 同为递减，在 $\theta_0$ 相等。又
$$
 \frac{\tan(t\arcsin(b\sin y))}{\tan y}
  =\frac{\tan(t x)}{\tan x}\,
    \frac{b\cos y}{\sqrt{1-b^2\sin^2 y}},\qquad x=\arcsin(b\sin y).
$$
右侧均为正的递减因子。第一因子的对数导数为 $2t/\sin(2t x)-2/\sin(2x)\le0$，由正弦凹性；第二因子严格递减。故 $\theta<\theta_0$ 时 $g\le g_0$，$\theta>\theta_0$ 时 $g\ge g_0$。取 Schwarz 积分的边界虚部，减去常数后为普通积分
$$
 \Im V(e^{i\theta_0})=\frac{\sin\theta_0}{\pi}
 \int_0^\pi\frac{g(\theta)-g(\theta_0)}
                   {\cos\theta-\cos\theta_0}\,d\theta .
$$
同式对 $V_0$ 成立。逐点比较得
$0\le\Im V(e^{i\theta_0})\le\Im V_0(e^{i\theta_0})=\sqrt{1-g(\theta_0)^2}$。负角由共轭得到。这就给出所需的线段乘子。

最后，每个内根都已被证明给出全局最大值。比较中严格递减使 $U$ 在开半圆内严格位于线段内部。若两个不同内根 $\lambda,\mu$ 同时存在，把后一对 $O_\mu,\mu O_\mu$ 代入前一乘子，二者的外函数之比有界且有界可逆（零端幂相同）。此时 $Y\ne0$，单位圆上两个不同端点的严格凸组合模严格小于 1。由 Poisson 平均得严格较小的取值，矛盾。因此内根唯一。同样，若 $tb\le h$ 却存在内根 $\mu$，用 $\lambda=1$ 的乘子检验内根。此时 $O_\mu/O_1$ 在 1 处恰多一阶零，可消去乘子的极点，而边界乘子在开半圆内也严格位于线段内部。得到同样的矛盾。因此分界处也无内根，内根从另一侧趋向分界时只能趋于 1（零处的根方程左侧保持严格正）。
