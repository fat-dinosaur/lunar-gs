# R118　低端共轭折叠和全实轴估计

仅用 [预案](PLAN.md) 所列材料。为使 L39–97 可独立核验，下文重建积分和两端片界。先证明 L43，末节另给固定滤波器下的变体，不改变受审原方案。

## 1　重建及规范

固定 $0<B<\pi,\ b=\sin(B/2),\ h=\cos(B/2),\ q=(1-h)/(1+h)$，记
$$
 \omega(\theta)=2\arcsin(b\sin(\theta/2)),\quad
 d(\theta)=(1-b^2\sin^2(\theta/2))^{1/2},\quad
 I(z)=(z+q)/(1+qz),
$$
$$
 O(z)=\tfrac12\sqrt\pi b h (1-z)^{3/2}(1+z)^{-1/2},\quad
 k=(Rh^2/8)^{1/3},\quad C(z)=\frac{1-z}{1+z},\quad
 M_R(z)=\frac{H(2k C(z))}{(1+\delta C(z))^6}.
$$
取 $\delta=R^{-1/2}$。H 固定，满足 REVERSE 的三条输出，参考有理函数记 $H_0$，$H=H_0+B_1/\sqrt s$。$C$ 将开盘送入右半平面，根号从正实直径延拓。令
$$
 \mathcal A_R=-O M_R/I,\qquad
 g_R^*(x)=\frac{2(-1)^R\sqrt R}{\pi}
 \int_0^\pi\frac{\sin(x\omega)}{\sin\omega}
                 \Re(e^{iR\theta}\mathcal A_R(e^{i\theta}))\,d\theta.
$$
有界 $B_1$ 给 $z=1$ 处 $\mathcal A_R=O_H(|1-z|)$，$z=-1$ 处用六阶阻尼抵消 $O$ 的半阶奇性。故 $(z+q)\mathcal A_R$ 闭盘连续且开盘解析，$\mathcal A_R$ 的边界一范数对 R 有界，$\mathcal A_R/\sin\omega$ 在正半圈可积。合成得到实奇场，谱为闭带有限测度。**先由奇性只取 $x\ge0$**。写 $a=\mathcal A_R/\sin\omega$，$\Phi_\pm=x\omega\pm R\theta$，则
$$
 g_R^*(x)=\frac{(-1)^R\sqrt R}{\pi}
 \Im\int_0^\pi (e^{i\Phi_+}a+e^{i\Phi_-}\overline a)\,d\theta .
 \tag{C}
$$
若不先作奇性归约，$x<0$ 时加号支也能驻相，不能沿用 L87 的第一句。

## 2　零点处的折叠和一次失败尝试

令 $a^1$ 为 $B_1/\sqrt s$ 部分，$\chi$ 为实偶光滑函数，在 $|t|\le1$ 取一，支撑在 $|t|<2$。盘内恒等式
$$
 O/\sqrt{2k C}=\frac{\sqrt\pi b h}{2\sqrt{2k}}(1-z)
$$
不含绝对值。对带符号的 $\theta$，$C=-i\tan(\theta/2)$。故 $a^1$ 在零点连续可导至六阶，且
$$
 a^1(0)=\frac{i\sqrt\pi h}{2\sqrt{2k}} B_1(0),
 \qquad a^1(-\theta)=-\overline{a^1(\theta)}.
$$
这是用 $(1-e^{i\theta})/\sin\omega\to-i/b$。截断 $b_R=\chi(k\theta)a^1$ 或其共轭，换成 $t=k\theta$ 后各零至六阶导数均为 $O_H(k^{-1/2})$，因为 $2k\tan(t/(2k))$ 的像在固定紧段。两相位为奇函数，所以
$$
 \int_{-2/k}^{2/k}e^{i\Phi_\pm}b_R\,d\theta
 = 2i\,\Im\int_0^{2/k} e^{i\Phi_\pm}b_R\,d\theta.
$$
当 $B_1(0)\ne0$ 时 $a^1$ 根本不满足整段 $O(\sqrt\theta)$ 的逐片界。在缩放半轴上，$\int_0^2 i\chi(t)e^{i\lambda t}\,dt$ 有实数首项 $-1/\lambda$，而虚部可反复分部积分。若先估积分模会损失一阶，在 $\lambda\asymp(k\alpha)^2$ 时正好与所需严格余量同阶。这一失败估计不能用来否定折叠后的证明。实际上纯虚端值已经使首项在取虚部时消失，合并半轴可同时处理两支。

在折叠块上，乘 $\sqrt R$ 后绝对积分尺度为 $\sqrt R k^{-3/2}=O_B(1)$。相位对 t 的二三阶导数至多 $C_B x/k^3$，因 $\omega''=O(\theta)$。在下列非驻区域，若 t 一阶导模下界为 $\Lambda$，二三阶导均为 $O_B(\Lambda)$，两次分部积分得 $O_{B,H}((1+\Lambda)^{-2})$。

* 加号支取 $\Lambda\asymp_B(R+x)/k$。减号支驻点 $\alpha$ 与零有固定间隔时同样成立，包括 $x/R\to\infty$。理由是 $R=x\omega'(\alpha)$，$\omega'$ 在 $(0,\pi)$ 严降。
* 令 $c=(bx-R)/k$。$c<-K$ 时减号支取 $\Lambda=|c|$。若 $c>K$ 且 $\alpha$ 靠零，则 $x\asymp_B R$、$c\asymp_B(k\alpha)^2$。在 $|t|\le2$ 上 $(x\omega'-R)/k=c+O_B(1)$，K 充分大时取 $\Lambda\asymp c$，贡献 $O_{B,H}((k\alpha)^{-4})$。同时驻点邻域与折叠块分离。

## 3　未折叠部分和所有驻点尺度

对剩余振幅 $a-\chi(k\theta)a^1$，端距 r 的二进片上，振幅和缩放后至六阶导数的上界可取
$$
 D_r\lesssim_{B,H}
 \begin{cases}
 r^{1/2},&r\asymp\theta,\\
 r^{-1/2}m_\delta(r),&r\asymp\pi-\theta,\qquad
 m_\delta(r)=\min(1,(r/\delta)^6).
 \end{cases}
$$
内紧段为常数阶。近零 $kr<1$ 只需参考有理部分，过渡片由紧段导数界控制，其余由虚轴符号估计。高端 $2k\tan(\theta/2)\asymp k/r$，缩放导数不增加阶，阻尼给出 $m_\delta$。

非驻片若相位缩放一阶导模至少为常数乘 $\Lambda$，更高阶导数至多同阶，则片贡献至多 $C\sqrt R\,rD_r(1+\Lambda)^{-2}$，有三阶振幅和四阶相位时也可用指数 3。对减号支驻点 $x\omega'(\alpha)=R$ 的局部片，若相位缩放二阶导模与 $\Lambda\ge1$ 同阶、更高阶导受同阶控制，主项以外的误差为
$$
 O_{B,H}(\sqrt R\, rD_r\Lambda^{-3/2}).
$$
用带符号平方根化成负二次相位后，缩放振幅的 Fourier 变换由四阶导控制为 $O(D_r(1+|\zeta|)^{-4})$，乘 $|\zeta|^2$ 仍可积。积分高斯乘子去掉首项后受 $|\zeta|^2/(2\Lambda)$ 控制。相位在缩放片上由解析 $\omega$ 给出足够多阶导数。由
$$
 \omega'=b\cos(\theta/2)/d,\quad
 -\omega''=bh^2\sin(\theta/2)/(2d^3),\quad
 |O|/\sin\omega=\sqrt\pi h\sqrt{\tan(\theta/2)}/(2d)
$$
可得 (C) 的驻点主项模
$\sqrt{2\omega'(\alpha)/(\pi|\omega''(\alpha)|)}\,|a(\alpha)|=|M_R(e^{i\alpha})|$。
此公式只在驻点截断与折叠块分离时使用。

**高端及内段。** 加支和避开减支驻点的片取 $\Lambda\asymp r(R+xr)$。若驻点靠高端，记 $s=\pi-\alpha$，用半宽 $s/2$ 的局部截断，外部由 $-\omega''\asymp_B1$ 得导数下界。否则端段足够窄即可。非驻片求和为
$$
 \sqrt R\sum_r r^{1/2}m_\delta(r)(1+Rr)^{-2}
 \lesssim(R\delta)^{-3/2}.
$$
高端驻点片的参数为 $Rs$。若 $Rs\ge1$，误差 $\lesssim m_\delta(s)/(Rs)\le (R\delta)^{-1}$。若 $Rs<1$，绝对估计 $\lesssim\sqrt{Rs}\,m_\delta(s)\le(R\delta)^{-6}$。内段驻点误差 $O(R^{-1})$，内段非驻部分 $O(R^{-3/2})$。此时 $n=2k\tan(\alpha/2)$ 足够大，$|H(in)|\le1-0.5/n^2$，主模不超过 1。

**零端。** 加支用 $\Lambda\asymp r(R+x)$，求和 $O(R^{-1})$。减支驻点远离零时相同。$c<-K$ 时，$R-x\omega'\gtrsim k|c|+xr^2$，用 $\sqrt R\sum r^{3/2}(1+k|c|r)^{-2}\lesssim_B |c|^{-3/2}$。$c>K$ 且驻点靠零时，局部参数 $R\alpha^3$，误差 $O_{B,H}((k\alpha)^{-3})$。驻点截断外 $|x\omega'-R|\gtrsim_B R(r^2+\alpha^2)$，求和可用
$$
 \sqrt R \sum_r r^{3/2}(1+R\alpha^2r)^{-2}
 \lesssim_B (k\alpha)^{-3}.
$$
因 $n\asymp k\alpha$，这些误差和折叠块的 $(k\alpha)^{-4}$ 由 $0.5/n^2$ 吸收。K 可依赖 H，不随 R 增大。

**转折紧段。** 固定上述 K 后，若 $|c|\le K$，取 $t=k\theta$。用 $\omega=b\theta-bh^2\theta^3/24+O_B(\theta^5)$ 和 $k^3=Rh^2/8$，
$$
 x\omega-R\theta=ct-t^3/3+o(1),\qquad
 \frac{\sqrt R}{\pi k}\overline{a(t/k)}
 \longrightarrow -\frac{e^{3\pi i/4}}{\sqrt\pi}t^{1/2}H(it).
$$
这里 $\overline{a}$ 的符号来自 $-1/I$，相位来自 $(1-e^{-i\theta})^{3/2}$。对 $t\to0^+$，$t^{1/2}H(it)$ 的极限为 $e^{-i\pi/4}B_1(0)$，上式在零的值与第 2 节直接计算的纯虚端值相符。固定 $0\le t\le L$ 上可支配收敛，对 c 一致。其余 $r\gtrsim L/k$ 的零端片，当 L 足够大时用 $|x\omega'-R|\gtrsim R r^2$，单调一阶导估计得尾和 $O_{B,H}(L^{-3/2})$，硬截首片也成立。极限积分尾同阶。故 $(-1)^{R+1}g_R^*((R+ck)/b)\to U_H(c)$ 在该紧段一致。此处只用固定紧段严格余量，毋须把收敛误差定量到 $R^{-1/2}$。

综上，先固定 H 和带宽，再取大 K，最后取大 R，所有实数 x 均有 $|g_R^*(x)|\le1+O_{B,H}(R^{-1/2})$。无需把未知的频率零点赋给 H，也不交换正负半轴的绝对积分和振荡极限。

## 4　可选加强，仅用于固定 H

独立变体取 $\delta=R^{-2/3}$。零端估计均不变阶，紧转折层仍有同一极限。高端非驻片用三次分部积分，求和
$$
 \sqrt R\sum_r r^{1/2}m_\delta(r)(1+Rr)^{-3}
 \lesssim(R\delta)^{-5/2}.
$$
若高端驻点 $s\le\delta$，$Rs\ge1$ 时阻尼主模有固定严格余量，$m_\delta(s)/(Rs)\le1/(R\delta)=o(1)$ 可被吸收。$Rs<1$ 仍用绝对估计。若 $s>\delta$，利用 $|\tan(\alpha/2)|\asymp 1/s$，主模加驻相误差至多
$$
 1-c_B(\delta/s)^2+C_{B,H}/(Rs)
 \le 1+C'_{B,H}(R\delta)^{-2}.
$$
最后一步对 $\delta/s$ 配方。各片合计给 $1+O_{B,H}(R^{-2/3})$。此改动只改构造的阻尼尺度；要把提升传递到半径还须有足够小的补矩范数，见 [有限窗核查](WINDOW.md)。
