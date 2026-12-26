# R098　双帧无噪极限与物面传递函数

## 1　模型与结果

固定 $0<B<\pi$，$0<t\le1/2$，$b=\sin(B/2)$，$h=\cos(B/2)$，$q=\tan^2(B/4)$。物面 $f,g$ 在全实轴取值于 $[0,1]$，分布谱支撑于 $[-B,B]$，取连续代表。共同光学传递 $H$ 在闭带的一个开邻域为 $C^\infty$，$H(-\xi)=\overline{H(\xi)}$。令 $F=T_H f,\ G=T_H g$，按 $e^{ix\xi}$ 合成。在整数窗 $|n|\le R$ 上要求
$$
 F(n)=G(n),\qquad F(n+t)=G(n-t). \tag{1}
$$
记 $M_R^H(0)$ 为所有这些世界对的 $|F'(0)|$ 上确界。另记 $S_R^H(0)$ 为**单帧**在同样物面限幅和光学传递下的中心光学导数最小最大恢复半径，即 [R096 OPTICAL](../R096/OPTICAL.md) 中 $D_R^H(0)/2$。后者只用一个光学场在整数窗的读数。两者约束不同。

设
$$
 \omega(\theta)=2\arcsin(b\sin(\theta/2)),\quad 0\le\theta\le\pi,\qquad
 \langle u\rangle=\frac1\pi\int_0^\pi
 \frac{1-q^2}{1+2q\cos\theta+q^2}u(\theta)d\theta.
$$
以 $a(\theta)=|H(\omega(\theta))|$，$\tau=t\omega$ 记频率权。函数频率权在角变量上按偶性延拓。定义
$$
 \begin{aligned}
 N_H(B)&=\frac{\pi}{2}\tan(B/4)\exp\langle\log a\rangle,\\
 Q(B,t)&=\exp\left\langle\log\frac{\sin\tau}{|e^{i\tau}-\lambda_*|}\right\rangle .
 \end{aligned} \tag{2}
$$
这里 $\exp(-\infty)=0$。$\lambda_*=1$ 若 $t\tan(B/2)\le1$。其余情形取 $(0,1)$ 中唯一满足
$$
 \left\langle\frac{\cos\tau-\lambda_*}
 {1-2\lambda_*\cos\tau+\lambda_*^2}\right\rangle=0 \tag{3}
$$
的实数。当 $\lambda_*=1$ 时比值内的分式为 $\cos(\tau/2)$。

**定理。** 对每个固定 B、H，有
$$
 \boxed{\displaystyle
 \frac{S_R^H(0)}{q^R}=N_H(B)+o(1),\qquad
 \frac{M_R^H(0)}{q^R}=N_H(B)\,Q(B,t)+o(1).} \tag{4}
$$
第二式对整个 $0<t\le1/2$ 一致，允许正步长随窗任意快地趋零。若 $\log a$ 可积，则
$$
 \frac{M_R^H(0)}{S_R^H(0)}=Q(B,t)+o(1)
$$
对相同步长范围一致。若 $\langle\log a\rangle=-\infty$，两者在 $q^R$ 尺度均趋零，不取比值。关于严格性、步长、指定光学核的计算见 [RATIO](RATIO.md)。

实偶严格正的高斯与单位盒核情形由 R077、R080 的双帧分析已可得到。本节新增的部分是一般 Hermitian 传递和退化零集，特别处理非偶相位使物面反射失效和不同世界的谐波抵销。第一式已由 R096 证明。以下证明双帧式，明确所依赖的载波和圆周引理。

## 2　把反射留在光学场

减去半亮后仍记物面为 $f,g$，光学场也相应减去 $H(0)/2$。于是 $\|f\|_\infty,\|g\|_\infty\le1/2$。可在频域乘一个闭带邻域内为 1 的实偶光滑截断，将 H 延拓为紧支撑函数。其逆 Fourier 核 K 实值、快速衰减，故两光学场和任意固定阶导数在实轴一致有界。以下取任一 $R\to\infty$ 和 $t_R\to t_*\in[0,1/2]$，每个 $t_R>0$。变量 t 在有限窗等式中用当期值，在极限公式中用极限值。

令
$$
 D=F-G,\qquad E=F(\cdot+t)-G(\cdot-t),\qquad Z=(E-D)/t .
$$
三者窗内全部为零，且 $\|Z\|_\infty\le\|F'\|_\infty+\|G'\|_\infty$。光学场
$$
 P(x)=\tfrac12(F(x)+G(-x))
$$
满足 $P(n)=P(-n),\ P(t+n)=P(t-n)$。它与其反射组成一对精确同像的光学场。此时只使用光学场的带宽和实轴界，**没有把 P 当作某个合规反射物面的成像**。事实上 $G(-\cdot)=T_{\bar H}(g(-\cdot))$，一般与 $T_H(g(-\cdot))$ 不同。

目标差 $F'(0)-P'(0)=(F'(0)+G'(0))/2$ 由两个偶乘子 $-\xi\cot(t\xi)/2$、$\xi/(2\sin(t\xi))$ 分别作用于 D、E 在零处给出。它们的常数项乘零样本消失。由 [R080 TRANSFER 第 1 节](../R080/TRANSFER.md) 的系数界 $O_B(t q^j/(j+1)^{3/2})$ 与乘子延拓算子界 $O_B(\sqrt{j+1})$，有
$$
 |F'(0)-P'(0)|\le C_{B,H}\,t q^R/R . \tag{5}
$$
原引理的这一步只用了 D、E 的有界性、分布谱及零样本，均适用。

## 3　两条观测共同排除单个世界的高谐波

记
$$
 \ell(\theta)=1/\omega'(\theta),\quad
 k=\sqrt{\pi\ell'\omega'/8},\quad
 \theta_y=\ell^{-1}(y),\quad \nu(y)=\omega(\theta_y),\quad
 \phi(y)=\theta_y-y\nu(y),\qquad y>1/b.
$$
$\phi'=-\nu$，$\nu$ 严格递增且导数在开区间内为正。对每个一致实轴有界的序列 $X_R$，按 [R096 OPTICAL 第 1、2 节](../R096/OPTICAL.md) 取局部联合弱极限，写
$$
 \Gamma^X_{\pm,m}(y)=\operatorname{w-lim}
        X_R(\pm Ry)e^{-imR\phi(y)}\qquad(m\ge1).
$$
测试用任一开区间内紧支撑光滑函数。可对所有需用的场、两个符号和所有谐波一次提取共同子列。联合密度为实，模不超过各场的一致实轴界。若频谱在闭带，则 $m\nu>B$ 的开集上 $\Gamma^X_{\pm,m}=0$，因为频率测试在全闭带非驻相。若 X 还有窗内全部零样本，则 $m\ge2$ 的所有谐波均消失。此处用 R096 第一节的**双余弦矩**证明，既包括光学奇部也包括偶部。关键是驻相需要 $\omega(\theta)=m\nu(y)$，这会使 $y\omega'(\theta)<1$，无法同时与角频率 $j\ge R$ 驻相。

对随 R 变化的紧支撑乘子 $J_R$，若固定阶导数在共同紧支撑上一致收敛到 $J_*$ 的对应导数（取任意固定阶），则
$$
 \Gamma^{T_{J_R}X}_{\pm,m}
    =J_*(\mp m\nu)\,\Gamma^X_{\pm,m}. \tag{6}
$$
固定乘子用 R096 的实轴卷积位移证明。变参版本由逆变换 $L^1$ 收敛立即得到，因其与极限乘子之差在全实轴的输出为 $o(1)$。若仅在闭带邻域使用，先乘固定光滑截断。定义
$$
 L_t^\pm(\xi)=(e^{\pm it\xi}-1)/t,\qquad
 \sigma_t(\xi)=\sin(t\xi)/t ,
$$
在 $t=0$ 处取连续值 $\pm i\xi,\xi$。这些函数在任一紧频段有上述光滑收敛，避免了直接除以可能极小的 $t_R$。

对 $m\ge2$，差场 D、Z 均有零样本，因而对每个符号，令 $\zeta=\mp m\nu(y)$，则在 $0<|\zeta|\le B$ 上
$$
 \begin{pmatrix}
 1&-1\\
 L_{t_*}^+(\zeta)&-L_{t_*}^-(\zeta)
 \end{pmatrix}
 \binom{\Gamma^F_{\pm,m}}{\Gamma^G_{\pm,m}}=0.
$$
行列式 $2i\sigma_{t_*}(\zeta)$ 非零，即使 $t_*=0$ 也成立。因此两个光学场分别没有高谐波。至此仅从一条反射场 P 不能得到的结论，已由两条独立观测补足。

当 $\langle\log a\rangle>-\infty$ 时，H 在正、负频带的零集测度为零。每个 $m\nu(y)$ 的相应原像也测零，因其为开区间上的局部微分同胚。由 (6) 分别反推两个物面的 $m\ge2$ 谐波全部为零，带外部分已由物面带宽排除。实值、模至多 $1/2$ 的联合密度只剩均值和第一谐波，故
$$
 |\Gamma^f_{\pm,1}|,\ |\Gamma^g_{\pm,1}|\le1/4.
$$
结合 (6) 和 P 的定义，几乎处处有
$$
 |\Gamma^P_{\pm,1}|\le a(\theta_y)/4 . \tag{7}
$$
无论 H 有何零集，直接用物面模界给出较粗的 $|\Gamma^P_{\pm,1}|\le a(\theta_y)/2$，足以处理对数不可积的情形。

## 4　圆周约束与上极限

在光学场 P 上用 [R080 TRANSFER 第 2、3 节](../R080/TRANSFER.md) 的差商余弦矩，所引两节只涉及 P 的谱。因此取其中的频响为 1，令 $\mathcal P[e^{ix\xi}]=P(x)$，$s=(\cos\xi-1+b^2)/b^2$，
$$
 u_j=\mathcal P[i\sin\xi\,T_j(s)],\qquad
 y_j=\mathcal P[i\sin\xi\,L_t^+(\xi)T_j(s)] .
$$
两者在 $j<R$ 时为零，且模至多 $C_{B,H}\sqrt{j+1}$，这里 $T_j$ 是第一类 Chebyshev 多项式。沿共同子列取 $u_{R+j}/\sqrt R,\ y_{R+j}/\sqrt R$ 的每个固定偏移极限作为解析边界分布 $A,Y$ 的第 j 阶系数，$j\ge0$。令 $m_t(\theta)=\sin\omega\,\sigma_t(\omega)$。引用 R080 公式 (2)、(4)，有
$$
 \begin{aligned}
 (-1)^R P'(0)/q^R&\longrightarrow\sqrt{\pi/h}\,A(-q),\\
 \Gamma^P_{\pm,1}(y)
  &=\frac{e^{i\pi/4}}{\sqrt{2\pi\ell'\omega'}}
     \frac{L_{t_*}^\pm(\omega)A-Y}{m_{t_*}(\theta)},
      \qquad \theta=\theta_y .
 \end{aligned}
$$
先按分布理解第二式，其后利用 (7) 得
$$
 |L_{t_*}^\pm(\omega)A-Y|\le \alpha\,a\,m_{t_*}k,\qquad
 \alpha=
 \begin{cases}
 1 & \langle\log a\rangle>-\infty,\\
 2 & \langle\log a\rangle=-\infty .
 \end{cases} \tag{8}
$$
因为 $m_{t_*}>0$ 于开角，联立得局部函数及 $|A|\le\alpha a\sin\omega\,k$、$|Y|\le C\omega a\sin\omega\,k$。两端可积。负角共轭且负频系数全零，故可按 R080 第 3 节排除支撑在 $0,\pi$ 的分布项。于是 $A,Y\in H^1$。

先看 (8) 去掉 $\alpha a$ 的圆周可行对。若 $t_*>0$，令 $C=A+t_*Y$，得到
$$
 |e^{\pm it_*\omega}A-C|\le \sin\omega\sin(t_*\omega)k .
$$
这正是 [R080 DUAL](../R080/DUAL.md) 的圆周问题，把其中的正光学因子取为 1。该篇的乘子仅依赖 $B,t$，外函数端点幂分解在因子为 1 时照常成立。因此其 $\sup|A(-q)|$ 记为 $J_*(B,t_*)$，满足
$$
 J_*(B,t)=\exp\langle\log(\sin\omega\,k)\rangle\,Q(B,t).
$$
其中 $\lambda_*$ 由 (3) 及边界条件给出。若 $t_*=0$，约束变为 $|\pm i\omega A-Y|\le\sin\omega\,\omega k$，最优 $Y=0$，$A$ 取模为 $\sin\omega\,k$ 的外函数。等价于定义 $Q(B,0)=1$。由 ba:weight、ba:outer 可得
$$
 \sqrt{\pi/h}\exp\langle\log(\sin\omega\,k)\rangle
   =(\pi/2)\tan(B/4).
$$
此处相对于单位球少一半，来自两物面的减半亮约束。

对 (8) 取 $J_\delta$ 为边界模 $a+\delta$、在 0 正定向的外函数。其逆有界，故 $(A,Y)/(\alpha J_\delta)$ 属于上述去权可行集。于是
$$
 \sqrt{\pi/h}|A(-q)|
 \le \alpha(\pi/2)\tan(B/4)\,
       \exp\langle\log(a+\delta)\rangle\,Q(B,t_*).
$$
令 $\delta\downarrow0$，若有系数 2 则右边为零，否则正是 (4) 的常数。由矩界和 (5) 可先知归一化上确界有界。取实现上极限的子列，每窗选距上确界 $q^R/R$ 以内的可行对，沿更细子列取上述联合极限，(5) 给所需上界。

## 5　反射光学场分别合成两张物面

只需考虑 $\langle\log a\rangle>-\infty$。固定任意 $t_R\to t_*$，取上一节去权问题的正定向最优对 $(A_*,Y_*)$。若 $t_*>0$，$A_*$ 为边界模 $\sin\omega\sin(t_*\omega)k/|e^{it_*\omega}-\lambda_*|$ 的外函数，$Y_*=(\lambda_*-1)A_*/t_*$。若 $t_*=0$ 如上一节。先固定 $0<\rho<1$，令
$$
 D_\rho(z)=\left(\frac{1+\rho}{2}\frac{1-z^2}{1-\rho z^2}\right)^8 .
$$
定义
$$
 c_R=\max\left\{1,\ \sup_{\theta,\pm}
       \frac{|D_\rho|\,|L_{t_R}^\pm(\omega)A_*-Y_*|}{m_{t_R} k}\right\}.
$$
上确界取 $0<\theta<\pi$。在两个角端以零补齐比值后连续，因 $m_t k$ 在两端分别为 $\asymp_B\theta^{5/2}$ 与 $\asymp_B(\pi-\theta)^{-1/2}$，且固定极值函数由外因子分解具有同阶或较低奇性。因而 $c_R\to1$。此比值没有除以 a，H 的零点不会干扰变步长重标。

再固定 $\delta>0$，采用 [R096 OPTICAL 第 3 节](../R096/OPTICAL.md) 的正定向外函数 $B_\delta$，边界模为
$$
 a\left(\frac{a}{a+\delta}\right)^{24}.
$$
证明中已给出 $B_\delta/H(\omega)$、$\overline{B_\delta}/H(\omega)$ 在零集上补零的 $C^6$ 控制，共轭也适用。其在 $-q$ 的值随 $\delta\downarrow0$ 趋于 $\exp\langle\log a\rangle$。置
$$
 A_R=D_\rho B_\delta A_*/c_R,\quad Y_R=D_\rho B_\delta Y_*/c_R,\qquad
 \binom{U_R}{V_R}
   =\frac{2\sqrt R}\pi\Re\left(e^{iR\theta}\binom{A_R}{Y_R}\right).
$$
令 $Z_R=(L_{t_R}^-(\omega)U_R-V_R)/m_{t_R}$。以下两式是不同的逆滤波，积分均沿 $0<\theta<\pi$，在零集用前述延拓，
$$
 f_R(x)=\Re\int e^{ix\omega}\frac{Z_R}{H(\omega)}d\theta,\qquad
 g_R(x)=\Re\int e^{ix\omega}\frac{\overline{Z_R}}{H(\omega)}d\theta . \tag{9}
$$
两物面均为实带限场。每个固定窗下积分绝对收敛，频谱为有限测度。这里第二式分母仍为 H。直接取 $g_R(x)=f_R(-x)$ 会把第二式分母错误地换成 $\bar H$。

两光学场分别为 $P_R(x)=\Re\int e^{ix\omega}Z_R d\theta$ 和 $P_R(-x)$。验算 $i\sin\omega Z_R$ 的实部恰为 $U_R$，再乘 $L_{t_R}^+(\omega)$ 的实部为 $V_R$。余弦正交给两矩 $u_j,y_j$ 在 $j<R$ 精确为零，在 $j=R+n$ 恰为 $\sqrt R$ 乘 $A_R,Y_R$ 第 n 阶系数。这保证 (1) 在每窗精确成立。

(9) 各自展开为 $\sqrt R/\pi$ 乘两项相位 $x\omega\pm R\theta$ 的积分再取实部。对 f 取
$$
 \frac{L_{t_R}^-A_R-Y_R}{m_{t_R}H},\qquad
 \frac{L_{t_R}^-\bar A_R-\bar Y_R}{m_{t_R}H}
$$
为两振幅，对 g 只把 $L^-$ 换成 $L^+$。四项模均至多 k，因 $|B_\delta|\le a$ 且 $c_R$ 同时考虑两符号。固定 $\rho,\delta$ 时，各振幅在内段有统一导数控制，角端的模和片长乘一阶导数模分别为 $O(\theta^6)$、$O((\pi-\theta)^{15/2})$。这正满足 R080 TRANSFER 第 4 节全实轴估计的条件。驻点处的贡献上限为 $\sqrt{2\pi}k/(\pi\sqrt{\ell'\omega'})=1/2$，端点的二进片界一致可和。因此
$$
 \limsup_R\max(\|f_R\|_\infty,\|g_R\|_\infty)\le1/2 .
$$
把两物面同时除以 $\max(1,2\|f_R\|_\infty,2\|g_R\|_\infty)$ 再加半亮，保持逐窗同像。由已经精确确定的余弦矩，对全序列得
$$
 \liminf_R M_R^H(0)/q^R
 \ge \sqrt{\pi/h}J_*(B,t_*)D_\rho(-q) B_\delta(-q).
$$
最后令 $\rho\uparrow1,\ \delta\downarrow0$，即得下界。

对任一正步长序列，总可抽取收敛子列并用以上论证。$Q(B,t)$ 在 $t=0$ 的补值与其他点连续，见 [RATIO](RATIO.md)。故 (4) 在全体严格正步长一致。当 H 在闭带上不恒零而原模型取 $t=0$，选 $f=g$ 且取 H 不为零的一条正频正弦并调相，使光学中心导数固定为正，归一化后发散。该情形不由差商的连续延拓表示。
