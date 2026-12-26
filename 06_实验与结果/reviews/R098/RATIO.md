# R098　双帧与单帧无噪首常数的比值

沿用 [主定理](THEOREM.md) 的单位格、固定带宽、严格正步长和两世界可不同物面的模型。令
$$
 Q_\lambda(B,t)
 =\exp\left\langle\log
      \frac{\sin(t\omega)}{|e^{it\omega}-\lambda|}\right\rangle,
 \qquad Q(B,t)=\max_{0\le\lambda\le1}Q_\lambda(B,t) .
$$
主定理式 (3) 精确指定了唯一最优 $\lambda_*$。本篇给出两个额外结论。

1. 对每个 $0<B<\pi$，$Q(B,t)$ 在 $0<t\le1/2$ 上严格递减，$Q(B,0+)=1$，且 $Q(B,t)<1$。
2. 允许所有 $0<B<\pi$ 和 $0<t\le1/2$ 时，最小比值存在，且
$$
 \boxed{\quad 0.88817795<\min Q(B,t)<0.88817797 .\quad} \tag{1}
$$
第 2 项用可复算的纯整数证书给出。没有主张极小带宽唯一。该比值对应归一化的两个渐近首常数，单帧极值必须也取物面 $[0,1]$。未证明有限窗比值也满足 (1)，亦未将两个不同决策问题的比值解读作给定图像的误差改善百分比。

## 1　严格性和步长

写 $\tau=t\omega$，$c=\cos\tau$，$D=1-2\lambda c+\lambda^2$。因 $D=\sin^2\tau+(c-\lambda)^2$，对任意常数 $\lambda$，分式几乎处处严格小于 1。另一方面取 $\lambda=1$，
$$
 Q\ge\exp\langle\log\cos(\tau/2)\rangle>\cos(tB/2).
$$
特别是在 $t\downarrow0$ 时 $Q\to1$。$\log Q_\lambda$ 的两个端点对数都局部一致可积，因正步长和带宽在内部紧集时 $\sin\tau$ 与 $\theta$ 同阶于零端，$\sin\tau\le\sqrt D\le2$。所以 $Q_\lambda$ 对三参数联合连续，极值也连续。唯一性由 [R080 DUAL 式 (2)](../R080/DUAL.md) 的严格凸性得到，$1/Q_\lambda$ 只是该文倒数目标乘与 $\lambda$ 无关的正数。

当 $\lambda_*=1$，有 $Q=\exp\langle\log\cos(t\omega/2)\rangle$，对 t 严格递减。内根区的极值偏导等于固定 $\lambda=\lambda_*$ 的偏导，由根的简性或新旧最优点夹逼可得。按固定 $\lambda$ 求导，
$$
 \partial_t\log Q
 =\left\langle \frac{c-\lambda}{D}
       \frac{\omega(1-\lambda c)}{\sin\tau}\right\rangle,\qquad
 \left\langle\frac{c-\lambda}{D}\right\rangle=0.
$$
第二因子是 $\tau/\sin\tau$ 与 $(1-\lambda\cos\tau)/t$ 的乘积，对 $0<\tau<\pi/2$ 严格递增。第一因子在 $\tau=\arccos\lambda$ 处由正变负。将第二因子减去其在该点的值，积分不变，而被积函数几乎处处严格为负。由连续性跨过分界仍严格递减。故只需在 $t=1/2$ 估计全局下界。

令 $E=(2/\pi)\int_0^{\pi/2}(\cdot)d\psi$，$u=\arctan(\tan(B/2)\sin\psi)$。按 [R080 TRANSITION](../R080/TRANSITION.md) 的代换，$\langle\cdot\rangle$ 变为 E，$\omega=2u$。固定 $B$ 在小步长端可写
$$
 \log Q(B,t)=-\tfrac12 t^2 E u^2+O_B(t^4).
$$
对固定正步长，$B\downarrow0$ 时由前述余弦下界得 $Q\to1$。当 $B\uparrow\pi$ 时取 $\lambda=\cos(t\pi)$ 即有 $Q_\lambda\to1$，因为 $u\to\pi/2$ 几乎处处，且靠近 $B=\pi$ 时被积函数模可由 $C_t+|\log\sin\psi|$ 控制。故半格步长时最小值在带宽内部达到。

## 2　半格步长的乘积表示

以下固定 $t=1/2$。置 $h=\cos(B/2)$，$p=\cot(B/2)=h/\sqrt{1-h^2}$，$s=\sin^2\psi$。则
$$
 \sin\tau=\frac{\sqrt s}{\sqrt{p^2+s}},\qquad
 \cos\tau=\frac p{\sqrt{p^2+s}} .
$$
定义
$$
 \begin{aligned}
 D_\lambda(p,s)
 &=s+(p-\lambda\sqrt{p^2+s})^2\\
 &=(1+\lambda^2)(p^2+s)-2\lambda p\sqrt{p^2+s},\\
 Q_\lambda&=\tfrac12\exp\left(-\tfrac12 E\log D_\lambda(p,s)\right).
 \end{aligned} \tag{2}
$$
最后一行用了 $E\log\sin\psi=-\log2$。若 $h\le1/10$，取 $\lambda=0$ 给 $Q\ge\tan(B/4)\ge\sqrt{9/11}$，因为 $E\log(p^2+s)=2\log((p+\sqrt{1+p^2})/2)$。这一恒等式可对 p 求导，用 $\tan\psi$ 换元得到 $2/\sqrt{1+p^2}$，再由 $p\to\infty$ 固定常数。若 $h\ge3/5$，取 $\lambda=1$ 给 $Q>\cos(B/4)\ge\sqrt{4/5}$。故数值证书只须覆盖 $1/10\le h\le3/5$。

**不依赖计算机的替代下界。** 记 $R_0=1/h$、$z=\tan(B/2)=\sqrt{R_0^2-1}$。在 $0\le s\le1$ 用
$\sqrt{1+z^2s}\ge1+(R_0-1)s$。于是
$$
 z^2 D_\lambda\le
 (1-\lambda)^2 +[(1+\lambda^2)z^2-2\lambda(R_0-1)]s .
$$
对右侧用上面的对数积分式，得
$$
 Q_\lambda\ge \frac{z}{1-\lambda+\sqrt{z^2+(1-\lambda R_0)^2}} .
$$
取 $\lambda=\min(1,2h)$。若 $h\ge1/2$，下界为 $\sqrt{(1+h)/2}\ge\sqrt3/2$。若 $h<1/2$，下界为 $\sqrt{(1+h)/(1-h)}/(1+2h)$，对 h 的对数导数为 $(1-h^2)^{-1}-2/(1+2h)$，最小点 $h=(\sqrt3-1)/2$。根号割线在开区间严格，故所有带宽及步长有 $Q>\sqrt{3+2\sqrt3}/3$。下节把这个粗界提升至 (1)。

## 3　带符号的求积误差

令 $\theta=2\psi$，此处 $\theta$ 仅作求积角，与主定理的角变量区分。$x=\cos\theta$，$s=(1-x)/2$，$A=p^2+1/2$，$z=1/(2A)$，$b_0=2\lambda p/((1+\lambda^2)\sqrt A)$。除去常数，$-\log D_\lambda$ 等于
$$
 -\log(1-zx)-\log\bigl(1-b_0(1-zx)^{-1/2}\bigr).
$$
当 $\lambda<1$ 时 $0<z<1$，$b_0/\sqrt{1-z}=2\lambda/(1+\lambda^2)<1$。这给出在 $|x|\le1$ 绝对一致收敛的幂级数，其所有非常数系数非负。以 $N=64$，对角度平均采用两个离散均值，

- G 取 $\theta_j=(j+1/2)\pi/N$，$0\le j<N$，权为 $1/N$。
- L 取 $\theta_j=j\pi/N$，$0\le j<2N$，权为 $1/(2N)$，即合并重复余弦后的 Lobatto 权。

对奇次幂两者和连续平均全为零。对 $x^{2m}$，余弦展开为常数加 $\sum_{k=1}^m c_k\cos(2k\theta)$，其中 $c_k=2^{1-2m}\binom{2m}{m-k}$ 为递减正数。G 对该谐波在 $N\mid k$ 时给 $(-1)^{k/N}$，其余为零。故 G 减连续平均为从负项开始的交错和，不大于零。L 对所有这些倍频均给 1，其余为零，故 L 减连续平均不小于零。逐项求和并取指数，
$$
 \frac12\left(\prod_{j\in G}D_\lambda(p,s_j)\right)^{-1/(2N)}
 \le Q_\lambda
 \le \frac12\left(\prod_{j\in L}D_\lambda(p,s_j)\right)^{-1/(4N)}. \tag{3}
$$
$\lambda=1$ 时左边仍由连续极限成立，右边无须使用。该求积界没有未知余项。

## 4　整数证书

[certify.py](certify.py) 是 (1) 的全部有限计算，使用 Python 标准库整数运算。脚本中的试探点、求积阶数与选择规则是在探索计算后选定。所有不等式由重新计算检验，不使用探索阶段的浮点值作证明。以下列出可独立实现的检查步骤。

**角节点与区间。** 以 $T=10^{16}$ 为分母存端点。G 从 $\cos(\pi/2)=0$ 开始，L 从 $1,-1$ 开始，重复六次替换
$$
 x\mapsto\left\{\sqrt{(1+x)/2},-\sqrt{(1+x)/2}\right\}.
$$
这恰给 (3) 的两个余弦节点多重集。每次用整数平方根向下取整，向上端额外加 1，再与 $[-1,1]$ 取交。$s=(1-x)/2$ 以相同分母向外取整。对输入整数 $H=hT$，$pT$ 的下端为
$$
 \operatorname{isqrt}\left(\left\lfloor
        (TH)^2/(T^2-H^2)\right\rfloor\right),
$$
上端加 1。$p$ 随 h 递增，故可直接取 h 区间的两个端点。对固定 $\lambda\in[0,1]$，$D_\lambda$ 对 s 严格递增，因其导数 $1+\lambda^2-\lambda p/\sqrt{p^2+s}$ 为正。固定 s 后，$p-\lambda\sqrt{p^2+s}$ 对 p 单调不减。先用单调性求这个差的向外取整区间，再求平方区间，包含零时下界取零。故 G 在区间内的整项乘积上界和 L 在单点的乘积下界均有严格保证。脚本中 $D_\lambda$ 的分母为 $T^2$。

**全局下界。** 初始区间 $[1/10,3/5]$。设中点下取整为整数 m（单位 $1/T$），选择
$$
 \lambda T=\min(T,85112\,T/10^6+\lfloor205m/100\rfloor).
$$
这是一个可行试探参数，无需命中内根。令 $P_G$ 为 G 上各项 $T^2D_\lambda$ 整数上界的乘积。设 $b=88817795$、$d=10^8$，检验
$$
 P_G(2b)^{2N} < (Td)^{2N}.
$$
由 (3)，成立则区间内所有 h 都有 $Q>b/d$。否则在 m 处分为两个共享端点的闭区间继续检验，任何不能再分或检查失败的情况会中断证书。实得 10772 个通过的叶区间，最大深度 24。

**某个带宽的全参数上界。** 取 $h=0.318963$、$\lambda_c=0.738986$、$\lambda_\pm=\lambda_c\pm10^{-5}$。在三点分别用 (3) 对上下乘积做整数二分，得到下表，所有整数都应除以 $10^{13}$。

| $\lambda$ | $Q_\lambda$ 下界 | $Q_\lambda$ 上界 |
|---|---:|---:|
| $\lambda_-$ | 8881779602538 | 8881779602541 |
| $\lambda_c$ | 8881779602913 | 8881779602916 |
| $\lambda_+$ | 8881779602628 | 8881779602631 |

中间值严格大于两侧。因 $1/Q_\lambda$ 严格凸，其最小点在此区间内。记 F 为中心值的上界，E 为两侧下界的较小者。对右半区间，用左侧至中心的割线向右外推，得 $1/Q_\lambda\ge2/F-1/E$。左半区间相同，故
$$
 Q(B,1/2)\le FE/(2E-F)<88817797/10^8 .
$$
这一步控制了同一带宽的所有 $\lambda$，单独一个非最优候选无法作上界。与全局下界合并即证 (1)。

## 5　高斯与单位方盒的接口

指定核 $H(\xi)=e^{-9\xi^2/32}\sin(\xi/2)/(\xi/2)$ 时
$$
 N_H(B)=\frac\pi2\tan(B/4)
   \exp\!\left[-\tfrac98 E u^2+E\log(\sin u/u)\right] .
$$
第二帧引入的因子正是 $Q$。以 $E\log\sin u=\log\tan(B/4)$ 合并两者，得到
$$
 N_H(B)Q(B,t)=\frac\pi2\exp E\log
 \left(\frac{\sin^2u}{u}e^{-9u^2/8}
 \frac{\sin(2tu)}{|e^{2itu}-\lambda_*|}\right).
$$
再取 $a=(1-\lambda_*)/(1+\lambda_*)$，最后一个分式化为 $(1+a)\sin(tu)/\sqrt{a^2+\tan^2(tu)}$。这和 [R080 TRANSITION 式 (1)](../R080/TRANSITION.md) 精确相同，包含卷积前半亮、单位盒 sinc 与物面幅度。这里的 a 仅作标量代换，与主定理中的频响模权分开。
