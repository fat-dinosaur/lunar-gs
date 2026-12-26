# R070　步长也变小时，三种问题的根极限

[原命题](../../../01_基础知识/bandlimited_upper/README.md)固定带宽 B、方向 v 和半步长 t。这里独立考察 $R\to\infty$ 时 v 和 t 都允许随 R 改变的加强版。这是审稿中的新推导，仍需独立复核。只谈首帧中心真实方向导数，第一、第二帧每一标量各允许误差 $\varepsilon$，两种解释共享观测。半径 B 的频谱球、核、辐射范围与整数方窗均同原题。

## 结论

固定 $0<B<\pi$，$d=1,2$，$q=\tan^2(B/4)$。以下各行用相同的符号 $M$ 表示本行允许的 $|\partial_v F(0)|$ 的上确界，$\|v\|_2=1$。设 $p$ 由表指定。

|两个假设的位移|两光学场|范围|p|
|---|---|---|---:|
|$tv,-tv$|允许不同，原题|$0<t<1/2$|0|
|$tv,-tv$|强制相同|$0<t<1/2$|2|
|$2tv,0$|允许不同或强制相同，导数取运动世界 F|$0<t\le1/4$|1|

有只依赖 B 与维数的正常数 c、C，使任意 $R\ge1$、任意允许的 $v,t,\varepsilon$ 都满足
$$
c\max\left\{\frac{t^p q^R}{(R+2)^2},\min(1,\varepsilon/t)\right\}
\ \le M\ \le\
C\min\bigl\{1,(R+1)t^p q^R+R^d\varepsilon/t\bigr\}.
\tag{1}
$$
第一、第三行的下界还可把分母换成 $\sqrt{R+1}$。这些估计对**全部方向和步长一致**，没有把 $t^{-1}$ 藏进常数。

因此 $M^{1/R}$ 和
$$
\max\{q\,t^{p/R},\ \min(1,\varepsilon/t)^{1/R}\}
\tag{2}
$$
之差一致趋于零。$\varepsilon=0$ 时原题即使 t 超指数缩小，方向任意旋转，仍有根极限 q。同场时若 $t^{1/R}\to\tau$ 则根极限为 $q\tau^2$，第三行为 $q\tau$。例如 $t=4^{-R}$ 时三行依次为 $q,q/16,q/4$。有噪时还要和截断后的相对噪声根率取大。若 t 与噪声的根率都为零，不能以 $0/0$ 替代实际比值。若各项无极限，(2) 仍可逐序列使用。

## 一、消去上界中的假性奇点

先给出用到的局部估计。记 $s=v\cdot\xi$，$\|p\|_{\rm abs}$ 表示将各坐标替为 $\xi_j=2\arcsin z_j$ 后乘子的绝对幂系数总和。对任何此范数有限的乘子 P，若带宽方盒内的场 H 全域模至多 A，在窗内格点模至多 b，则
$$
|(P H)(0)|\le C_B \|P\|_{\rm abs}\,[A(R+1)q^R+bR^d].
\tag{3}
$$
这里写 $PH$ 表示对 H 施加傅里叶乘子。式 (3) 按[上界证明](../../../01_基础知识/bandlimited_upper/RATE.md)第二至四节逐乘子应用，先按坐标奇偶提出正弦，再作张量 Chebyshev 截断。高频指标的余项只乘 A，保留项的读数误差只乘 b。详见[复核](README.md)。该估计允许复数乘子和分布频谱。

令 $m=s/(2\sin(ts))$，零超平面按极限定义。由于 $\|s\|_{\rm abs}\le \pi\sqrt2=:D$，$tD\le\pi/\sqrt2<\pi$，利用偶幂级数在此收敛，有
$$
\|m\|_{\rm abs}=O(1/t),\quad
\|m-1/(2t)\|_{\rm abs}=O(t),\quad
\|1-e^{-its}\|_{\rm abs}\le tD e^{tD}.
$$
第二式可直接由 $(x/\sin x-1)/x^2$ 在 $D/2$ 的绝对系数和得到。三式均与方向无关。任一光学场的梯度模不超过 $L_0=1/(0.75\sqrt{2\pi})$。记
$$
D_0=F-G,\qquad E=F(\cdot+a)-G(\cdot+b),\qquad U=E-D_0.
$$
两个差场窗内分别至多 $2\varepsilon$。表中三行均有 $\|U\|_\infty\le2L_0t$，窗内样点至多 $4\varepsilon$。

- 第一行用恒等式 $\partial_v F=mU+m(1-e^{-its})D_0$。第一项在 (3) 中的 $1/t$ 被全域模的 t 消去，第二项的乘子范数为 $O(1)$。不需要 $U(0)=0$。把两个乘子同乘 $e^{ix\cdot\xi}$，在任意固定内区仍得同阶界。
- 第二行 $D_0=0$，$|U(0)|\le 2\varepsilon$。写 $\partial_v F(0)=U(0)/(2t)+[(m-1/(2t))U](0)$。后项的乘子和场全域模分别为 $O(t)$，得到 $t^2$。这一步针对中心或有同样窗的整数点，不能直接平移到任意非整数点。
- 第三行 $U=F(\cdot+2tv)-F$，G 完全消去。写 $\partial_v F(0)=U(0)/(2t)+[(e^{-its}m-1/(2t))U](0)$，剩余乘子为 $O(1)$。因此保留一个 t。

三个上界都可用 $L_0$ 封顶。这证明 (1) 的右式。第二行另有简易自检，精确同像使 $[F(tv)-F(-tv)]/(2t)=0$，故中心方向导数至多 $t^2\|\partial_v^3F\|_\infty/6$。第三行同理至多 $t\|\partial_v^2F\|_\infty$。这两个自检尚未计入窗宽的额外衰减。

## 二、两世界的主构造

反射并置换坐标后，记 $v_j=\|v\|_\infty\ge1/\sqrt2,\ \delta=tv_j$。使用一维频率和原文的带符号平均，但改变项数及被积函数。置
$$
N=R+1,\quad L=\sin^2(B/2),\quad u_k=L\cos^2(\pi k/(2N)),\quad
\mathcal D[g]=\frac1{2N}\sum_{k=0}^{2N-1}(-1)^k g(u_k),
\qquad \xi=2\arcsin\sqrt u .
$$
$\mathcal D$ 的总变差不超过 1，消去次数 $<N$ 的多项式，对所有 $u^l$ 非负。令 $a_*=H(B)\cot(B/2)/2$，$H(\xi)=e^{-9\xi^2/32}\operatorname{sinc}(\xi/2)$。取两个光学场
$$
\begin{aligned}
F(x)&=\tfrac12+a_*\mathcal D\!\left[
\frac{u}{\sin\xi}\{\sin(\xi x_j)-\tan(\delta\xi/2)\cos(\xi x_j)\}\right],\\
G(x)&=\tfrac12+a_*\mathcal D\!\left[
\frac{u}{\sin\xi}\{-\sin(\xi x_j)-\tan(\delta\xi/2)\cos(\xi x_j)\}\right].
\end{aligned}
$$
零频项为零。每项除以 $H(\xi)$ 即得到可实现的辐射调制。因为 $u/\sin\xi=\tfrac12\tan(\xi/2)$，括号幅度至多 $\sqrt2$，辐射偏离半亮至多 $\sqrt2/4$。两场连续且只用球内一条轴上的频率。

记 $J=a_*\mathcal D[u\sin(\xi x_j)/\sin\xi]$。对任意整数 $|n_j|\le R$，$\sin(n_j\xi)/\sin\xi$ 是 $\cos\xi=1-2u$ 的至多 $|n_j|-1$ 次多项式或零。乘 u 后仍低于 N，故 $J(n)=0$。平移后按 $\cos z+\tan(z/2)\sin z=1$ 合并，有**全域恒等式**
$$
F(x)-G(x)=F(x+tv)-G(x-tv)=2J(x).
$$
因此双帧在整数窗内完全同像。首帧导数为
$$
\partial_v F(0)=a_*v_j\mathcal D[u\xi/\sin\xi].
\tag{4}
$$
右端没有 t。隐藏导数来自两场反号的奇部，公共偶部承担两次采样间的相位补偿。这也说明第一行的统一下界无法由强制同场的构造代替。

## 三、第三行的同场构造

取上节的 N 和坐标。令 $c_*=H(B)\delta\cos(B/2)/2$，取 $F=G$，光学场为
$$
F(x)=\tfrac12+c_*\mathcal D\!\left[
\frac{u\cos(\xi(x_j-\delta))}{\sin\xi\sin(\delta\xi)}
\right].
$$
零频项按极限 $1/(4\delta)$ 定义。由 $u/\sin\xi\le \xi/(4\cos(B/2))$、$\sin(\delta\xi)\ge2\delta\xi/\pi$，反滤波后偏离半亮不超过 $\pi/16$。两帧差为 $-2c_*\mathcal D[u\sin(\xi x_j)/\sin\xi]$，同样在整个整数窗消失。中心导数恰为 $c_*v_j\mathcal D[u\xi/\sin\xi]$，相对 (4) 增加一个 t 的因子。

## 四、正下界与噪声

由正系数逐项比较，
$$
\frac{u\xi}{\sin\xi}
=u\frac{\arcsin\sqrt u}{\sqrt u}(1-u)^{-1/2}
\ \succeq\ u(1-u)^{-1/2}.
$$
右式 $u^{l+1}$ 的系数 $\binom{2l}l4^{-l}\ge1/(2\sqrt{l+1})$，因为对 $l\ge1$ 从 $1/2$ 起相邻比为 $(2l+1)/(2l+2)\ge\sqrt{l/(l+1)}$。取 $s=1-1/N$。由 $(l+1)s^{2l}\le\sum_{k=0}^l s^k\le N$ 知上述系数至少 $s^l/(2\sqrt N)$。故
$$
\mathcal D[u\xi/\sin\xi]\ge \frac1{2\sqrt N}\mathcal D[u/(1-su)]
\ge \frac{Q(sL)^N}{2\sqrt N}\ge \frac{4^{-1/\cos(B/2)}q^N}{2\sqrt N},
\quad Q(y)=\frac{1-\sqrt{1-y}}{1+\sqrt{1-y}} .
$$
中间不等号来自[原离散余弦和](../../../01_基础知识/bandlimited_upper/LOWER.md)。最后一项用 $d\log Q(y)/d\log y=1/\sqrt{1-y}$ 积分和 $s^N\ge1/4$。因此第一与第三行均有声称的较强下界。第二行直接采用原文 $N=R+2$ 同场正弦下界，$\delta^2\ge t^2/2$，同样的对数不等式给出 $c_B t^2q^R/(R+2)^2$。

三行都可另取同一光学场 $1/2+\alpha\sin(Bv\cdot x)$。取 $\alpha=\min(H_v/2,\varepsilon/\sin(Bt))$，$H_v=\prod H(Bv_j)\ge H(B)^d>0$。两个次帧值之差逐点至多 $2\alpha\sin(Bt)$，可取其中点为观测。故另有 $|\partial_v F(0)|=B\alpha\ge\min(BH(B)^d/2,\varepsilon/t)$，完成 (1)。不要把此下界解释成任意给定观测都有歧义。
