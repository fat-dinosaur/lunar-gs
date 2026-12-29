# R301　固定共线三地址的精确上确界

新推论，待另行审查。沿用 [R292 的模型](../R292/LINE.md)。只对真世界和基线要求正且在共同的有限深度范围内，动作另按逐世界、逐点保护和误差判定。真世界可为任意非空族，闭包保留问题。固定地址和 $1\le\theta=\tau/r\le2$，**允许实例的动态范围任意大**。以下取长度单位 $r=1$，所有单址真轴深宽度至多 2。若有一处宽度等于 2，预算设为 $\theta$，逐点中点安全且直径给出独立半径恰为 1。

## 1　结论及为何要换基线

设 $A=aB+(1-a)C$ 严格位于两外端之间，$\alpha=\min(a,1-a)$。记

$$
H_a(x,y)=\frac{xy}{a y+(1-a)x},\qquad
c_*=\frac{\sqrt{\alpha^2+8\alpha}-\alpha}{2},\qquad \rho=2-c_* .
$$

**三地址固定时，所有合格实例中 $R/r$ 的上确界为**

$$
G_\alpha(\theta)=
\begin{cases}
4-\dfrac{(1-\alpha)\theta c}{c-\alpha\theta},\quad c=2-\theta,
                    &1\le\theta<\rho,\\[5pt]
\rho,              &\rho\le\theta\le2 .
\end{cases} \tag{1}
$$

例如等距三地址有 $\alpha=1/2$。$\theta=1$ 时上确界为 3，$\theta=4/3$ 和 2 时同为 $(9-\sqrt{17})/4$，约 1.2192。把 A 改到靠近 C 的十分之一处，$\theta=4/3$ 的上确界变成 $5/2$。这些都是无量纲最坏比值。固定 $\alpha$ 后，只有 $\theta=1$ 仍有 $G_\alpha=4-\theta$，其余预算严格小于该值。$\alpha\downarrow0$ 才能在其余各档逼近跨地址上界。

直观上，令 B、C 两条射线上各有一个世界能让旧值全对，会限制它们移动，迫使 A 承担剩余误差。改为 B、A 各有一个世界能让旧值全对，则剩余误差落在 C。A 是调和平均，反推外端 C 时，同一份误差能被放大。后者决定了式 (1) 的第一段。

## 2　下界，两个真世界足够

重标使 $a=\alpha$。两行真轴深的 B、C 分别取 $(2,2),(\varepsilon,4)$，$\varepsilon>0$ 充分小。A 对应 $2,v$，其中 $v=H_\alpha(\varepsilon,4)\to0$。基线取
$$
(B,C)=(2,\beta),\qquad
\beta=\frac{1-\alpha}{1/v-\alpha/2}.
$$
故 A 的基线恰为 $v$。每一例都为正、共线且动态范围有限，C 宽 2。任意可行误差限 $T$ 令 $s=\min(T,\theta)$。B 与 A 分别有一行基线正确，故动作满足
$$
B'\ge2-s,\quad A'\le v+s,\quad C'\ge4-T.
$$
对 $T<G_\alpha$ 有 $s<2$。于是必须有
$$
H_\alpha(2-s,4-T)\le v+s . \tag{2}
$$

令 $v=0$ 只用来计算分界。左端减右端随 $T$ 严格递减，$T\le\theta$ 时零点方程为 $(2-T)^2+\alpha(2-T)=2\alpha$。正根 $c_*\in(0,1)$。若 $\theta<\rho$，则 $H_\alpha(c,4-\theta)>\theta$，所以 $c>\alpha\theta$，在 $T>\theta$ 的零点正是式 (1) 第一段。$4-T=(1-\alpha)\theta c/(c-\alpha\theta)\ge\theta$，仅 $\theta=1$ 取等。因而 $1<G_\alpha\le3$。在 $T<G_\alpha$ 固定时，足够小的正 $\varepsilon$ 仍严格违反 (2)。所得为上确界下界，没有令实例含零深度。

**有限的最小反例。** 等距三点，$\theta=1,\varepsilon=1/10$，则 $v=8/41,\beta=4/39$。式 (2) 给 $C'\le49/33$，故 $R\ge83/33>2$。取 $B'=1,C'=49/33,A'=49/41$ 恰达该值。B、A 在其基线正确的行移动 1，在另一行的误差至多 1。C 介于基线与两个真值之间。由此排除「每个固定支持都有 $R/r\le2$」及「固定权后把 R292 的示例极限当上界」两种猜测。至多两处互异地址能直接插值独立动作，只有一行则 $r=0$。反例在地址数和真世界数上都最小。

## 3　如何将上界化为同一个不等式

设 $H=H_a,\ b=1-a$，记每址真轴深端点为 $l_i,h_i$。误差限 $T=G_\alpha$ 与保护相交后，动作在正半轴内满足
$$
L_i=h_i-\min(T,\sqrt{(h_i-z_i^0)^2+\theta^2}),\qquad
U_i=l_i+\min(T,\sqrt{(l_i-z_i^0)^2+\theta^2})
$$
所给的上下界，$z^0$ 为基线。端点式及化为三项关系的依据见[复核](README.md)。独立中点保证每个区间非空。只需排除
$$
H(L_B,L_C)>U_A,\qquad H(U_B,U_C)<L_A . \tag{3}
$$
左式只在两自变量均正时检查。若 $T>\theta$，所查方向的三个端点全由保护决定，则基线已排除该方向。否则取一个由误差限决定的端点，打平也算。各方向只需证明
$$
H(h_B-s,h_C-t)\le l_A+u,\qquad
H(l_B+s,l_C+t)\ge h_A-u                 \tag{4}
$$
中对应的一式。第一式同样只检查正自变量。$s,t,u$ 按 B、C、A 排列，取法如下。

- $T\le\theta$ 时全部取 $T$。
- $T>\theta$ 时所选端点取 $T$，其余两个取 $\theta$。未选的两端实际可走距离至少 $\theta$，故 (4) 足够。

下面统一记 $c=2-s,\ d=2-t,\ C_0=\max(c,d),\ D_0=\min(c,d)$。此处 $c$ 随位置而定。所有取法满足
$$
1\le s,t,u\le3,\qquad 0<C_0\le1,\quad -1\le D_0\le C_0,\qquad
H_\alpha(C_0,2+D_0)\le u. \tag{5}
$$
全部取 $T$，或仅 B、C 之一取 $T$ 时，末式正是分界等式。仅 A 取 $T$ 时令 $f(y)=H_\alpha(2-\theta,y)$。由 $f(4-T)=\theta$ 且 $y\ge4-T\ge\theta\ge2-\theta$ 时 $0<f'(y)\le1-\alpha<1$，得 $f(4-\theta)\le T$。

先记 (5) 的两个后果，交换 B、C 也成立。

1. 若 $d>0$ 则 $H(2+c,d)\le u$。较小深度 $d$ 分较小权最能增大均值，故先用 $H_\alpha(d,2+c)$。若 $d=C_0$，直接用 (5)。否则 $0<d=D_0<C_0=c$，两偏移不同，必为外端取 $T$，$u=\theta=2-C_0$。由 $H_\alpha(C_0,2)\le2-C_0$ 得 $(1-\alpha)C_0^2+4\alpha C_0\le4\alpha$。所以
$$
\frac1{H_\alpha(d,2+c)}-\frac1{H_\alpha(c,2+d)}
=(c-d)\left[\frac{\alpha}{cd}-\frac{1-\alpha}{(2+c)(2+d)}\right]\ge0.
$$
2. 若 $D_0\ge0$，则
$$
u\ge H_\alpha(C_0,2)=\frac{2C_0}{2\alpha+(1-\alpha)C_0}
 \ge\frac{2C_0}{1+\sqrt{\alpha}} . \tag{6}
$$

## 4　证明 (4) 第一式

设 $p=h_B-2,\ q=h_C-2$，交换外端及权重使 $p\ge q$。待证 $H(p+c,q+d)-l_A\le u$，只考虑 $p+c,q+d>0$。由真深度宽度不超过 2，可用
$$
l_A\ge0,\quad
l_A\ge H(p,q)\quad(q>0),\quad
l_A\ge H(p,q+2)-2\quad(p>0). \tag{7}
$$
最后一条取 C 最远世界。下文的 $H(p,0)=0$ 只是函数极限。

**若 $q<0$**，则 $d>0$。记 $y=q+2\in(t,2)$。若 $y\le2b$，则 $H(p+c,y-t)\le(y-t)/b\le1$。否则 $H(p_0,y)=2$ 对应 $p_0=2ay/(y-2b)\ge2$。$p\le p_0$ 时直接把第一项增至 $p_0$。$p\ge p_0$ 时用 (7) 末项，差 $H(p+c,y-t)-H(p,y)$ 对 $p$ 的导数符号等于 $-pt-yc$ 的符号，故非增。只需检验 $H(p_0+c,y-t)$。沿 $H(p_0,y)=2$，有 $p_0'=-(b/a)p_0^2/y^2$，故
$$
\frac{d}{dy}H(p_0+c,y-t)
=bH(p_0+c,y-t)^2
\left[\frac1{(y-t)^2}-\frac{p_0^2}{y^2(p_0+c)^2}\right]\ge0
$$
因为 $p_0t+yc\ge0$。取 $y=2$ 后用第 3 节后果 1。

**若 $q\ge0$**，令 $p_0=q+1+\sqrt{1+q(q+2)/b}\ge q+2$。直接相减有 $H(p_0,q+2)-H(p_0,q)=2$。当 $p\ge p_0$，仍用 (7) 末项，导数符号为 $-pt-(q+2)c\le0$。当 $q\le p\le p_0$，用 $H(p+c,q+d)-H(p,q)$，导数符号为 $pd-qc$。若 $d\ge0$，最大值在端点。若 $d<0$ 则 $c>0$，导数非正。左端 $p=q$ 时差至多 $\max(c,d)$，若正性要求左端退至 $p+c\downarrow0$，差至多 0。$q=p=0$ 用连续极限。因此两段都只剩 $p=p_0$ 待证。

**交点处。** 写 $m=H(p_0,q)$，直接代入可得 $q=w-1,\ p_0=m+q+2$，其中 $w=\sqrt{1+b m(m+2)}$。令 $e=2+c-d$，$Y=q+d$。要证 $H(Y+m+e,Y)\le m+u$。乘正分母得
$$
J(m)=-Y^2+(u-e)Y+b(m+u)(m+e)\ge0.
$$
在 $m=0$，若 $d>0$ 则用第 3 节后果 1。若 $d\le0$，只从使 $Y=0$ 的非负 $m$ 开始，直接代入 $J$ 非负。又
$$
J'(m)=(u-c-d) w' + b(u+c-d),\qquad b\le w'=\frac{b(m+1)}w\le\sqrt b.
$$
若 $u\ge c+d$，则 $J'\ge2b(u-d)\ge0$。否则 $c,d>0$，由 (6) 及 $b\ge\alpha$，
$$
J'\ge\sqrt b\,[(1+\sqrt b)(u-d)-(1-\sqrt b)c]\ge0.
$$
第一式得证。

## 5　证明 (4) 第二式

在 $(l_B+s,l_C+t)$ 处记偏导为 $P,Q$。调和均值的切平面在全域上方。事实上 $P=aH^2/x^2,\ Q=bH^2/y^2$，$\sqrt{aP}+\sqrt{bQ}=1$，柯西不等式给任意正 $X,Y$ 有 $PX+QY\ge H(X,Y)$，切点取等。分别取 A 最远、B 最近、C 最近的三个真世界，用宽度至多 2 得
$$
h_A-H(l_B+s,l_C+t)
 \le cP+dQ+\min(0,2-2P,2-2Q).
$$
若有负偏移，丢掉该项，余项连同惩罚至多 $C_0\le1$。两偏移非负时，若 $P>1$，用 $cP+2-2P\le c$，且 $Q\le(1-\sqrt a)^2/b$。另一方向相同。若 $P,Q\le1$，则 $v=\sqrt{aP}$ 位于 $[1-\sqrt b,\sqrt a]$，$P+Q=v^2/a+(1-v)^2/b$ 的最大值在端点。三种情形上式均不超过 $2C_0/(1+\sqrt{\alpha})\le u$。第二式得证。这样两方向全部通过，完成式 (1) 的证明。

## 6　超过三点时

给定有序互异地址 $x_0<\cdots<x_n$，$n\ge2$。令 $\alpha_{\rm all}$ 为每个三点组较小重心权的最小值，$\alpha_{\rm end}=\min(x_1-x_0,x_n-x_{n-1})/(x_n-x_0)$。则
$$
G_{\alpha_{\rm end}}(\theta)
\ \le\ \sup R/r\ \le\
G_{\alpha_{\rm all}}(\theta).
$$
上界对每个三元组使用同一全局归一，证明只用宽度上限 2。$G_\alpha$ 随 $\alpha$ 非增，因为 (2) 在 $v=0$ 时给较小自变量增加权重只会降低调和均值。检验全部三元组足够，见[复核](README.md)。下界用全局两端作 B、C，把靠近 C 的相邻点作 A，必要时反向排序。第 2 节的两真行及基线向内部插值均正，第一行恒为 2，第二行落在 $[\varepsilon,4]$，故所有新点真宽仍至多 2。任一全局动作也满足原三点下界。

等距 $n+1$ 点时两权均为 $1/n$，因而精确。$\theta=1$ 时任意至少三点的有限共线支持都精确为 3。只有一两处互异地址则为 1。内部短间距可让两权不同，例如 $0,100,101,201$ 分别为 $1/101,100/201$。若在 $0,100,101$ 上以 B 为 0、C 为 101 构造第二行，逆深度向右延长到 201 为 $(201/4-100/\varepsilon)/101<0$（$\varepsilon$ 小）。第四点已足以否定把该三点证人直接外推。这个失败没有判定上下界不等时全支持的精确值。
