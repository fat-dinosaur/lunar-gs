# 全带宽下界　用全周期成本补回切片损失

本节不要求 $(B/2)\tan(B/2)>1$。对每个固定 $0<B<\pi$，$\epsilon=q^R$，任意单位方向及 $0<t<1/2$，证明

$$
M_R\ \ge\ \epsilon\left(\|v\|_1\log R-O_B(1+\log\log(R+2))\right).
\tag{1}
$$

结合 [圆盘上界](DISK.md) 即得任意固定正 t 时极限为 $\|v\|_1$。下界甚至只用总变差充分小的频域测度。以下反射坐标后令两个方向分量非负。

## 1　明确优化的对偶与测量预算

在闭圆盘 $\mathcal B$ 上取实带符号测度 $\mu$，置 $J(z)=\int\sin(\xi\cdot z)d\mu(\xi)$，
$E(z)=-\int\tan(tv\cdot\xi/2)\cos(\xi\cdot z)d\mu(\xi)$。取两光学场 $1/2+E\pm J$，首帧、次帧差都为 $2J$，第一世界的方向导数为 $\int v\cdot\xi\,d\mu$。选固定总变差预算 $c_B>0$，至多为圆盘上最小光学传递率除以 $2(1+\tan(B/4))$，即可将两积分的被积系数直接除以传递率，物面依旧在 $[0,1]$。任何更小的固定正预算也可。窗内要求 $|J(n,m)|\le\epsilon$，等价于允许两世界各取预算内的中点误差。

记 $\mathcal I=[-R,R]^2\cap\mathbb Z^2$。同 [R071 一维对偶](../R071/LOWER.md)，Hahn–Banach 在 $C(\mathcal B)\oplus\mathbb R^{\mathcal I}$ 上按 $c_B\|\cdot\|_\infty+\epsilon\|\cdot\|_1$ 求到线性子空间的距离，得到

$$
M_R\ \ge\
\inf_{P=\sum_{(n,m)\in\mathcal I} a_{nm}\sin(nx+my)}
\left(c_B\|v_1x+v_2y-P\|_{\mathcal B}+\epsilon\sum|a_{nm}|\right).
\tag{2}
$$

实系数且允许冗余，不要求唯一表示。右式恰是这个测度子类的最大方向导数，因消去配对所需的有限维泛函系数就是 $\mu$ 的各正弦矩。若要有限表示，将各矩与方向导数同时列入有限向量，取正负采样向量和零的凸包即可保全全部约束。没有给两个轴各用一遍独立的样本误差。

只需检查 (2) 中目标不超过 $2\epsilon\log R$ 的多项式，否则 (1) 已成立。这样的 P 同时满足全周期成本 $A=\sum|a_{nm}|\le2\log R$ 和圆盘误差 $\le C_B\epsilon\log R$。分别取对 x 奇对 y 偶、对 x 偶对 y 奇的部分，

$$
P_1(x,y)=\sum a_{nm}\sin(nx)\cos(my),\qquad
P_2(x,y)=\sum a_{nm}\cos(nx)\sin(my).
$$

它们在圆盘上分别以相同误差逼近 $v_1x,v_2y$。下面将用到全局界和圆盘界这两个条件。

## 2　关键外推引理

设 $0<u<u_0$，$b=\sqrt{B^2-u^2}$，$Q(x)=P_1(x,u)$。对 $[0,b]$ 的带内误差至多 $C_B q^R\log R$，在全实轴上 $|Q|\le A$。则存在仅依赖 B 的 $u_0,c,C>0$，当 $R u^2\ge1$ 时

$$
|Q(\pi-u)-v_1(\pi-u)|\le C(1+\log R)e^{-c R u^2}.
\tag{3}
$$

先构造比较多项式。令 $P_*^b$ 为 [R071 下界](../R071/LOWER.md) 普通正弦截断，即展开 $x/\sin x$ 在 $\cos x\in[\cos b,1]$ 上的 Chebyshev 级数，截至 $R-1$ 再乘 $\sin x$。由 [R071 的系数与变差引理](../R071/UPPER.md)，全周期模 $O_B(1)$，带内误差 $O_B(q_b^R)$，其中 $q_b=\tan^2(b/4)\le q$。在 $x=\pi-u$ 处误差至多 $C e^{-cRu^2}/(\sqrt R\,u)$。这里 b 位于 B 附近的紧区间，可以统一取常数。

记 $L_b=\sin^2(b/2)$，
$$
g_b(z)=\operatorname{arcosh}\frac{\cos z+1-L_b}{L_b},\qquad
\gamma_b=g_b(0)=-\log q_b,\qquad \gamma=-\log q .
$$

在固定复圆盘 $|z|\le r_0$ 上选取实端为正的解析分支，$\Re g_b>0$。缩小 $r_0,u_0$，可令 $u_0<r_0/2$，且有固定 $a,d,D>0$ 满足

$$
a s^2\le\gamma_b-g_b(s)\le d s^2\quad (s\text{ 实},\ |s|\le r_0),
\qquad 0\le\gamma_b-\gamma\le D u^2 .
\tag{4}
$$

这由二次 Taylor 展开和 $B-b=O_B(u^2)$ 得到。**仅用带内界在横频 u 上外推会多付 $\exp(D R u^2)$，符号不一定有利。** 为此再利用全周期界。

令 $G(x)=(Q(x)-v_1 P_*^b(x))\sin x$，是 $\cos x$ 的至多 $R+1$ 次普通多项式。置 $N=R+1$，

$$
F(z)=G(\pi-z)\,e^{-N g_b(z)} .
$$

在 $|z|\le r_0$ 上有 $|F|\le C\epsilon(1+\log R)$。这是复 Chebyshev 外推的直接形式。将 G 的自变量换为 $s=(\cos x-1+L_b)/L_b$，得在 $[-1,1]$ 上有该界的多项式 $G_0(s)$。则 $\zeta^N G_0(-(\zeta+\zeta^{-1})/2)$ 在单位盘解析且边界有同一界。取 $\zeta=e^{-g_b(z)}$ 即可。

另一方面，在小实区间 $|s|\le\theta u$，由全轴成本和 (4) 有

$$
|F(s)|\le C u(1+\log R)e^{-N\gamma_b+N d\theta^2u^2}.
\tag{5}
$$

这里乘 $\sin x$ 可以保留一个 u。选定 $0<\theta<1$ 使 $d\theta^2<a/4$。将 F 在零点作 K 次 Taylor 截断，$K=\lceil\lambda N u^2\rceil$。在 $|z|\le u$ 上，余项不超过
$C\epsilon(1+\log R)(u/r_0)^{K+1}$。实多项式从 $[-\theta u,\theta u]$ 外推至 u 至多放大 $J^K$，$J=2/\theta$，可由同样的单位盘论证得到。于是

$$
|F(u)|\le C(1+\log R)J^K
\left[
u e^{-N\gamma_b+N d\theta^2 u^2}
+\epsilon(u/r_0)^{K+1}
\right].
$$

取固定 $\lambda>0$ 使 $\lambda\log J<a/4$，再把 $u_0$ 缩至 $\lambda\log(r_0/(J u_0))>D+1$。乘回 $e^{Ng_b(u)}/\sin u$，第一项由 (4) 至多 $C(1+\log R)e^{-aNu^2/2}$。第二项用 $\epsilon e^{N\gamma_b}\le C_B e^{DNu^2}$，以及多出的一次 $u/r_0$ 抵消分母，至多 $C(1+\log R)e^{-Nu^2}$。再加回普通截断尾项即得 (3)。相同证明给 $P_2(u,\pi-u)$ 的估计。整个引理允许 D 大于 a，因而没有角带宽门槛。

## 3　两条外推轨道合用同一份成本

取固定小 $u_0$ 如前，$\phi(u)=(1-|u|/u_0)_+$，在 $[-\pi,\pi]$ 上作周期延拓。对整数 k 及 $0<h<u_0$ 令

$$
A_h(k)=\frac1\pi\int_h^{u_0}\phi(u)\sin(ku)\cot(u/2)\,du.
$$

有 $|A_h(k)|\le1$。只证 $k>0$。当 $h=0$，三角帐篷的复 Fourier 系数非负、对称且和为 1，这也可由宽度 $u_0$ 的中心盒自卷积看出。用 $\int_0^\pi\sin(ju)\cot(u/2)du=\pi\,\operatorname{sgn}(j)$ 和积化和差，得 $0\le A_0(k)\le1$。当 $kh\le\pi/2$，去掉的首段非负且归一化前至多 $2kh\le\pi$。当 $kh>\pi/2$，对递减权直接用正弦积分的 Dirichlet 界，归一化前至多 $2\cot(h/2)/k\le4/(kh)<\pi$。这证明了断言。

因此对所有整数 n,m，由 [扇区恒等式](SECTORS.md) 得

$$
\begin{aligned}
&\left|\frac1\pi\int_h^{u_0}\phi(u)\cot(u/2)
\big[\sin(n(\pi-u))\cos(mu)+\cos(nu)\sin(m(\pi-u))\big]du\right|\\
&\hspace{25mm}\le \max\big(|A_h(n+m)|,|A_h(n-m)|\big)\le1 .
\end{aligned}
$$

这里两个正弦矩都来自同一个 $(n,m)$，没有按两份预算相加。乘 $a_{nm}$ 求和即得

$$
A\ge\frac1\pi\int_h^{u_0}\phi(u)\cot(u/2)
[P_1(\pi-u,u)+P_2(u,\pi-u)]\,du.
$$

令 $Rh^2=C'(1+\log(1+\log R))$，取 $C'$ 足够大。由 (3)，以目标值代换两项的积分误差为 $O_B(1)$，只需对 $(1+\log R)e^{-cRu^2}/u$ 换元 $s=Ru^2$ 积分。主项为

$$
\frac{\|v\|_1}{\pi}\int_h^{u_0}\phi(u)(\pi-u)\cot(u/2)\,du
=2\|v\|_1\log(1/h)+O_B(1).
$$

从而 $A\ge\|v\|_1\log R-O_B(1+\log(1+\log(1+\log R)))$。这已经强于 (1)。代回 (2) 完成全带宽下界。
