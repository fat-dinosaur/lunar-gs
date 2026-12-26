# 一条过最优点的试探曲线

这是独立于 [R098 求积证书](../R098/RATIO.md) 的充分判据。这里先给数学归约，末节列出还须做的有限检查。只讨论文中无量纲比值。记 $E$ 为 $[0,\pi/2]$ 上对 $\psi$ 的均匀平均，$\omega=2\arctan(\tan(B/2)\sin\psi)$。

## 1　把外层步长固定

令 $\tau=t\omega$，$C=\cos\tau$，$U=1-2\lambda C+\lambda^2$，$Q_\lambda=\exp E\log(\sin\tau/\sqrt U)$，$Q=\max_{0\le\lambda\le1}Q_\lambda$。在带宽、步长的正内点邻域，$\sin\tau/\sqrt U$ 介于 $\sin\tau/2$ 与 1 之间，故对数可用常数加 $|\log\sin\psi|$ 控制。尤其 $\lambda=1$ 不妨碍连续性。

在任一固定 $0<B<\pi$ 上，$Q$ 对 $0<t\le1/2$ 严格递减。证明可绕开内根区和边界区的切换次数。固定 $\lambda$ 时
$$
 \partial_t\log Q_\lambda
 =E\frac{C-\lambda}{U}\frac{\omega(1-\lambda C)}{\sin\tau}.
$$
因为 $(C-\lambda)^2\le U$ 且 $(1-\lambda C)^2\le U$，被积导数统一有界于 $\omega/\sin\tau$，局部有界且积分连续。内点最大者满足 $E[(C-\lambda)/U]=0$。第二因子是 $\tau/\sin\tau$ 和 $(1-\lambda\cos\tau)/t$ 的乘积，随 $\tau$ 严增。减去它在 $\arccos\lambda$ 的值，得到严格负的平均。$\lambda=0$ 的向右导数 $E C>0$ 排除该端，$\lambda=1$ 时直接对 $E\log\cos(\tau/2)$ 求导也严格负。

任取正步长闭子区间，最优对的集合紧，故上述偏导在最优对及某固定邻域一致小于一个负常数。任取足够短的小段，固定右端最优参数比较两端，最优值严格下降。拼接即可。这样无需先假定内层最优者唯一。

## 2　更换内参数并消去对数奇点

以下固定 $t=1/2$，用
$$
 h=\cos(B/2),\quad p=h/\sqrt{1-h^2},\quad s=\sin^2\psi,\quad C=p/\sqrt{p^2+s},
 \quad d=\frac{1-\lambda^2}{1+\lambda^2},\quad a=\sqrt{1-d^2}=\frac{2\lambda}{1+\lambda^2}.
$$
内层 $d$ 从 0 到 1 包含两端。用 $(1-aC)(1+aC)=(s+p^2 d^2)/(s+p^2)$，以及
$E\log(1+x^2/s)=2\operatorname{asinh}x$ 对 $x\ge0$ 成立，得到
$$
 F(h,d)=2\log Q_\lambda
 =\log\frac{1+d}{2}+E\log(1+aC)-2\operatorname{asinh}(pd). \tag{1}
$$
积分恒等式可对 $x>0$ 求导。代 $y=\tan\psi$ 得 $E[1/(x^2+s)]=1/(x\sqrt{1+x^2})$，由零点处支配收敛固定常数。这个代换也给 $E C^2=h$。

记 $D=\sqrt{1-a^2h^2}$，则
$$
 F_d=\frac1{1+d}-\frac d a E\frac C{1+aC}-\frac{2h}D,\qquad
 F_{dd}=-\frac1{(1+d)^2}-E\frac C{a^3(1+aC)}
 -\frac{d^2}{a^2}E\frac{C^2}{(1+aC)^2}
 +\frac{2d h^3}{D^3}.
$$
在整个 $0.31\le h\le0.33,\ 0<d<1$，有 $D>0.94$，正项小于 $1/4$，所以 $F$ 对 $d$ 严格凹。此处只需在这段带宽附近证明内层唯一性。

## 3　沿 $pd=k$ 求导

取 $M_j=E C^j$，$\mu=M_1$。沿 $pd=k$ 的对数导数算子为 $\mathcal L=h(1-h^2)\partial_h-d\partial_d$。由于 $\mathcal L C=C(1-C^2)$、$\mathcal La=d^2/a$，得到
$$
 \mathcal L\log(1+aC)=C/a-C^2,\qquad
 g=\mathcal L F=\mu/a-h-d/(1+d). \tag{2}
$$
再求一次导，利用 $M_3\le M_2=h$ 得
$$
 \mathcal L g=\frac{\mu-M_3}a-\frac{\mu d^2}{a^3}-h(1-h^2)+\frac d{(1+d)^2}
 \ \ge\ \frac{\mu-h}a-\frac{\mu d^2}{a^3}-h(1-h^2)+\frac d{(1+d)^2}. \tag{3}
$$
只要找到 $(h_*,d_*)$ 同时满足 $F_d=g=0$，处在上述严格凹带内，且沿穿过它的曲线 $g$ 左负右正，就能夹出唯一的全域最优带宽。对每个非中心带宽，只试这一条曲线就给出比中心更大的值。在中心则由严格凹性保证所有内参数都不能给出更大的值。此论证不把任意内层试探值当上界。

### 局部根的存在与定位

取
$$
 h_0=0.318962660806235293262234807829,\quad
 d_0=0.293577151524781422651863836599,\quad r=10^{-27}.
$$
在 $[0.31,0.33]\times[0.29,0.30]$ 内，$a>0.95$，$D>0.94$，$0\le C_h=C(1-C^2)/(h(1-h^2))<4$。直接代入可得
$$
 F_{dd}<-1/2,\quad
 -4<F_{dh}=-\frac d a E\frac{C_h}{(1+aC)^2}-\frac2{D^3}<0,\quad
 g_d=\mu d/a^3-1/(1+d)^2<0 .
$$
另有 $|F_d|<2$（一正项小于 1，负项绝对值之和小于 2），$|F_h|<6$，其中 $F_h=E[aC_h/(1+aC)]-2d/((1-h^2)D)$。

若 $|F_d(h_0,d_0)|<r$ 且 $g(h_0-r,d_0)<0<g(h_0+r,d_0)$，则在 $h_0\pm r$ 范围，$|F_d(h,d_0)|<5r$。于是 $d_0\pm16r$ 两侧导数异号，存在唯一连续内根 $d(h)$，且它严格递减。为保证 $g$ 在两端沿内根仍异号，还检查
$$
 F_d(h_0-r,d_0)>0>F_d(h_0+r,d_0).
$$
左右内根就分别高于、低于 $d_0$，由 $g_d<0$ 得到所需异号。介值定理给出联合零点，且
$|F(h_*,d_*)-F(h_0,d_0)|<38r$。该定位无需反演接近奇异的联立矩阵。

### 全域判据

对 $h\le0.115$ 试 $d=1$，由 (1) 得 $Q\ge\sqrt{(1-h)/(1+h)}>0.89$。对 $h\ge0.6$ 试 $d=0$，得 $Q\ge\sqrt{(1+h)/2}>0.89$。中间只需核查小框映出的 $k$ 在 $[0.09880,0.09881]$ 内，且对整个 k 区间有以下结论。

- $0.115\le h\le0.315$ 时 $g<0$。
- $0.315\le h\le0.325$ 时 (3) 的右端严格正。
- $0.325\le h\le0.6$ 时 $g>0$。

三段都须有 $0<d=k/p<1$。联合零点在中段，故 $g$ 在它两侧分别严格负、正。若中心上界小于 0.89，则两条尾段也严格排除，所有最优参数唯一。

## 4　如何不用角节点核算

$\mu$ 随 $h$ 单调增，且 $\mu=h/\operatorname{AGM}(1,h)$。为证后式，记
$I(A,B)=\int_0^\infty [(x^2+A^2)(x^2+B^2)]^{-1/2}dx$。换 $y=(x-AB/x)/2$，则 $dy/\sqrt{y^2+AB}=dx/x$，$\sqrt{y^2+(A+B)^2/4}=\sqrt{(x^2+A^2)(x^2+B^2)}/(2x)$。由偶性 $I(A,B)=I((A+B)/2,\sqrt{AB})$。迭代上下端夹至同一值 $b$，极限 $I(b,b)=\pi/(2b)$。在 $I(1,h)$ 中取 $x=\tan\psi$ 并整理即得 $\mu$。所以有限步就给有向包围。

求中心 $F,F_d$ 时写 $z=(1-aC)/2\in[0,1/2]$。用 $pd/\sqrt{1+p^2d^2}=dh/D$，有
$$
 F=\log(1+d)-2\operatorname{atanh}(dh/D)-\sum_{n\ge1}E z^n/n,\quad
 F_d=\frac1{1+d}-\frac{2h}D-\frac d{a^2}\left(1-\frac12\sum_{n\ge0}E z^n\right).
$$
截到 $n=N$ 后两和的余项分别在 $[0,2^{-N}/(N+1)]$ 和 $[0,2^{-N}]$。二项式给 $E z^n=2^{-n}\sum_{j=0}^n\binom nj(-a)^jM_j$。初值 $M_0=1,M_2=h$，对 $j=1,3$ 用
$$
 M_j=\sum_{m\ge0}t_m,\qquad t_0=h^j,\quad
 t_{m+1}=t_m(1-h^2)\frac{(j+2m)(1+2m)}{4(m+1)^2}.
$$
这由 $C=h(1-(1-h^2)\cos^2\psi)^{-1/2}$ 展开并用分部积分求偶次余弦平均得到。两种 j 的比值至多 $1-h^2$，截断后余项至多首漏项除以 $h^2$。对 $j\ge2$，把 $\sin\psi\cos\psi\,C^j$ 的导数积分为零，消去 $s=p^2(C^{-2}-1)$，即得
$$
 jM_{j+2}=(j-1)(1+h^2)M_j-(j-2)h^2 M_{j-2}.
$$
所有对数均用 $\log x=2\operatorname{atanh}((x-1)/(x+1))$，奇次幂尾项用首漏项绝对值除以 $1-v^2$ 界定，其中 $v$ 为 atanh 自变量。判定 $q_-<Q_*<q_+$ 时直接比较 $2\log q_\pm$ 与中心 F 包围再向外加 $38r$。中心参数、试探 k 范围、分段点和候选末位来自探索，证明只依赖上述有向不等式通过。
