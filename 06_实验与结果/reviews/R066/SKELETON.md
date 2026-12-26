# R066　第一轮证明骨架

[预登记](PLAN.md)后独立推导。尚未作数值诊断。记 $d=1,2$，$0<B<\pi$，$0<t<1/2$，$|v|=1$，$r=\tan^2(B/4)$。所得加强结论为
$$
c(B)t\,r^R\ \le\ M_R\ \le\ C(B)r^R\qquad(R\ge1).
$$
常数可对方向和上述两种维数统一。因而固定 $t$ 时连幂次都是零。此处不声称首项常数有极限。

## 上界

写 $w=v\cdot\xi$，$U=A_1-A_2$，$V=A_1(\cdot+tv)-A_2(\cdot-tv)$。$U$ 与 $(V-U)/t$ 都在窗内为零且全空间一致有界。由
$$
\widehat V-e^{-itw}\widehat U=2i\sin(tw)\widehat A_1
$$
可用乘子 $p=(1-e^{-itw})w/(2\sin tw)$、$q=tw/(2\sin tw)$ 分别作用于上述两个场，合成 $\partial_v A_1$。可去零点按极限取值。两乘子在 $|\Re\xi_i|\le\pi$ 的任意固定有界虚部范围内一致解析有界，因为 $t\|v\|_1<\sqrt2/2$ 或更小，远离其余零点。

先取 $B'>B$ 且接近 $B$。按每一坐标奇偶分解乘子，奇部先除 $\sin\xi_i$，再令 $x_i=\cos\xi_i=a+b s_i$，$b=\sin^2(B'/2), a=1-b$。得到的偶函数在各 $x_i$ 的负实割线 $(-\infty,-1]$ 外解析，$+1$ 可去，$-1$ 最多逆平方根。代 $s=(z+1/z)/2$，外割线从 $-\rho$ 起，$\rho=1/\tan^2(B'/4)$。逐轴把 Laurent 系数积分圈拉到 $2\rho$ 并沿割线两侧返回，界为常数乘
$$
(2\rho)^{-n}+\int_\rho^{2\rho}(x-\rho)^{-1/2}x^{-n-1}\,dx
\ \le\ C\,\rho^{-n}/\sqrt{n+1}.
$$
多变量时奇点界相乘即可，得到每轴同样衰减的张量积 Chebyshev 系数界。

**避免谱为测度的假设。** 把 $T_n$ 逐次写成 $T_n-T_{n-2}$ 与低阶项之和。新系数为同奇偶后缀和，仍有上述界。$T_n(\cos\theta)-T_{n-2}(\cos\theta)=-2\sin((n-1)\theta)\sin\theta$，对 $s=\cos\theta$ 的导数至多 $4(n-1)$。代回 $\xi$ 后在 $[-B',B']$ 外续零，端点连续，$L^2$ 范数有界且一阶导数的 $L^2$ 范数为 $O(n)$。由 Plancherel 与加权 Cauchy–Schwarz，逆变换 $L^1$ 范数为 $O(\sqrt n)$。低阶两项用全局三角多项式延拓。回乘奇部的正弦最多增加一阶。截各轴到 $R-1$，保留项只用窗内零样本，余项的逆变换总变差为 $O(\rho^{-R})$。对有界场先以频域光滑截断恒等重现，截断支撑在 $(-B',B')^d$ 且在闭谱球邻域为一，再与余项卷积。由结合律只需在开盒内与解析余项一致，不对非光滑端点作分布乘法。最后逐 $R$ 令 $B'\downarrow B$，常数局部一致。

## 下界

选轴 $j$ 使 $a_*=|v_j|\ge1/\sqrt2$，翻转该轴令位移为 $\pm h$，$h=ta_*$。以下 $a,b$ 改用 $B$。记
$$
\omega(\theta)=2\arcsin(\sqrt b\sin(\theta/2)),\quad
P(y)=(1-y)^2,\quad N=R+2 .
$$
在一维坐标 $x$ 取公共光学图
$$
F(x)=\int_0^\pi \cos(x\omega)\cos(N\theta)
\frac{hP(\cos\theta)}{\sin\omega\,\sin(h\omega)}\,d\theta .
$$
两世界为半亮加共同倍数的 $F(x-h),F(x+h)$，第二帧整面相同。首帧窗内差正比于 $\int\cos(N\theta)P(\cos\theta)\sin(n\omega)/\sin\omega\,d\theta$，被积多项式次数至多 $R+1$，恰为零。物面把权再除以轴上光学传递率。该光滑权及一阶导数在零端为 $O(\theta^2),O(\theta)$，对 $h$ 一致。$\omega'$ 有界，$|\omega''|\ge c\theta$。当 $|x|$ 小于 $N/2$ 时对相位 $\pm N\theta+x\omega$ 分部积分，否则在二进段 $[\delta,2\delta]$ 上用二阶振荡界得 $C\delta^2/\sqrt{N\delta}$，可求和。故物面全轴上确界 $O(N^{-1/2})$，可统一放大 $c\sqrt N$ 而合规。

导数模放大前等于 $h|\int_0^\pi P(\cos\theta)(\omega/\sin\omega)\cos(N\theta)\,d\theta|$。用
$$
\frac{\omega}{\sin\omega}=\int_0^\infty\frac{du}{\cosh u+\cos\omega},
\quad \gamma(u)=\operatorname{arcosh}((\cosh u+a)/b)
$$
和几何级数展开得到其精确值
$$
\frac{\pi h}{b}\int_0^\infty
\frac{P(-\cosh\gamma(u))}{\sinh\gamma(u)}e^{-N\gamma(u)}\,du.
$$
全程同号，$\exp(-\gamma(0))=r$ 且 $\gamma(u)-\gamma(0)\asymp u^2$ 在零端成立。仅取 $[0,N^{-1/2}]$ 即得 $c h r^N/\sqrt N$，放大后正是所需阶。只取一个坐标的场在二维闭圆盘内合法，投影求导再乘 $a_*$。
