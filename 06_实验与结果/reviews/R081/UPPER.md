# 任意固定维数的谱球上界

取 [下界稿](LOWER.md) 的模型，$d\ge2$ 固定，$0<t\le1/2$，$q=\tan^2(B/4)$。对任意单位 v、$R\ge1$ 和 $\epsilon\ge0$ 有
$$
\boxed{M_R(\epsilon)\le \epsilon(\|v\|_1\log R+2/t)+C_{B,d}(\epsilon+q^R).}
\tag{1}
$$
结合下界，当 $\epsilon=q^R$、$q^R/t\le c_{B,d}$ 时即得一致有界余项，方向首项仍为 $\|v\|_1$。

在低维时，若 $t\|v\|_1\le1-\delta$，可如 [R075](../R075/DISK.md) 直接在实端略超 $\pi$ 的复盒上作 Cauchy 分离。四维对角半格时，$\sin(tv\cdot\xi)$ 在实盒端点可为零，更高维甚至可能在盒内部为零。以下避开这种延拓。核心是先控制沿真实方向的偶部在实轴上的增长，再经一条复椭圆进入虚轴。全文常数可依赖 B、d。记 $C(1+|s|)^C$ 为固定的多项式上界，每次出现允许增大这些常数。

## 1　一维实平移的显式增长

给定实数 a，令
$$
E_a(x)=\cos(ax),\qquad
O_a(x)=\sin(ax)-(\sin(\pi a)/\pi)x .
$$
两者的 $2\pi$ 周期延拓连续。用 $L=\sin^2(B/2)$、$w=(\cos x-1+L)/L$，将 $E_a$、$O_a/\sin x$ 作通常的 $T_k(w)$ 展开。对 $k\ge1$、$|a|/k\le\rho<1$，两者系数都满足
$$
|c_k|\le C_\rho(1+|a|)^4 q^k k^{-3/2}\exp(Aa^2/k),\qquad A=2\log2 .
\tag{2}
$$
下文主要取 $\rho=9/10$。对 B 附近紧带宽区间内的 b 也一致，只需把 q 换成 $q_b$。

**切口积分。** 将 $w=(z+z^{-1})/2$ 代入。外环上负实割线起于 $-1/q$，参数为
$$
z=-e^{\gamma(u)},\quad x=\pi\pm iu,\quad
\gamma(u)=2\operatorname{arcosh}\frac{\cosh(u/2)}{\sqrt L},\quad u\ge0,\qquad
\gamma(0)=-\log q .
$$
正端分支因偶性或除去正弦后可去。移 Laurent 积分到割线时外圆贡献为零，因为固定 a 时两函数至多增长如 $O_a((1+|z|^{|a|})(1+\log |z|))$，且 $k>|a|$。割线两侧的跳跃分别至多
$$
2|\sin(\pi a)\sinh(au)|,\qquad
2|\sin(\pi a)|(\cosh(au)-1)/\sinh u .
$$
第二式利用了减去线性项。乘 $\gamma'(u)\le C\min(u,1)$ 后，均至多 $C(1+|a|)^2u^2e^{|a|u}$。故系数模至多
$$
C(1+|a|)^2 q^k\int_0^\infty u^2
e^{|a|u-k[\gamma(u)-\gamma(0)]}\,du .
$$
由 $\gamma'(u)=\sinh(u/2)/\sqrt{\cosh^2(u/2)-L}\ge \tanh(u/2)$，方括号至少为 $2\log\cosh(u/2)$。写 $p=|a|/k$，则
$$
\max_{u\ge0}\{pu-2\log\cosh(u/2)\}
=(1+p)\log(1+p)+(1-p)\log(1-p)\le A p^2.
$$
末式因右侧被估的函数有非负偶次幂系数，将二次以上的 $p^{2j}$ 放大到 $p^2$ 并在 1 求和。最大点 $u_*=2\operatorname{artanh}p\le C_\rho p$。在 $[0,2\operatorname{artanh}\rho+1]$ 内，目标函数二阶导至多为固定负数，之后一阶导至多为固定负数。因此积分至多
$C_\rho e^{kAp^2}(k^{-3/2}+u_*^2 k^{-1/2})$。这给出 (2)。

**有限截断。** $E_a$ 留到 R 次，$O_a/\sin x$ 留到 $R-1$ 并乘回正弦。若 $|a|\le\rho R$，则截断次数每轴不超 R，且
$$
\begin{aligned}
\text{三角系数绝对和}&\le C(1+|a|)^4 e^{Aa^2/R},\\
\text{闭带误差的延拓测度总变差}&\le C(1+|a|)^4 q^R e^{Aa^2/R}.
\end{aligned}
\tag{3}
$$
第一式利用 $T_k(w)$ 的成本 $\le q^{-k}$，见 [R070 正性核算](../R070/README.md)。尾级数在整个周期的成本由 (2) 绝对可和，且在 $|x|<\pi$ 由解析延拓等于原函数减去截断。端点由连续性补齐。原周期函数自身的成本至多 $C(1+|a|)$，由一阶弱导数二范数与 Parseval 得到。第二式在 $|x|\le B$ 及带外 $c/k^2$ 宽度截断 $T_k(w)$。其模有界，导数 $O_B(k^2)$，由 Plancherel 和加权 Cauchy 得逆变换一范数 $O_B(k)$。乘回正弦不增此界。为使整条尾级数共用一个开带，可直接在 $b=B+c_0/R$ 展开，再用 [R079 一维差分基](../R079/WIENER.md) 或下面的做法。

下文统一采用如下处理。将上面的普通截断取在 $b=B+c_0/R<\pi$，$q_b^R\le C_B q^R$，成本和误差估计均不变。在 $|x|<b$ 上要表示 $T_k(w_b)$，可在闭带 $[-b,b]$ 外再留 $c/k^2$，以一阶导数 $O_B(k^2)$ 的光滑截断延拓。所有延拓在整个 $(-b,b)$ 都等于原多项式。故尾误差在同一开带内有测度表示。本文的“测度误差”均取这种意义，足以作用于有界分布谱，见 [R079 最后一段](../R079/WIENER.md)。

## 2　沿方向的对称实读数

设 X 是有界场，$\|X\|_\infty\le1$，分布谱在闭球，窗内整数样点模不超过 $\eta$。置
$$
g(s)=\frac{X(sv)+X(-sv)}2,\qquad \tau=q^R+\eta .
$$
以下对 $|s|\le \rho R$ 证明
$$
|g(s)|\le C\tau(1+|s|)^C e^{As^2/R}.
\tag{4}
$$
乘子为 $\cos(s v\cdot\xi)$。按加法公式写成各 $a_j=sv_j$ 对应的 $\cos(a_j x)$ 与 $\sin(a_j x)$ 的乘积之和，每项奇因子个数为偶数。每个正弦再写成 $O_{a_j}(x)$ 加有界系数乘 x。

**较远实点 $R^{1/4}\le |s|\le\rho R$。** 对所有常规因子取 (3)，对 x 取 [R079 的临界截断](../R079/WIENER.md)，其成本 $O(1+\log R)$、测度误差 $O(q^R)$。此处对数可并入 $C(1+|s|)^C$。每轴指数因子只乘一次，合并为 $e^{A\sum a_j^2/R}=e^{As^2/R}$。具体用乘积替换的逐项差，每项是一个误差乘其余轴的原因子或截断。原因子可在所需带外乘固定光滑截断，逆变换一范数只需多项式界。于是总成本和误差分别给 (4) 中 $\eta$ 和 $q^R$ 的部分。

**较近实点 $|s|<R^{1/4}$。** 此时 (3) 的指数可并入常数。唯一需要消去的对数来自 x。以下记每个因子为 $f_i$。先取慢截断 $S_i$，次数 $N=\lfloor2R/3\rfloor$，用 [R075 第一节](../R075/DISK.md) 的固定小宽度 $\beta$、光滑偶核移位平均，确保 $q_{B+\beta}^{2/3}<\sqrt q$。有某个 $r<\sqrt q$，使
$$
\|S_i\|_{\rm cost}+\|S_i'\|_\infty\le C(1+|s|)^C,\qquad
f_i-S_i\ \text{有}\ C(1+|s|)^C r^R\ \text{的测度误差}.
\tag{5}
$$
说明这里的常数依赖。采用普通截断，按奇偶分开，带宽 $B+\beta+c_0/R$。每个实移位后的输入及移位参数的一、二阶导数都只是常数、x、$\cos(a_i x)$、$\sin(a_i x)$ 的线性组合，系数至多为 s 的多项式。后两个用 (2)、(3)，x 用 R071 普通截断的系数与带内误差界。x 的带内误差即使先取 $O(\sqrt N q_{B+\beta}^N)$，也可略增 r 吸收。x 在全周期的第 k 个有限系数为 $O(1/(1+|k|))$，由 [R071 变差估计](../R071/UPPER.md) 得出。其他因子的截断也有此系数界，允许多项式前因子。确实，原函数与线性项在全周期变差为多项式界，(2) 的尾项变差按 $O_B(k+q_b^{-k})$ 乘系数求和即可。移回带 $e^{ikh}$，对移位 h 分部积分两次，得到系数 $O(C(1+|s|)^C/(1+|k|)^3)$，从而 (5) 成立。奇输入给奇 $S_i$，尤其 $S_i(0)=0$。上述只需充分大 R，有限个小 R 可放入常数。

将乘积用
$$
\prod_i S_i+\sum_i (T_i-S_i)\prod_{j\ne i}S_j
\tag{6}
$$
代替。对非线性余项 $E_a,O_a$，$T_i$ 取 (3)。若 $f_i=x$，另有至少一个奇因子 $f_j$。**只选其中一轴 j**，令 $T_i$ 为 [R075 快移位](../R075/DISK.md) 对 x 的二维近似，横向只用 j。圆盘投影 $\xi_i^2+\xi_j^2\le B^2$，故该误差的测度界是 $O(q^R)$，次数在 i、j 分别至多 $R,R-N$。由 [R079 的周期系数界](../R079/WIENER.md)，乘以 $S_j$ 后成本至多 $C(\|S_j\|_\infty+\|S_j'\|_\infty)$。这里只需 $S_j(0)=0$ 及 (5)，不要求其他坐标的联合光滑性。因而 (6) 成本有多项式界，全部频率在方窗内。

把 $f_i=S_i+(f_i-S_i)$ 展开。至少两个慢误差的项都有 $O(C(1+|s|)^C r^{2R})$ 的测度界。其余与 (6) 的差只含一个快误差乘其他慢截断。总误差 $O(C(1+|s|)^C q^R)$，得到 (4)。同一近点论证对固定复盘 $|s|\le2$ 也给 $|g(s)|\le C\tau$，此时直接用 R079 的固定解析盒估计，输入常数一致。复平移值由紧谱的解析延拓定义。

## 3　用椭圆进入虚轴

方向带宽至多 B，故 $g$ 是实轴有界的指数型 B 整函数，$|g(x+iy)|\le e^{B|y|}$。例如在频谱略大的带上光滑截断，逆变换给 $C_\delta(1+|y|)^C e^{(B+\delta)|y|}$ 的统一界。上半平面乘 $e^{i(B+2\delta)z}$ 后有界，按边界最大模再令 $\delta\downarrow0$，下半平面相同。这里用到了谱球。

设 $a=\rho R$，$z=a(\zeta+\zeta^{-1})/2$，$\rho=9/10$。对 $1\le|\zeta|\le e^U$ 考虑
$$
G(\zeta)=g(z)\,[1+a+a\zeta^{-2}]^{-m}
\exp\left[-\frac{Aa^2}{2R}(1+\zeta^{-2})\right]
$$
其中整数 m 足以吸收 (4) 的多项式。方括号的模在整个环上至少为 1。在单位圆上其实为 $\sqrt{1+4a(1+a)\cos^2\theta}$，足以支付 $1+|z|$ 至固定常数。指数实部正好消去 $Az^2/R$。故内圆上 $|G|\le C\tau$。外圆上 $|G|\le e^{Ba\sinh U}$。

取 $\gamma=-\log q$、$U=1+\gamma/2$，写 $\zeta=i e^u$，此时 $z=iy$、$y=a\sinh u$。对 $0\le u\le U$ 用三圆定理，$\tau\ge e^{-\gamma R}$，而 $1-e^{-2u}\le2u,\ u\le y/a$。还原后得到
$$
|g(iy)|\le C\tau(1+2y)^m e^{K y},
\qquad K=A\rho+\frac{\gamma/\rho+B\sinh U}{U}.
\tag{7}
$$
$u\ge U$ 时直接用 $e^{By}$，因 $y\ge aU$ 且 $\sinh U\ge U$，仍成立。最重要的是 $K<2\pi$ 且有统一正余量。写 $x=\gamma/2$，因 $B=4\arctan e^{-x}\le4e^{-x}$，
$$
B\sinh U\le 2e(1-e^{-2-2x})\le 4\sinh1+4x/e .
$$
因此 $K\le A\rho+\max\{4\sinh1,\,2/\rho+4/e\}<6<2\pi$。由 $g$ 偶及第 2 节的复盘界，还另有
$$
|g(iy)-g(0)|\le C\tau y^2,\quad 0\le y\le1.
\tag{8}
$$

## 4　只对偶乘子使用虚平移

令 $w=v\cdot\xi$、$a_n=\pi n/t\ge2\pi n$。由余切和余割的部分分式展开
$$
tw\cot(tw)-1=-2\sum_{n\ge1}\frac{w^2}{a_n^2-w^2},\qquad
\frac{tw}{\sin(tw)}-1=2\sum_{n\ge1}(-1)^{n+1}\frac{w^2}{a_n^2-w^2}.
$$
后者也可由 $\csc z=\cot(z/2)-\cot z$ 得到。每个右侧的基本分式作用于 X 后在中心的值为
$$
\int_0^\infty a_n e^{-a_n y}[g(iy)-g(0)]\,dy .
$$
因为虚平移平均的符号是 $\cosh(wy)$。在固定略大的谱球上，积分及级数连同任意固定阶导数都可交换，近零 $\cosh(wy)-1$ 及其各阶频率导数为 $O(y^2)$，远端增速严格低于 $2\pi$。故允许分布谱。由 (7)、(8)，积分模至多 $C\tau/a_n^2$。具体在 $[0,1]$ 直接积二次矩，余段用 $K<6$ 和 $a_n\ge2\pi$。两偶乘子作用于 X 的中心代价均为 $O(t^2(q^R+\eta))$。

最后记 $D=F-G$、$E=F(\cdot+tv)-G(\cdot-tv)$、$W=(E-D)/t$。全域模均有统一界，W 用光学核的一阶导数可积。窗内 $|D|\le2\epsilon,\ |W|\le4\epsilon/t$。原恒等式为
$$
\partial_v F=
\left[\frac{iw}2+\frac{w}2\tan(tw/2)\right]D
+\frac W2+\frac12\left(\frac{tw}{\sin(tw)}-1\right)W
$$
其中方括号按频率乘子解释。用 $\tan(z/2)=\csc z-\cot z$，D 的偶项至多 $C t(q^R+\epsilon)$，W 的剩余偶项至多 $Ct^2(q^R+\epsilon/t)$。中心 $W/2$ 单独付 $2\epsilon/t$。线性奇项逐轴用 [R071 单轴临界估计](../R071/LEADING.md)，噪声权成本为 $\|v\|_1(\log R+O_B(1))/2$，带内误差 $O_{B,d}(q^R)$。这就给出 (1)。整个证明没有在复盒上延拓含 $\sin(tw)$ 分母的多维乘子。
