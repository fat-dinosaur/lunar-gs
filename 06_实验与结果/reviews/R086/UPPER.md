# R086　固定维数上界逐步复证

核查 944fd70 的 [R081 UPPER](../R081/UPPER.md) 与 [ALL](../R081/ALL.md)，并代入 04f9a7b 的 [R082 FILTER](../R082/FILTER.md)。方向 $v$ 为任一单位向量，谱域为半径 $0<B<\pi$ 的闭欧氏球，窗为 $\|n\|_\infty\le R$，$n\in\mathbb Z^d$，$d$ 固定。$q=\tan^2(B/4)$。沿用 R081 的物面、光学核及差场定义。以下验证关键中间结论，并给一条减少所依赖引理的路线。

若有界场 $X$ 的分布谱在球内，$\|X\|_\infty\le1$，窗内样点模至多 $\eta$，定义
$$
 g(s)=\tfrac12[X(sv)+X(-sv)],\quad \tau=q^R+\eta,\quad
 \rho=9/10,\quad A=2\log 2 .
$$
则对实 $|s|\le\rho R$，
$$
 |g(s)|\le C\tau(1+|s|)^m\exp(As^2/R). \tag{1}
$$
这足以控制整个复平面上的增长，进而证明余下偶乘子只付常数噪声代价。除特别注明，$C,m$ 依赖 $B,d$，与 $R,\eta,v$ 无关。

## 1　割线与系数

对 $E_a(x)=\cos(ax)$、$O_a(x)=\sin(ax)-x\sin(\pi a)/\pi$，以
$w=(\cos x-1+L)/L=(z+z^{-1})/2$，$L=\sin^2(B/2)$。研究 $E_a$ 和 $O_a/\sin x$ 的 Laurent 系数。正实端 $\cos x=1$ 为可去分支。外侧负实割线为
$$
 z=-e^{\gamma(u)},\qquad
 \gamma(u)=2\operatorname{arcosh}\frac{\cosh(u/2)}{\sqrt L},\qquad
 x=\pi\pm iu,\qquad u\ge0.
$$
此处 $\gamma(0)=-\log q$。割线两侧的函数差（以 $+$ 支减 $-$ 支）依次为
$$
 -2i\sin(\pi a)\sinh(au),\qquad
 2i\sin(\pi a)\frac{\cosh(au)-1}{\sinh u}.
$$
第二式由 $\sin(\pi+iu)=-i\sinh u$ 得出，余下的 $\cos(\pi a)\sinh(au)$ 和线性减项中的 $iu$ 恰互相抵销于两支之差。若遗漏 $x\sin(\pi a)/\pi$，分子会少去 1 的扣除，从而出现 $1/u$ 奇性。割线端点两函数有界，沿无穷大外圆积分对 $k>|a|$ 消失，因增长至多 $C_a(1+|z|^{|a|})(1+\log|z|)$。这一步可先固定 $a,k$，不需要外圆消失速度对参数一致。

两条跳跃模乘 $\gamma'(u)$ 都至多 $C_B(1+|a|)^2 u^2 e^{|a|u}$。由
$$
 1\ge\gamma'(u)=\frac{\sinh(u/2)}{\sqrt{\cosh^2(u/2)-L}}
 \ge\tanh(u/2),\qquad \gamma'(u)\le C_B\min(1,u)
$$
得到对 $p=|a|/k\le\rho$ 的界
$$
 |c_k|\le C_B(1+|a|)^2 q^k
    \int_0^\infty u^2 e^{k(pu-2\log\cosh(u/2))}du .
$$
指数函数括号内最大点 $u_*=2\operatorname{artanh}p=O_\rho(p)$，最大值
$$
 (1+p)\log(1+p)+(1-p)\log(1-p)
 =\sum_{j\ge1}\frac{p^{2j}}{j(2j-1)}
 \le (2\log2)p^2 .
$$
在 $[0,2\operatorname{artanh}\rho+1]$ 上二阶导为 $-\tfrac12\operatorname{sech}^2(u/2)$，有一致负上界。更远处一阶导有一致负上界。故积分至多 $C_\rho e^{kAp^2}(k^{-3/2}+u_*^2k^{-1/2})$，包括 $p=0$ 时端点驻点。得到
$$
 |c_k|\le C_B(1+|a|)^4 q^k k^{-3/2}e^{Aa^2/k}. \tag{2}
$$
特别地，实 $a$ 可以随 R 增长。整数 $a$ 时割线跳跃为零，$k>|a|$ 后系数消失，与有限多项式一致。

**截断成本。** 在带宽 $b=B+c_0/R<\pi$ 上使用同式，只需换 $q_b=\tan^2(b/4)$，$q_b^R\le C_B q^R$。$E_a$ 保留到 R，$O_a/\sin x$ 保留到 $R-1$ 后乘回正弦。下文成本为全周期指数系数绝对和，误差范数为在所需开谱邻域上等于余项的一种延拓测度的总变差。

* $T_k(w_b)$ 的成本至多 $q_b^{-k}$。以 $x=\pi-y$，$-w_b=\cos y+(L_b^{-1}-1)(1+\cos y)$。在 $\cos y$ 处作 Taylor 展开，各阶微分保持非负 Chebyshev 系数，因为 $T'_j(\cos y)=j\sin(jy)/\sin y$ 有非负余弦系数。乘 $1+\cos y$ 也保持。因此成本由 $y=0$ 取值得到。用 (2) 求尾级数绝对成本，对 $|a|\le\rho R$ 至多 $C_B(1+|a|)^4e^{Aa^2/R}$。在 $|x|<\pi$ 由局部解析延拓，级数和为原函数，端点由连续性得到。原周期函数 $E_a,O_a$ 两端连续，弱导数的二范数及本身的二范数合计 $O(1+|a|)$，故 Parseval 和 Cauchy–Schwarz 给成本 $O(1+|a|)$。两项相加控制截断成本。
* 每个 $T_k(w_b)$ 保留在 $[-b,b]$，带端外延 $c/k^2$ 后平滑截断。模 $O_B(1)$，导数 $O_B(k^2)$，逆变换 $L^1$ 范数 $O_B(k)$。故测度误差由 (2) 得 $C_B(1+|a|)^4q^R e^{Aa^2/R}$。所有延拓共同保留于 $(-b,b)$，已严格包含原闭带。若某个误差表示在闭谱邻域等于 $\widehat\mu$，先插入支撑于该邻域、在闭谱附近等于 1 的光滑截断 $\chi$。于是可用 $(\mu*\check\chi)*X=\mu*X$，代价 $\|\mu\|_{\rm TV}\|X\|_\infty$。不要求一般分布谱能直接乘连续函数，也不需要 $\|\check\chi\|_1$ 一致有界。

## 2　实平移，省去慢截断的变差引理

整体乘子 $\cos(s v\cdot\xi)$ 展成各轴实 $a_i=sv_i$ 对应的 $E_{a_i},O_{a_i},x_i$ 的乘积，奇因子数为偶数。允许系数中带有有界 $\sin(\pi a_i)/\pi$。下面只须对线性 $x$ 使用 [R082 FILTER](../R082/FILTER.md) 的零展宽 $K=0$ 版本 $P_{n,b}$。它有三条性质，
$$
 |[e^{ikx}]P_{n,b}|\le C_B/(1+|k|),\qquad
 \|P_{n,b}\|_{\rm cost}\le\log n+C_B,\qquad
 \|x-P_{n,b}\|_{\rm err}\le C_Bq_b^n. \tag{3}
$$
这里 $b$ 在 B 附近固定紧带宽范围，误差在 $(-b,b)$ 上。第一条由 $P'_{n,b}=1-H$、归一峰核 $\|H\|_{L^1(dx/(2\pi))}=O_B(1)$ 得出。另两条正是 FILTER 第 2、3 节的结论。这样可跳过原稿中关于慢因子截断变差的额外估计。

若 $R^{1/4}\le |s|\le\rho R$，对每轴用第 1 节的快截断或 (3)，$n=R$。$\log R$ 可吸收到 $(1+|s|)^m$。每个指数因子至多出现一次，合并为 $e^{A\sum_i a_i^2/R}=e^{As^2/R}$。逐项替换时，每个误差乘其他轴的原函数或截断。原函数乘固定谱截断后逆变换 $L^1$ 代价为 s 的多项式界。故逼近总成本及其误差分别给 (1) 的 $\eta$ 与 $q^R$ 项。

若 $|s|<R^{1/4}$，令 $N=\lfloor2R/3\rfloor$。先取每轴慢截断 $S_i$。取固定小 $\beta>0$ 使 $r=q_{B+\beta}^{2/3}<\sqrt q$，$b'=B+\beta+c_0/R$。令 $\phi$ 为 $(-1,1)$ 支撑的非负光滑偶概率密度。对每个单轴因子 $f$ 用
$$
 S_f(x)=\int\phi(u)\,[C_{N,b'}(f(\cdot-\beta u))](x+\beta u)\,du .
$$
$C$ 对常数取恒等，对 $E_a,O_a$ 用第 1 节的普通截断，对 $x$ 用 (3)。对平移后的输入先按加法公式分解成这四项，系数与其关于 u 的前三阶导数全为 $C(1+|s|)^m$ 以内。对充分大 R，$|a|/N\le\rho$，$e^{Aa^2/N}=O(1)$。各截断第 k 个系数由第 1 节成本或 (3) 控制，单个系数无 $\log R$ 增长。乘回 $e^{ik\beta u}$ 后对 u 分部积分三次，即得 $S_f$ 各系数至多 $C(1+|s|)^m(1+|k|)^{-3}$。由此
$$
 \|S_f\|_{\rm cost}+\|S_f'\|_\infty\le C(1+|s|)^m,\qquad
 \|f-S_f\|_{\rm err}\le C(1+|s|)^m r^R .
$$
最后一式由每次移位在共同开带成立及 $q_{b'}^N\le C r^R$。奇输入得到奇 $S_f$。

对 $E_a,O_a$ 的快逼近 $T_i$ 仍用第 1 节。若 $f_i=x$，必有另一奇因子 $f_j$。只用这一坐标 y 执行 [R075 DISK](../R075/DISK.md) 的移动平均。根据线性输入，原式进一步简化为
$$
 \widetilde T_i(x,y)=\int\phi(u)P_{R,b}(x+u\Delta(y))du,\qquad
 \Delta(y)=c(1-\cos y).
$$
$\int u\phi(u)du=0$ 使目标仍是 x。当 $c<1/B$，从 $x^2+y^2\le B^2$ 得 $|x|+\Delta(y)\le B<b$，开邻域有共同余量。移位后实频率 p 的横向因子为 $b_p(y)=\int\phi(u)e^{ipu\Delta(y)}du$。设 $S=1+c|p|$，分部积分四次给
$$
 |b_p(y)|+|b_p'(y)|/(1+S|y|)\le C(1+Sy^2)^{-4},
 \qquad |y|\le\pi .
$$
故 $\|b_p\|_2=O(S^{-1/4})$、$\|b_p'\|_2=O(S^{1/4})$。若乘以 $S_j$，因 $S_j(0)=0$，两界可再乘 $C(1+|s|)^m S^{-1/2}$。用带权 Parseval
$$
 \|b\|_{\rm cost}\le C S^{1/4}(\|b\|_2+S^{-1/2}\|b'\|_2)
$$
得 $\|b_p\|_{\rm cost}\le C$，$\|S_j b_p\|_{\rm cost}\le C(1+|s|)^m S^{-1/2}$。第一条对 (3) 的残差测度积分，即得 $\widetilde T_i$ 误差范数 $O_B(q^R)$。第二条对 (3) 的离散权求和，用 $\sum(1+|k|)^{-1}(1+c|k|)^{-1/2}<\infty$，得 $\widetilde T_i S_j$ 的多项式成本界。再把 $\widetilde T_i$ 在 y 上截至 $R-N$ 得 $T_i$。取固定 $H/3>2-\log q$ 后再缩小 c 使 $c(1+\cosh H)<1$，则 $|\Im y|\le H$ 时相移因子模至多 $e^R$，故舍去成本 $O_B((2R+1)e^{R-H(R-N)})=O_B(q^R)$。

最终用 $\prod_i S_i+\sum_i(T_i-S_i)\prod_{j\ne i}S_j$。每项最多在一轴使用上述二维快逼近，横轴次数 $(R-N)+N=R$。精确展开误差，或含一个快误差乘其他慢截断，或含至少两个慢误差。它们分别付 $q^R$ 和 $r^{2R}$ 乘多项式因子。故得 (1)，有限个小 R 以 $\tau\ge q^R$ 直接吸收。

## 3　椭圆估计可在全平面使用

$g$ 在实轴模不超过 1，带宽按方向投影不超过 B，所以 $|g(x+iy)|\le e^{B|y|}$。可先以略宽频带的光滑截断得 $C_\delta(1+|y|)^2 e^{(B+\delta)|y|}$，在上半平面乘 $e^{i(B+2\delta)z}$ 成为有界解析函数。边界给最大模至多 1（也可先除以 $1-i\kappa z$ 在大半圆取界，再令 $\kappa\downarrow0$）。然后令 $\delta\downarrow0$，下半平面同理。

沿用原文 $a=\rho R$，$\gamma=-\log q$，$U=1+\gamma/2$，$z=a(\zeta+\zeta^{-1})/2$。在 $1\le|\zeta|\le e^U$ 考虑
$$
 G(\zeta)=g(z)
 [1+a(1+\zeta^{-2})]^{-m}
 \exp[-Aa^2(1+\zeta^{-2})/(2R)] .
$$
分母模至少 1。在内圆上分母底数模平方为 $1+4a(1+a)\cos^2\theta\ge1+4|z|^2$，指数模为 $e^{-Az^2/R}$，故 $|G|\le C\tau$。外圆上 $|G|\le e^{Ba\sinh U}$。设 $u=\log|\zeta|$，在环内由三圆定理与 $\tau\ge e^{-\gamma R}$，
$$
 |G|\le C\tau\exp[(\gamma R+Ba\sinh U)u/U].
$$
任取复 z，选 $|\zeta|\ge1$ 的原像。由 $|z|\ge a\sinh u$、$a|1+\zeta^{-2}|=2|z|/|\zeta|$，还原即得
$$
 \boxed{|g(z)|\le C\tau(1+2|z|)^m e^{K|z|},\qquad
 K=A\rho+\frac{\gamma/\rho+B\sinh U}{U}.} \tag{4}
$$
当 $u\ge U$，用 $|z|\ge aU$、$K\ge B+\gamma/(\rho U)$ 及全局指数型界，同式仍成立。此证明比原文虚轴情形稍强。它也使 UPPER 第 2 节末另引复盘估计成为可省步骤。$g$ 偶，在 $|z|\le2$ 上用 Cauchy 公式得 $|g(iy)-g(0)|\le C\tau y^2$ 对 $0\le y\le1$。

常数可独立核算。令 $x=\gamma/2\ge0$，$B=4\arctan e^{-x}\le4e^{-x}$，则 $B\sinh U\le 2e(1-e^{-2-2x})\le 4\sinh1+4x/e$。故
$$
 K\le \tfrac95\log2+\max(4\sinh1,\tfrac{20}9+4/e)<6<2\pi.
$$
例如用 $2.7<e<2.72$、$\log2<0.7$ 即有严格余量。这个比较与维数及方向无关。

## 4　余项拼接

写 $w=v\cdot\xi$，$a_n=\pi n/t\ge2\pi n$。由 $\cosh(wy)$ 的 Laplace 积分，$w^2/(a_n^2-w^2)$ 作用于 X 在原点给
$$
 \int_0^\infty a_n e^{-a_n y}(g(iy)-g(0))\,dy .
$$
逐项在稍宽的闭球仍可连同每个固定阶频率导数交换，因为近零有 $O(y^2)$，无穷远可取严格小于 $2\pi$ 的指数。由 (4) 和近零二次界，绝对值为 $O(\tau/a_n^2)$，对 $a_n\ge2\pi$ 一致。用余切部分分式及 $\csc z=\cot(z/2)-\cot z$，得 $tw\cot(tw)-1$、$tw/\sin(tw)-1$ 两乘子均只付 $O(t^2\tau)$。

设 $D=F-G$，$W=[F(\cdot+tv)-G(\cdot-tv)-D]/t$。全域两者有统一常数界，后者由光学核方向导数的一范数得到。窗内 $|D|\le2\epsilon$、$|W|\le4\epsilon/t$。由逐频恒等式
$$
 \partial_v F=
 \tfrac12\partial_v D+\tfrac12 W
 +[\tfrac w2\tan(tw/2)]D
 +\tfrac12[tw/\sin(tw)-1]W ,
$$
最后两项分别由上述估计付 $O(t(q^R+\epsilon))$ 与 $O(t^2(q^R+\epsilon/t))$，中心 $W/2$ 支付 $2\epsilon/t$。第一项沿每条格轴应用 R082 FILTER，合计 $\epsilon\|v\|_1 V+O_{B,d}(q^R+\epsilon)$。轴限制使用闭谱球的投影，由紧支撑分布的推前即可核实。由 $V\le\log(1+R)$ 同时得原临界上界。全程没有把 $tw/\sin(tw)$ 延拓至完整多维复盒。
