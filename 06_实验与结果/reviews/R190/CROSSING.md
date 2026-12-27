# 两端预算、越界和严格性

定位 [main.tex 第 61–134 行](../R166/main.tex)、[scale.tex 第 7–87 行](../R166/scale.tex)、[crossings.tex 第 1–67 行](../R166/crossings.tex)。以下沿用原稿的自然对数，$R$ 为正整数，$L=\pi/2,\ \kappa=1/L,\ \ell=\log\log R,\ r=\ell^{-1/3}$。越界分析只对充分大的 $R$ 陈述。令 $t=\kappa\ell+s,\ B=\pi-t/R$。对 $p=0,1$ 分别取一般和奇数据，$\nu=(1+p)/2$。$\mathcal M$ 表任一类的最坏逐数组代价 $M$ 或最佳线性右逆范数 $N$，标量域取实或复。

## 1. 上下两端的实际根

设 $sr\to+\infty,\ s/\ell\to0$，简记
$$
 b=\sqrt{1-a^2},\quad f(a)=a+b\arccos a,\quad
 g(a)=a-b\arcsin a,\quad \eta(a)=\arcsin a/\arccos a .
$$
$f$ 的值从 $L$ 降到 $1$，$f'=-a\arccos(a)/b$，$g'=-\eta f'$。名义根 $tf(a_0)=\ell$ 满足 $a_0^2\sim2s/(\kappa\ell)$，故 $a_0\to0,\ X_0=\ell a_0^3\asymp(sr)^{3/2}\to\infty$。令 $G_0=tg(a_0)$。下端 $(\epsilon,\rho)=(1,1)$，上端 $(-1,1+1/\ell)$，实际根满足
$$
 t\rho\{f(a)-f(a_0)\}=\Delta,\qquad
 \Delta=\nu\log X_0+\epsilon K/a_0-(\rho-1)\ell,\qquad K=100 .
$$
$\Delta/(\ell a_0^2)=O((1+a_0\log X_0)/X_0)=o(1)$。在 $[a_0/2,2a_0]$ 上 $|f'|\asymp a_0$，两边目标均在值域内部，因而有唯一根，$|a-a_0|\lesssim|\Delta|/(\ell a_0)$。由 $\eta'$ 有界，
$$
 t\rho g(a)
 =G_0+(\rho-1)G_0-\eta_0\Delta+
 O\!\left(\frac{(1+a_0\log X_0)^2}{X_0}\right)
 =G_0-\nu\eta_0\log X_0-\epsilon\kappa K+o(1).
$$
这里 $\eta_0=\eta(a_0)$，$(\rho-1)G_0=O(a_0^3)$，$\eta_0(\rho-1)\ell=O(a_0)$，$\eta_0/a_0\to\kappa$。因此在各自的 $X=\ell a^3$ 下
$$
 \frac{\exp(t\rho g(a))X^{-\nu}}{\mathcal E_p}\to e^{-\epsilon\kappa K},
 \qquad \mathcal E_p=e^{G_0}X_0^{-\nu(1+\eta_0)} .
$$
上、下两种构造尺度之比趋 $e^{200\kappa}$，仅表明常倍可比。两侧还各有不等式常数，不能据此估算最优值的精确乘数。$\log\mathcal E_p\sim\kappa X_0/3=o(\ell)$，从而 $\mathcal E_p\to\infty$ 且 $\mathcal E_p=o(\log R)$。常数可取为跨路径、跨八种口径共同的常数，首次适用的下标允许随路径变化。特别慢的 $X_0$ 不容许将任意 $\log\ell$ 误差混入 $o(\mathcal E_p)$。

## 2. 越界只需在较窄的区域内反演

令 $U=\log\log\ell,\ Y=2\sqrt\pi\,s^{3/2}/(3\sqrt\ell)$，$q=\sqrt{2s/(\kappa\ell)}$。由
$f/L=1-a^2/2+\kappa a^3/3+O(a^4)$ 和 $t=\kappa\ell(1+q^2/2)$ 得 $a_0=q+\kappa q^2/3+O(q^3)$。代入 $g(a)=a^3/3+O(a^5)$ 得
$$
 G_0=\kappa\ell(q^3+\kappa q^4)/3+O(\ell q^5)
 =Y+\frac{4s^2}{3\ell}+O(s^{5/2}/\ell^{3/2}).
$$
由两界，令 $D_p=(\mathcal M-\kappa\log(Rr))/\log\ell$，有
$$
 \log D_p=G_0-U-\nu(1+\eta_0)\log X_0+O(1).
$$
当 $U/2\le Y\le2U$，有 $s=O(\ell^{1/3}U^{2/3})$，$G_0=Y+o(1)$，$X_0\sim3Y/\kappa$，$\eta_0\log X_0=o(1)$。故 $\log D_p=Y-U-\nu\log U+O(1)$。$Y<U/2$ 或 $Y>2U$ 的子列上，$G_0\sim Y,\ \log X_0=o(Y)$ 分别给出 $D_p\to0$ 或 $D_p\to\infty$。此分段也覆盖在各区往返的路径。原代价在水平 $\kappa\log R$ 之上恰当 $D_p>\kappa/3$。取 $Y=U+\tfrac34\log U$，一般类和奇类的 $D_p$ 分别为 $\Theta(U^{1/4})$ 和 $\Theta(U^{-1/4})$。

先取比统一有界误差和 $|\log(\kappa/3)|$ 之和更大的固定常数 $C$。对每种口径，两个确定序列 $Y=U+\nu\log U\pm C$ 都落在本定理的联合极限内，且对所有充分大的 $R$ 异号。**先夹后取下确界**，由带宽嵌套可排除左试点之前的任何早越。无须在未知的首越序列上预设增长条件。在 $0\le s<\pi R-\kappa\ell$ 上记第一次达到或超过的下确界为 $s_p^*$。记 $A_*=(3/(2\sqrt\pi))^{2/3}$，则
$$
 \begin{aligned}
 Y(s_p^*)&=U+\nu\log U+O(1),\\
 s_p^*&=A_*\ell^{1/3}
 [U^{2/3}+\tfrac{2\nu}3 U^{-1/3}\log U+O(U^{-1/3})],\\
 s_1^*-s_0^*&=A_*\ell^{1/3}U^{-1/3}(\tfrac13\log U+O(1)).
 \end{aligned}
$$
在 $B$ 坐标差值须反号再除以 $R$。这也允许两项各自任取域和代价。相同奇性内，仅由上下常倍界不能断言不同口径严格分开。$Y$ 坐标尚有有界未决区间，对应 $s$ 的不确定宽度上界是 $O(\ell^{1/3}U^{-1/3})$，不能解读成 $s$ 的有界加性误差。

## 3. 固定样本集的加强，排除高于一的平台

此项来自首轮 A 的乘子，以下给出复核证明。只用固定 $R\ge1$ 和 $0<B_1<B_2$。两类代价都有限。比如在更窄正带中取实偶非负光滑频窗，在开区间严格正。逆变换的整数平移给出的取样矩阵正定，因为二次型是频窗加权的指数多项式模平方积分。反射与矩阵及其逆可交换，故可取保持奇偶的共同线性校正器。固定带内有一致导数界 $\|g'\|_\infty\le e^{B_2}\|g\|_\infty$，由 [lower.tex 第 41–56 行](../R166/lower.tex) 和单位圆 Cauchy 估计即得。

设 $m=\mathcal M(B_1)>1$。对 $0<\varepsilon\le1$，逐数组选范数至多 $m+\varepsilon$ 的输出，或在线性问题取一个范数至多 $m+\varepsilon$ 的右逆，均在数据单位球上讨论。取
$$
 \alpha=\frac{B_2-B_1}{2(2R+1)},\qquad
 w(x)=1-\prod_{j=-R}^R(1-\operatorname{sinc}^2(\alpha(x-j))),
 \qquad \operatorname{sinc}u=\sin(u)/u .
$$
$w$ 为偶实函数，$0\le w\le1$，取一恰在 $S_R$，且 $w(x)\to0$ 当 $|x|\to\infty$。每个 sinc 是支在 $[-\alpha,\alpha]$ 的有限测度的逆变换，平移只改变相位。展开有限乘积可知 $\widehat w$ 支在 $[-(B_2-B_1),B_2-B_1]$。与紧支分布 $\widehat g$ 卷积后，$wg$ 仍为有界连续函数，频谱支在闭带 $[-B_2,B_2]$。同一乘子保留样值、标量线性及要求的奇偶性。

在距任一节点小于 $\gamma=(m-1)/(2e^{B_2}(m+1))$ 处，有 $|g|\le(1+m)/2$。其余闭集上由连续性和尾部衰减，$\rho_*=\sup w<1$ 与 $\varepsilon$ 无关。于是
$$
 \mathcal M(B_2)\le\max\{(1+m)/2,\rho_*(m+\varepsilon)\}<m
$$
对充分小的 $\varepsilon$ 成立。此证明不需假设下确界可取，也不要求峰值在某个有限实点达到。限制 $m>1$ 必须保留。例如 $B\ge2\pi$ 时用 $\sum f_n\operatorname{sinc}^2(\pi(x-n))$，样本精确，实轴绝对行和至多一。这由 $e^{ixu}$ 对整数指数系在 $L^2([-\pi,\pi],du/(2\pi))$ 的 Bessel 不等式直接得到。故这段的代价确为一。

固定 $R$，在任意正带宽附近用上述共同校正器。先把宽带输出换为 $g(B_1x/B_2)$，再线性修补取样误差，代价增加至多 $C_R(1-B_1/B_2)\|g\|_\infty$，常数还依赖该邻域。两种代价均局部连续。原稿的极值可取证明另用一致有界族的局部紧性、Schwartz 测试保闭支撑，并对有限基同时取子列，成立。不能据此推出任一函数必在实轴上取到其上确界。

对充分大的 $R$，上节的两试点已夹住首越，且水平 $\kappa\log R>1$。故每个口径各自恰有一个等号点，恰为 $s_p^*$。严格大于的集合有相同下确界，但不包含左端点。原稿第 65–66 行只说连续性论证未排除平台，逻辑上成立。[R166 中文说明](../R166/README.md) 如保留“可能存在平台”须限定为原论证的能力，建议用上面的加强替换。这里没有推出不同口径的等号点全部互异。

## 4. 不能删除的条件

|改动|反查结果|
|---|---|
|对整个窗删掉 $\eta_0$|取 $a_0=(\log\ell)^{-1/2}$，反解 $t=\ell/f(a_0)$，则 $s\sim\kappa\ell/(2\log\ell)$，漏掉的对数项 $\nu\eta_0\log X_0\sim\nu\kappa\sqrt{\log\ell}$ 发散。|
|全窗把 $G_0$ 换成 $Y$|取 $s=\ell^{3/4}$，差值主项 $(4/3)\ell^{1/2}$，余项 $O(\ell^{3/8})$。|
|把两根预算直接搬到有界临界窗|取 $s=\ell^{1/3}$，$a_0\sim\sqrt\pi r$。下端目标超过 $tL$，因 $K/\sqrt\pi>L$。这只否定此参数选择。|
|用正增量发散判定已越界|取 $Y=\sqrt U$，仍有 $sr\to\infty$，正增量发散且为 $o(\log\ell)$，总差为负。|
|把最坏代价的越界逐条套给单位数组|一般输入 $f_n=1$，奇输入 $f_n=\sin(\pi n/2)$。在本窗内最终 $B>\pi/2$，对应函数给出最小峰值恰为一。|
