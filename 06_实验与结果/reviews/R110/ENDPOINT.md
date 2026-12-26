# R110　临界等号的样本补齐与推论边界

沿用 [R088 PROFILE](../R088/PROFILE.md)、[CARRIER](../R088/CARRIER.md)、[UNIFORM](../R088/UNIFORM.md)、[WINDOW](../R088/WINDOW.md) 的实奇模型、范数与常数。这里使用 E023 已有的 $c_j$ 渐近、$A_R$ 展开和**固定内点** $G_R(t)\to G(t)$。新增输入是 [R103 的全轴引理及本次复核](GLOBAL_AUDIT.md)。不用端点反向构造作前提。记 $P_R$ 的绝对权和为 $A_R$，复载波写 $\mathcal A_R$，避免混同。

**结论。** 对固定 $0<B<\pi$，$G_R(T)\to 2(1-q)C_*$，对应 E023 `tr:second` 的恢复误差式可延至 $t=T$。下面另外给任意符号的立方体可行半径下界。最优权和在该点的 $1/R$ 项没有随之证出。

## 一　相邻窗矩的定量界

设 $w(y)=(1-b^2+\cos y)/b^2$，$f_j(y)=q^j\sin y\,T_j(w(y))$。其正弦系数为 $q^j b_{j,n}$，数组对超阶 n 补零。对 $j\ge1$ 有
\[
 \sum_n q^j b_{j,n}=\frac{c_*}{\sqrt j}(1+O_B(j^{-1})),\qquad
 \sum_n q^j|b_{j,n}|=\frac{c_*}{\sqrt j}(1+O_B(j^{-1})),
 \qquad c_*=\sqrt{h/\pi}. \tag{1}
\]
先看带符号和。每个 $\sin(ny)\cot(y/2)$ 在 $[0,\pi]$ 的积分为 $\pi$，由相邻两项的差为 $\cos(ny)+\cos((n+1)y)$ 得到。故该和等于
\[
 \frac{q^j}{\pi}\int_0^\pi (1+\cos y)T_j(w(y))\,dy .
\]
在固定小邻域 $g=\operatorname{arcosh} w$，$\ell=-\log q-g=y^2/(4h)+O_B(y^4)$ 且 $\ell\gtrsim_B y^2$。$q^jT_j(w)=\frac12e^{-j\ell}+\frac12q^j e^{-jg}$。与 $\pi^{-1}e^{-jy^2/(4h)}$ 比较，主积分核误差为 $O_B((y^2+jy^4)e^{-c_Bjy^2})$，积分 $O_B(j^{-3/2})$。另一个指数和远段均指数小，因 $w$ 最低为 $-1$，离开零后增长率严格下降。

取绝对值只损 $O(q^j)$。将 $T_j$ 在 $\cos y$ 处按增量 $(b^{-2}-1)(1+\cos y)$ 精确 Taylor 展开。正阶的 $T_j^{(l-1)}(\cos y)$ 是余弦系数非负的多项式，因为 $T_n'=n U_{n-1}$ 的余弦系数非负，迭代即可。其负 y 导数为 $\sin y\,T_j^{(l)}(\cos y)$，正弦系数非负，再乘 $(1+\cos y)^l$ 仍保持非负。零阶 $\sin y\cos(jy)$ 的绝对权和至多 1。这证明 (1)。

更关键的是
\[
 \|f_j-f_{j-1}\|_{\mathcal A}=O_B(j^{-3/2}). \tag{2}
\]
在零端主项提取 $\sin y\,e^{-(j-1)\ell}(e^{-\ell}-1)/2$。其模、导数模分别至多 $C_B y^3 e^{-c_Bjy^2}$、$C_B(y^2+jy^4)e^{-c_Bjy^2}$。其余部分连同导数指数小，跨 $w=1$ 用 $|T_j'|\le j^2\exp(j\operatorname{arcosh}(\max(1,w)))$。故差的二范数及导数二范数分别为 $O_B(j^{-7/4})$、$O_B(j^{-5/4})$。Parseval 后用权 $1+n^2/j$ 作 Cauchy–Schwarz，绝对和至多 $O_B(j^{1/4}j^{-7/4})$。这一步给相邻矩的速度，仅有 PROFILE 中的 $o(1)$ 不够保证补矩消耗小于增益。

## 二　任意有界数组的精确插值

目标为 $y_n=(-1)^{n-1}Rq^R d_n$，$|d_n|\le t$，$1\le n\le R$。定义有限窗线性泛函
\[
 \widehat m=\frac{\sqrt R}{c_*}\sum_{n=1}^R q^{R-1}b_{R-1,n}d_n.
\]
由 (1)，$|\widehat m|\le t(1+O_B(R^{-1}))$，常数数组 $d_n=t$ 时 $\widehat m=t(1+O_B(R^{-1}))$。先取 $\lambda g_R^*$，其中
\[
 \lambda=\frac{\widehat m}{T M_R(-q)},\qquad
 T=\frac{\pi(1-q^2)}{\sqrt q},\qquad C_*=\pi\sqrt q .
\]
这允许负号。载波 $\lambda\mathcal A_R=-\lambda O M_R/B_q$ 的极点留数是 $-(1-q^2)O(-q)\widehat m/T=-q c_*\widehat m$。记 Laurent 系数为 $a_i$，负下标 $a_{-j}=c_*\widehat m(-q)^j$。由余弦正交性，候选场的第 l 阶矩为 $(-1)^R\sqrt R(a_{l-R}+a_{-l-R})$，包括 $l=0$。实际所需矩为 $(-1)^l Rq^R\sum_n b_{l,n}d_n$。

记差为 $\Delta u_l$。对 $1\le j\le R/2$，用 (2) 从 $R-j$ 望远镜求和到 $R-1$，并计入反射项，
\[
 \frac{|\Delta u_{R-j}|}{\sqrt R}
 \le C_B t\left(\frac jR q^j+q^{2R-j}\right).
\]
对 $j>R/2$，用 (1) 及 $l=0$ 的直接界，右端可换成 $C_B t\sqrt R\, q^j$。于是
\[
 R^{-1/2}\sum_{l<R}(R+1-l)^2|\Delta u_l|\le C_B t/R . \tag{3}
\]

为核对补矩的精确性，令 $\beta_j=\Delta u_0+2\sum_{l=1}^j\Delta u_l$，$Z_j=\sin((j+1/2)\theta)-\sin((2R+3/2-j)\theta)$，取
\[
 J(x)=\frac1{\pi b}\int_0^\pi
 \sin(x\omega)\frac{\sum_{j<R}\beta_j Z_j}{d(\theta)}\,d\theta .
\]
因 $\sin\omega\,(1+2\sum_{l=1}^j\cos(l\theta))=2bd(\theta)\sin((j+1/2)\theta)$，半整数正交性给出全部 $\beta_j$，反射频率不落回窗内。由三角可逆性，$\lambda g_R^*+J$ 精确插值。$Z_j=2\cos((R+1)\theta)\sin((j-R-1/2)\theta)$，故 [UNIFORM (5)](../R088/UNIFORM.md) 的消零振幅估计与 (3) 给
\[
 \|J\|_\infty\le C_B R^{-1/2}\sum_{j<R}(R+1-j)|\beta_j|
 \le C_B t/R.
\]
直接取绝对值得正弦谱测度变差 $O_B(\sum|\beta_j|)=O_B(t/\sqrt R)$。因此整场保持带限，且
\[
 \|\lambda g_R^*+J\|_\infty\le
 \frac{t}{T}\left[(1+O_B(R^{-1}))\,\frac{\|g_R^*\|_\infty}{M_R(-q)}
                    +O_B(R^{-1})\right]. \tag{4}
\]
**不能**先补齐样本再把超预算场随意缩回。这里从留数选定倍率后才补矩。仅用 GLOBAL (4) 和内点增益已保证 $t=T$ 严格可行，留有 $(h^{1/3}/25+o_B(1))R^{-1/3}$ 的保证余量。再用本次全轴复核的 (A)，可得 [WINDOW](../R088/WINDOW.md) 定义的可行半径
\[
 \frac{\rho_R}{TRq^R}\ \ge\
 M_R(-q)\left[1+\left(\sqrt{3a_*}+o_B(1)\right)\delta/k\right]. \tag{5}
\]
这是构造下界，未证明最优半径的匹配上界。$O_B(R^{-1})=o_B(\delta/k)$ 是保留第二个增量的原因。

## 三　临界函数值

取 $d_n=t_R\to T$，且 $t_R\ge0$。例如对任意固定 $c<\sqrt{3a_*}$，允许 $t_R\le T M_R(-q)(1+c\delta/k)$。由上节得到可行场。样本已精确交替，故 $S_{P_R}=t_R Rq^R A_R$。算导数残差时，$J$ 的变差乘 $\sup_{[-B,B]}|x-P_R(x)|=O_B(q^R/\sqrt R)$，总计 $O_B(q^R/R)$。

载波的所有 Laurent 系数一致有界，因为 $|M_R|\le7$ 在圆上且 $|O|$ 可积。由 $c_l=q^l\sqrt{\pi/(hl)}(1+O_B(l^{-1}))$，从 $l=R$ 起的导数残差除 $q^R$ 后为
\[
 \sqrt{\pi/h}\sum_{j\ge0}(-q)^j a_j+O_B(1/R).
\]
这里 $\sqrt{R/(R+j)}$ 换成 1 的误差至多 $j/R$，反射项为 $O_B(q^{2R})$。上式之和等于去掉极点后的解析部分在 $-q$ 的值。令 $F=-\lambda M_R$，沿用 CARRIER (8) 的代数恒等式，无需 F 属于 Schur 类。得
\[
 G_R(t_R)\ \ge\
 C_*\frac{\widehat m}{T}
 \left[2(1-q)-(1-q^2)\frac{M_R'(-q)}{M_R(-q)}\right]-O_B(R^{-1}).
 \tag{6}
\]
在 $-q$ 的固定复邻域可逐项展开，括号中被减项为 $h/(25k)+12\delta/h+O_B(k^{-2})$，趋于零。故下极限至少为 $2(1-q)C_*$。

反向用凹性即可。固定 $0<s<t<T$，大 R 下 $t_R>t$，
\[
 G_R(t_R)\le G_R(t)+(t_R-t)\frac{G_R(t)-G_R(s)}{t-s}.
\]
先用 E023 已证的固定内点极限 $G(x)=C_*[1-(x/T)^2+2(1-q)x/T]$，再从左令 $s,t\to T$，得上极限不超过 $G(T)$。因此上述序列均满足
\[
 \boxed{G_R(t_R)\to 2(1-q)C_*}.
\]
结合 $G_R(0)\to C_*$ 和 $A_R$ 的展开，有
\[
 \frac{D_R(t_RRq^R)-D_R(0)}{t_R Rq^R}
 = A_R+\frac{C_*(1-2q)}{TR}+o_B(R^{-1})
 =\log R+\kappa_B+\frac{1}{2R}+o_B(R^{-1}).
\]
此处只适用于上述序列，不包括任意从右逼近的速率。更不能令 B 随 R 接近 0 或 $\pi$。

## 四　未闭合的斜率

由左割线，$R[N_R(TRq^R)-A_R]$ 的上极限至多 $G'(T)=-2q C_*/T$。右侧现有可行区间长度为 $O_B(R^{-1/3})$，若无同尺度更小的函数值误差，不能直接除以该长度取斜率。示意反例是局部凹函数
\[
 \widetilde G_R(x)=G(x)+K R^{-1/3}x-\eta(x-T)_+,\qquad \eta>0 .
\]
它在所有固定内点和 T 有相同极限，且 K 足够大时可在上述右邻域高于 (6) 的下界，但在 T 的右导数趋于 $G'(T)-\eta$。这只反驳从这些估计推出所有超梯度极限的推理。未声称它来自带限问题。更宽的超临界过渡、半径上界和权和的临界次项仍待证明。
