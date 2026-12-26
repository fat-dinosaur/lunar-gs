# R109　有限窗半径确定近等号的整段损失

沿用[核对稿](CHECK.md)记号，基线 `fad409c`。下述为独立推论。令 $x=x_R\to T$，不要求单调、同侧或与 $T_R$ 可事先比较。设
$$
 \delta=(x-T_R)_+,\qquad
 \mathcal J_x(\delta)=
 \begin{cases}
  2x E_1(\log(2x/\delta)),&\delta>0,\\
  0,&\delta=0,
 \end{cases}
 \qquad E_1(v)=\int_v^\infty e^{-u}\,du/u.
$$
仅在 $0\le\delta=o(1)$ 使用此式。设 $M_R$ 为 SIDES (3) 的最小损失。

**结论。** 沿每一条上述序列，
$$
 \boxed{\begin{aligned}
 M_R(x)&=\mathcal J_x(\delta)+o(R^{-1}),\\
 G_R(x)&=G(T)-R\mathcal J_x(\delta)+o(1),\\
 R[I_R(x)-\log R-\kappa_B]
 &=\frac12-\frac{R}{x}\mathcal J_x(\delta)+o(1),
 \end{aligned}} \tag{12}
$$
其中 $I_R(x)=[D_R(xRq^R)-D_R(0)]/(xRq^R)$。即使 $R\mathcal J_x(\delta)\to\infty$ 仍是**绝对** $o(1)$，因此第三行不能随便把 $x$ 换成 T。$T_R$ 可换成 $t_R$，理由见下。没有用 $T_R-T$ 的定量估计。

## 1　会移动的折点不会留下 $1/R$ 常数

写 $\psi_n=\pi_n/y_n,\ y_n=hn^2/R$。对 $c\ge0$ 定义
$$
 H_R(c)=2\sum_{n\le R}(c\pi_n-\psi_n)_+,\qquad
 H(c)=2\int_0^\infty(c-1/y)_+e^{-y}\,dy
 =2\{c e^{-1/c}-E_1(1/c)\},
$$
$H(0)=0$。对任意 $c=c_R\to0^+$ 有
$$
 H_R(c)=H(c)+o(1/R). \tag{13}
$$
事实上令 $v=1/\sqrt R$，$p(u)=2hu e^{-hu^2}$，$f(u)=2e^{-hu^2}/u$，取 $F_c(u)=2(cp(u)-f(u))_+$ 并在零点取零。$H_R$ 是半轴步长 v 的梯形和截至 $u=\sqrt R$，截去尾部一致指数小。$F_c$ 从 $u_c=1/\sqrt{hc}$ 起才非零。在此点有导数跳跃，不能在整轴套二阶导连续的公式。对一阶导数有界变差的连续函数，每格与端点线性插值的积分差模至多 $v^2$ 乘该格一阶导数变差（斜率与格内均值之差受变差控制）。相加得到常数倍 $v^2{\rm Var}(F_c')$。折点跳幅至多 $2|cp'(u_c)-f'(u_c)|$，余下变差由 $2\int_{u_c}^\infty(c|p''|+|f''|)$ 控制。两者均趋零。即便折点长到窗外也适用。故有 (13)，允许 $c_R=0$ 的子列。

对 $0\le\eta=o(1)$ 引入辅助有限问题
$$
 B_R(\eta)=\min\left\{\sum\psi_n z_n:
 0\le z_n\le 2x,\quad \sum\pi_n z_n\ge\eta\right\}.
$$
其值等于 $\max_{c\ge0}(c\eta-xH_R(c))$。逐项成本收益比 $1/y_n$ 递减，从最大 n 开始填至恰好达到质量，最后一槽允许部分填充，取该槽比值即实现对偶等号。$\eta=0$ 取 $c=0$。任意固定 $U>0$ 上方的槽总质量趋于 $2T e^{-hU^2}>0$，所以最末填入的槽也有 $n/\sqrt R\to\infty$，其乘子趋零。

连续问题的最大值为 $\mathcal J_x(\eta)$，因为 $H'(c)=2e^{-1/c}$，故极值乘子为 $1/\log(2x/\eta)$（零点按零处理）。用各自乘子互测，(13) 给
$$
 B_R(\eta)=\mathcal J_x(\eta)+o(1/R). \tag{14}
$$
$\partial_\eta\mathcal J_x=1/\log(2x/\eta)\to0$，因此任意两个非负 $o(1)$ 的质量若只差 $O(1/R)$，则其最优损失只差 $o(1/R)$。这是消去商范数误差的关键，不能仅以折点处的点态形状代替。

## 2　从商约束到有限问题

令 $z_n=x-d_n\in[0,2x]$。先说明在 $\sum a_nz_n=o(1)$ **或** $\sum\psi_nz_n=o(1)$ 的任一情形下均有
$$
 \sum |a_n-\psi_n|z_n=o(1/R). \tag{15}
$$
由核对稿 (6) 两种前提等价。固定 $L>0$，在 $x_n=n/\sqrt R\le L$ 上，$\psi_n\ge 2e^{-hL^2}/(L\sqrt R)$，所以 $\sum z_n/\sqrt R=o(1)$ 在此段成立。(6) 立刻给内段误差 $o(1/R)$。外段直接求和至多 $C_B/[R(1+L)^2]$，最后令 L 增大。若只用全列范数 $O(1/R)$，将无法识别 (12) 的常数。

由 (A)，可行 d 必须满足
$$
 \sum\pi_n z_n\ \ge\ \eta_-=\big[s_R(x-T_R)-K/R\big]_+ .
$$
反向，在 $\eta_+=[s_R(x-T_R)+K/R]_+$ 处取辅助问题的恰好填满解。对足够大的固定 K，若 $\eta_+>0$，$\sum\pi_n d_n=s_RT_R-K/R>0$，再用 (A) 可证可行。$\eta_+=0$ 时全正目标已可行。两个质量均为 $\delta+O(1/R)$。$M_R$ 的最优解损失趋零，$B_R(\eta_+)$ 的最优解损失由 (14) 也趋零。分别用 (15) 夹逼得
$$
 B_R(\eta_-)-o(1/R)\le M_R(x)\le B_R(\eta_+)+o(1/R).
$$
结合 (14) 得第一行。再用[饱和刚性](CHECK.md)和 $G_R(0)\to C$ 得 (12) 全部结论。这里更换标尺只需 $|T_R-t_R|=O(1/R)$，不必耗用任意幂等价。无误差地说，若 $x\le T_R$ 则 $M_R(x)=0$。反向用 $a_n>0$ 也成立，其严格正性可由 [R093 的正号证明](../R093/LIMIT.md) 中零阶 Taylor 和的严格差推出。

## 3　窗口宽度、恒等号及反例

对 $\delta>0$ 令 $Y=\log(2x/\delta)$。一次分部积分给
$$
 \frac{\delta}{Y+1}\le\mathcal J_x(\delta)\le\frac{\delta}{Y}.
$$
因此 $R\mathcal J_x(\delta)$ 与 $R\delta/\log R$ 具有完全相同的扩展极限和聚点（只在后者有界时可断言二者相差 $o(1)$）。确切地，对任意固定正 a，取 $\delta=a\log R/R$ 时二者都趋 a。趋 0 和趋无穷由单调比较，任一其余序列再取子列。由此可列出如下结论。

1. $R[I_R-\log R-\kappa_B]\to1/2$ 当且仅当 $(x_R-T_R)_+=o(\log R/R)$。在 $x_R\equiv T$ 时只需控制半径**不足**的正部，不能把 $T_R\to T$ 单独当成证据。
2. $x_R=T_R+a\log R/R$，固定实数 a，给出 $G_R\to G(T)-a_+$，增量次项系数趋 $1/2-a_+/T$。若 $x_R=T_R+R^{-1/2}$，则 $G_R\to-\infty$。这是实际带限模型中的序列，定义依赖有限窗半径；未必总在 T 右侧。
3. 若另有 $T_R\ge T+c_B R^{-1/3}$，则即使 $x_R-T=o(R^{-1/3})$，也有 $x_R<T_R$，(12) 的增量系数为 $1/2$。若给出的裕量是交替预算 T 下插值场满足 $\|g\|_\infty\le 1-c_B R^{-1/3}$，由齐次性得到 $T_R\ge T/(1-c_B R^{-1/3})$。若直接给在 $T+c_B R^{-1/3}$ 的可行性，也已足够。两者均使任意样本半径 $t_R$ 留有同阶正裕量。若只给 $|T_R-T|=O(R^{-1/3})$ 或只给距离下界而方向未知，则不能推出此结论。反号 $T_R\le T-c_B R^{-1/3}$ 时，恒取 T 反而有 $G_R(T)\to-\infty$。
4. 正裕量不意味着所有 $x_R\to T$ 都继承同一结论，第 2 点的序列仍然适用。更窄窗口的位置取决于 $T_R$ 本身，未证明它恰比 T 多固定倍数的 $R^{-1/3}$。同理，(12) 给出的是值，不允许直接对 $o(1)$ 求导。
