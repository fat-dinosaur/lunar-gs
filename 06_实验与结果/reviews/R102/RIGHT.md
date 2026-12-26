# R102 · 超过有限窗半径后的第二个尺度

固定 [PLAN](PLAN.md) 的带宽。下文 $x=x_R\to T$，$d=(x-T_R)_+$，$T_R$ 是 [PROFILES](PROFILES.md) 的纯交替半径。若 $d>0$，写 $Y=\log(2x/d)$。$M_R$ 仍指 [SIDES 式 (3)](SIDES.md) 的最小损失。所有对 $d\ge R^{-L}$ 的断言允许任意**固定** $L>0$，也允许只在相应子列上成立。

## 增量的完整分层

**定理。** 有
\[
 M_R(x)\sim \frac dY \qquad(d\ge R^{-L}).
 \tag{26}
\]
$d=0$ 时 $M_R=0$，$0<d\le R^{-L}$ 时 $M_R=O_L(R^{-L}/\log R)$。特别地，令 $z_R=R(x-T_R)_+/\log R$。若 $z_R\to z\in[0,\infty]$，则
\[
 G_R(x)\to G(T)-z,\qquad
 R\bigl(I_R(x)-\log R-\kappa_B\bigr)\to\frac12-\frac zT .
 \tag{27}
\]
反过来，这两种极限任一存在（允许 $-\infty$）就有相应的 $z_R$ 极限。等号系数 $1/2$ 的充要条件是 $(x-T_R)_+=o(\log R/R)$。$T_R$ 在以上结论中都可换为任意奇数据半径 $t_R$，因 [PROFILES (8)](PROFILES.md)。这些结论只依赖两篇前置推导和标量工作证明，未用有限载波的定量估计。$T_R$ 与 $T$ 的差则由 [TANGENT (21)](TANGENT.md) 给出锐阶。

### 对数区内的相对控制

记 $y_n=hn^2/R$，故 $\psi_n=\pi_n/y_n$。给定固定 $A>0$，在 $y_n\le A\log R$ 一致有
\[
 a_n=(1+o(1))\psi_n,\qquad
 \left\|S_R(e_n)-\frac{\pi_n}{s_R}S_R(\mathbf1)\right\|=o(\pi_n).
 \tag{28}
\]
给定任意固定 $L'>0$，取 $A$ 充分大，上述区域外的 $a_n,\pi_n,\|S_R(e_n)\|$ 各自和都是 $O(R^{-L'})$。商元素控制及其尾界即 [PROFILES (10)–(11)](PROFILES.md) 及其证明。

核实 $a_n$。$y_n\le(\log R)/2$ 时直接用该页 (6)，相对误差 $O(R^{-1/2}(1+\log R)^{1/2})$。较大 $y_n$ 时，和式 $\sum_{j<R}c_jb_{j,n}$ 只有 $j\ge n-1\gtrsim\sqrt R$ 有贡献。取任意大的固定 $D>A$，在 $h n^2/j\le D\log R$ 上，由该页 (5) 的高阶展开和 $c_j$ 的首阶估计，一致有
\[
 c_j b_{j,n}=(1+o(1))j^{-3/2}p(n/\sqrt j).
\]
事实上各保留多项式除以首项后只多固定对数幂，衰减因子为 $j^{-1}$ 或更小。第 $K$ 阶余项有相对界 $O(R^{-K/2+D})$，可取 $K>2D+2$。在 $h n^2/j>D\log R$ 上，所有保留项及同样的首项可用 $C_K R^{-D/2}$ 逐项控制，余项为 $O_K(R^{-K/2})$。即使对 $j,n\le R$ 都求和，也可先取 $D$ 再取 $K$ 使总误差小于任意指定逆幂。这里在 $j<n-1$ 遗漏的模型项也在后一段。最后 $j^{-3/2}p(n/\sqrt j)=2hn j^{-2}e^{-hn^2/j}$ 在 $0<j\le R$ 上单调递增（$y_n>2$），积分为 $\psi_n$，上端误差相对值至多 $y_n/R$。这证明第一式。要得尾界，可先取 $D$ 相对 $L'$ 充分大，再对 $y_n>D\log R$ 直接使用后一段估计，或在 $A\log R<y_n\le D\log R$ 用已证相对界与高斯尾。

### 可行性的标量约束

取损失向量 $l_n=x-d_n\in[0,2x]$，记 $b_l=\pi\cdot l$。由 (28) 得
\[
 \left|\|S_R(x\mathbf1-l)\|-\frac{|x-b_l/s_R|}{T_R}\right|
 \le o(1)b_l+O(R^{-L'}).
 \tag{29}
\]
取 $L'>L+2$，则对 $d\ge R^{-L}$ 的可行数组必有 $b_l\ge(1-o(1))d$。反过来，若 $b_l\to0$ 且 $b_l\ge(1+c)d$（任意固定 $c>0$），也必可行。这两个结论都不需要在边界上判定精确等号。

对 $1\ll U\le A\log R$，单调求积有
\[
 \sum_{y_n\ge U}\pi_n=e^{-U}(1+O_A(\sqrt{\log R/R})).
 \tag{30}
\]
确实在下限附近首格质量至多 $O(\sqrt{U/R}\,e^{-U})$，超窗尾指数小。令 $U=Y+\sqrt Y$，取 $A$ 充分大。对任意可行数组，$y_n>U$ 部分 $b_l$ 至多 $2x e^{-U}(1+o(1))=o(d)$。其余格点由 (28) 得 $a\cdot l\ge(1-o(1))d/U$。反向取 $U=Y-\log(1+2c)$，仅将 $y_n\ge U$ 的样本翻为负饱和，即 $l_n=2x$，其余为零。此时 $b_l=(1+2c+o(1))d$，可行且 $a\cdot l\le(1+2c+o(1))d/U$，用 (28) 的尾界消去对数区以外的格点。令 $c\downarrow0$ 完成 (26)。

小于 $R^{-L}$ 的情形用 $M_R(x)/x$ 的单调性，因按 $x$ 归一后的可行集随 $x$ 增大而缩小。最后用 [SIDES (4)、(2)](SIDES.md)。$z_R\to z\in(0,\infty)$ 时 $Y\sim\log R$，$z_R\to\infty$ 时 $Y\le (1+o(1))\log R$。若 $z_R\to0$，对 $d\ge R^{-2}$ 用 $Y\ge(1-o(1))\log R$，否则用小量情形。子列紧性给逆命题。

## 最优规则的右侧阶

对所有最优规则，若 $d\ge R^{-L}$，则
\[
 W_R(x)\le -(1-o(1))\,\frac RY.
 \tag{31}
\]
若进一步 $d/(R^{-4/3}\log R)\to\infty$，则
\[
 W_R(x)\sim-\frac RY,\qquad
 \left\|Y(\beta-a)+\pi\right\|_1\to0.
 \tag{32}
\]
特别地，$d$ 介于 $R^{-4/3}\log R$ 和 $(\log R)/R$ 两个尺度之间且与两边的比值分别趋于 $\infty$ 和 0 时，增量系数仍为 $1/2$，最优权和却已损失 $\sim 1/Y$。不将该充分范围的下沿解释为新的确切阈值。

### 互补松弛给出的单侧

沿用 [TANGENT (25)](TANGENT.md) 的 $v,\beta,K_R$。其证明加上 (28) 得对数区内逐项
\[
 |v_n|\le (K_R+C_B)(1/T_R+o(1))\pi_n.
 \tag{33}
\]
因 $s_R\to1$，对 $d=e_n$ 应用商范数即可。取原问题达到最大正导数的奇场（闭球紧区间上一致收敛且导数也收敛）。对应样本必有 $\beta_n>0\Rightarrow l_n=0$，因对偶等号要求 $\beta\cdot d_{\rm data}=x\|\beta\|_1$。由 (29)、(30)，在 $y_n\le Y+\sqrt Y$ 中至少有一个 $l_n>0$。该格满足 $R a_n\le |v_n|$，再用 (28)、(33) 得 $K_R\ge (1-o(1))T_R R/Y$。而 $G_R(x)\le C_B$，故 $W_R=(G_R-K_R)/x$ 给 (31)。这里未用切线速率。

### 余项与右割线

为将割线法推进到 $Rd/Y\to0$ 的一部分，需定量控制剩余导数。按 [TANGENT (20)](TANGENT.md) 对 $\Phi_0$ 再乘 $-(w+w^{-1}+2)$。该因子在零端有界，在末端二次消失，边界绝对值均值按 $P$ 权为 2，故同一估计给
\[
 -L'(0)-2L(0)\le2+O_B(R^{-1/3}),\qquad
 E_R(g)\ge C[-2+(4-2q)\sigma]-O_B(R^{-1/3}).
\]
这里 $L(w)$ 沿用该页的解析函数，与本页的固定指数 $L$ 无关。对任意可行样本有 $b_l\le C \log R\, a\cdot l+O(R^{-2})$，由 (28)–(30) 取足够大 $A$ 得到。因 $x=T+O_B(R^{-1/3}+d)$，以最小损失者给下界，用 (17) 对任意可行数组给上界，得
\[
 G_R(x)=G(T)-R M_R(x)
 +O_B(R^{-1/3}+d+\log R\,M_R(x)).
 \tag{34}
\]
在 (32) 的范围，右侧余项为 $o(Rd/Y)$。在 $x,x+d$ 同时用 (26)、(34)，后者的 $Y$ 只差有界量，故每个超梯度均满足
\[
 W_R(x)\ge\frac{G_R(x+d)-G_R(x)}d
 =-(1+o(1))R/Y.
\]
与 (31) 合并即得 (32) 第一式。若只求 $Rd/Y$ 有正下界的范围，用 [SIDES (4)](SIDES.md) 即可，因其 $o(1)$ 已足够。

须注意 (25) 单独只给方向近似。由 (32) 第一式和 $G_R\le C_B$，有 $K_R=O(R/Y)$，故 (25) 给 $v=\alpha_R\pi+O_{\ell^1}(1/Y)$、$|\alpha_R|=O(R/Y)$。对固定 $U$，$y_n\le U$ 的格点由 (28) 知 $Ra_n+\alpha_R\pi_n\ge0$，其余格点的负部总和至多 $O(R/Y)\sum_{y_n>U}\pi_n$。先令 $R\to\infty$、再令 $U\to\infty$，故 $\sum(-Ra_n-v_n)_+=o(R/Y)$，$\alpha_R\sim-R/Y$。这给 (32) 的全列结论。

### 量词和未闭合范围

在 $0<d\le O(R^{-4/3}\log R)$ 且 $d\ge R^{-L}$ 时，(31) 与超梯度单调性仍给双侧阶 $-W_R(x)\asymp_L R/\log R$。确实可将 $x$ 与 $T_R+R^{-4/3}(\log R)^2$ 比较，后者由 (32) 给 $-W_R\sim3R/(4\log R)$。若 $\log(1/d)/\log R\to4/3$，上述界夹出同一常数 $3/4$。更一般地，只要该比值趋于 $p\in(0,4/3]$，即有 $-W_R\sim R/(p\log R)$。尚未确定 $p>4/3$ 的最优常数、超多项式小的正超额和 $x=T_R$ 的斜率。恒取 $T$ 与恒取 $T_R$ 是两个不同问题。
