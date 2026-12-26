# R103　等号处的临界增量

在 [R088 临界窗](../R088/WINDOW.md) 的固定带宽标量模型，令
\[
 \epsilon_R=x_R Rq^R,\quad
 G_R(x)=D_R(xRq^R)/q^R-xR A_R,\qquad
 G(x)=C_*\bigl[1-(x/T)^2+2(1-q)x/T\bigr].
\]
这里 $D_R$ 为以正负整数窗恢复原点导数的最小最大误差，$A_R$ 为普通截断 $P_R$ 的正弦系数绝对和。沿用 [RADIUS](RADIUS.md) 的 $T,C_*,t_R$，其中 $t_R$ 专指插值半径除以 $Rq^R$，数据预算系数另用 $x_R$。

**定理。** 若 $x_R\to T$ 且
\[
 \limsup_R R^{1/3}(x_R/T-1)<h^{1/3}/25, \tag{1}
\]
特别是每个 R 都取 $x_R=T$，则
\[
 \boxed{\displaystyle G_R(x_R)\to G(T)=2\pi\sqrt q\,(1-q),}
 \qquad
 \boxed{\displaystyle
 \frac{D_R(\epsilon_R)-D_R(0)}{\epsilon_R}
 =\log R+\gamma_E-\log h+\frac{1}{2R}+o_B(R^{-1}).} \tag{2}
\]
在等号处还得到构造给出的单边界
\[
 G_R(T)\ \ge\ G(T)-\frac{2 C_* h^{1/3}}{25}R^{-1/3}
                       -K_B R^{-1/2}. \tag{3}
\]
此系数只属于下界。任意从上侧逼近 T 的序列未必符合 (1)。

## 优先给出不依赖余项计算的证明

由 [RADIUS 定理](RADIUS.md)，(1) 使指定纯交替样本 $d_n=x_R$ 自某处起精确可行。对任一实现这些样本的单位球奇场，$m_R=x_R\sum_n\pi_n\to T$。由 [R088 的载波抽取](../R088/CARRIER.md) 第 2、3 节，每个子列都可进一步取子列使归一残差收敛，极限盘函数 F 满足 $|F|\le1,\ F(-q)=-1$。故 $F\equiv-1$，式 (5)、(8) 给
\[
 q^{-R}\bigl(g'(0)-S_{P_R}(g)\bigr)\to G(T).
\]
这里使用的是截面上界证明中的刚性。它适用于闭带分布谱，且主部的负频几何尾排除了额外端点分布。纯交替数据有 $S_{P_R}(g)=x_RRq^R A_R$，由恢复对偶得 $\liminf G_R(x_R)\ge G(T)$。

上侧只需 [R088 严格内部的极限](../R088/WINDOW.md) 与凹性。固定 $0<a<b_0<T$，充分大 R 有
\[
 G_R(x_R)\le G_R(b_0)+(x_R-b_0)
                 \frac{G_R(b_0)-G_R(a)}{b_0-a}.
\]
取上极限再令 $b_0\uparrow T$ 即得所需上界。这与 R102 在 `fad409c` 的 `SIDES.md` 一致。代入
\[
 \frac{D_R(\epsilon_R)-D_R(0)}{\epsilon_R}
 =A_R+\frac{G_R(x_R)-G_R(0)}{x_R R},\qquad
 G_R(0)\to C_*,
\]
并使用普通截断权和展开。$R^{-1}$ 的系数为
\[
 \frac{1-2h+3h^2}{4h}+\frac{C_*}{T}(1-2q)
 =\frac12,
 \qquad q=\frac{1-h}{1+h},\quad C_*/T=\frac{1-h^2}{4h}.
\]
这就给出 (2)。此推导无需任何无噪基线的定量收敛速度。

## 构造场的导数和单边余项

这里给出另一条下界证明。只计算 [GLOBAL](GLOBAL.md) 的具体场与 [RADIUS](RADIUS.md) 的补矩场，无需对任意场抽取极限。定义
\[
 \mathcal E_R(g)=q^{-R}\bigl(g'(0)-S_{P_R}(g)\bigr),\qquad
 \mathcal A_{R,+}(z)=\sum_{j\ge0}a_j z^j.
\]
就本节的具体构造，
\[
 \mathcal E_R(g_R^*)= \sqrt{\pi/h}\,\mathcal A_{R,+}(-q)+O_B(R^{-1}).
 \tag{4}
\]
事实上，对 $i=R+j$ 用 [RADIUS 式 (4)](RADIUS.md)，代入 [R088 截面](../R088/CARRIER.md) 的残差尾
$\sum_{j\ge0}(-1)^{R+j} c_{R+j}u^*_{R+j}$。由
\[
 \sqrt R\,q^{-R}c_{R+j}
 =\sqrt{\pi/h}\,q^j\sqrt{R/(R+j)}\,(1+O_B((R+j)^{-1})),
\]
$|a_j|\le C_B$，反射项 $a_{-2R-j}=O_B(q^{2R+j})$，总余项受 $C_B\sum_{j\ge0}q^j(1+j)/R$ 控制。补矩场满足 $|\mathcal E_R(J_R)|\le C_B\|J_R\|_\infty$，由同页式 (3) 和几何尾可见。

由 $\mathcal A_R(z)=-(1+qz)O(z)M_R(z)/(z+q)$，去极点后在 $-q$ 的有限值直接由分子导数给出。于是
\[
 \sqrt{\pi/h}\,\mathcal A_{R,+}(-q)
 =C_*\bigl[2(1-q)M_R(-q)-(1-q^2)M_R'(-q)\bigr].
\]
以 $-q$ 为中心取固定内紧圆盘，有
\[
 M_R(z)=1+\frac{1+z}{50k(1-z)}+O_B(R^{-1/2}),
 \qquad
 (1-q^2)\frac{M_R'(-q)}{M_R(-q)}
 =\frac{h}{25 k}+O_B(R^{-1/2})
 =\frac{2h^{1/3}}{25}R^{-1/3}+O_B(R^{-1/2}).
\]
导数余项用同一展开在稍大圆盘上的 Cauchy 界。将 (4) 乘 $\lambda_R=m_R/(T M_R(-q))$ 再加补矩项，得
\[
 \mathcal E_R(g_R)=L_R m_R+O_B(R^{-1}),\qquad
 L_R=\frac{C_*}{T}
 \left[2(1-q)-(1-q^2)\frac{M_R'(-q)}{M_R(-q)}\right]. \tag{5}
\]
当 $d_n=T$，$m_R=T(1+O_B(R^{-1}))$，代入即得 (3)。式 (5) 在 $d_n=x_R$ 满足 (1) 时同样给出 (2) 的所需下界。
