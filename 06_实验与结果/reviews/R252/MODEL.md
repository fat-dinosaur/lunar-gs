# 保护预算与共享动作的最坏倍率

[审查入口](README.md) · [单关系与直线](BASIC.md) · [完整矩形](GRID.md) · [五点反例](FIVE.md) · [一般有限算法](FINITE.md)

## 1　比较对象

复核 [R246 §1–2](../R246/BOUND.md)，沿用 [R244 共享读出](../R244/SHARED.md) 的一次观测条件。已知非零线性空间 $S=\operatorname{im} A\subseteq\mathbb R^n$，真值集合 $\varnothing\ne Z\subseteq S$ 有界。保护条件为

$$
(a_i-d_i)^2\le d_i^2+\tau^2 \quad(d\in Z,\ 1\le i\le n),\qquad \tau\ge0.
$$

最小化 $\sup_{d\in Z}\|a-d\|_\infty$。独立动作 $a\in\mathbb R^n$ 与共享动作 $a\in S$ 的最优半径分别记为 $r,R_S$。动作无须属于 $Z$。若 $r=0$，真值唯一，取该真值即得 $R_S=0$。零空间也只有此种情形。下文取 $r>0$，读数与预算同除以 $r$。定义

$$
\theta=\tau/r,\qquad
K_S(\theta)=\sup\{R_S : \varnothing\ne Z\subset S\text{ 有界},\ r=1,\ \tau=\theta\}.
$$

若读数用 px，则 $r,R_S,\tau$ 同用 px，$\theta,K_S$ 无量纲。地址尺度独立。固定预算比时，所求是所有允许真值集上最小的统一倍率。固定 $\tau>0$ 但允许尺度任变时，对 $\theta>0$ 再取上确界。指定传感器、动态范围或观测模型可能只允许其中一部分真值集。

闭包不改问题。所有下界都可用列出的有限个真值，也可用它们的逐点最小包围盒与 $S$ 的交。后者保留全部端点，等于逐行线性读数加有界误差的一次观测，观测取盒中心，误差界取半宽。这里允许设计这些界。

## 2　为何逐条检查极小关系足够

写 $f(x)=\sqrt{x^2+\theta^2}$。以当前归一化读数记 $\ell_i=\inf_Z d_i,\ h_i=\sup_Z d_i$。$x\pm f(x)$ 均非降，故误差限 $R$ 下的允许区间为

$$
I_i(R)=[h_i-\min(R,f(h_i)),\ \ell_i+\min(R,f(\ell_i))].
$$

$R\ge1$ 时各区间非空。共享可行等价于区间盒与 $S$ 相交。若不相交，盒内到 $S$ 的最近点减其正交投影得到一个法向量，在整个盒上内积严格为正。将此向量限制在原闭正交象限、$S^\perp$ 与单位 $\ell_1$ 面上，最大化其在盒上内积的最小值。目标在此象限线性，可取顶点。若顶点支撑内有两条独立关系，可以找到一个非零方向在该支撑内保持有向坐标和不变，沿正反微小扰动仍在此面，矛盾。故只需检查极小非零行关系的两个定向。这里重述 [R244 §2](../R244/SHARED.md) 的闭盒论证。

取一条定向极小关系 $\sum_{i\in C}\lambda_i A_i=0$，$w_i=|\lambda_i|,\ \sigma_i=\operatorname{sign}\lambda_i$。记

$$
W=\sum_C w_i,\quad L=\max_C w_i,\quad m=\min_C w_i,\quad
w(J)=\sum_J w_i,\quad H_i=\sup_Z \sigma_i d_i,\quad F_i=f(H_i).
$$

盒上内积最小值为 $\sum_C w_i\max(H_i-R,H_i-F_i)$。展开最大值，令 $J$ 为取第一项的坐标集。空集自动通过。故精确半径是 1 和所有定向关系、非空 $J\subseteq C$ 的下列商中最大者

$$
Q_J=\frac{N_J}{w(J)},\qquad N_J=\sum_Cw_i H_i-\sum_{C\setminus J}w_i F_i. \tag{1}
$$

单行关系为零行。两行关系中若 $A_i=tA_j,\ |t|\le1$，取 $a_i=t a_j$，误差与超出基线的平方损失分别乘 $|t|,t^2$。两类均不需放大。以下只讨论至少三行的极小关系。

## 3　保留预算的上界

任选 $k$，取闭包内一个达到 $H_k$ 的真值 $d$。设 $e_i=H_i-\sigma_i d_i$，由 $d\in S$ 得 $\sum w_iH_i=\sum w_i e_i$。用独立动作的单位误差以及有向动作同时满足 $a_i' \ge H_i-F_i$、$a_i'\le\sigma_i d_i+1$，有

$$
e_k=0,\qquad e_i\le2,\qquad e_i-F_i\le\min(1,2-\theta).
$$

**当 $0\le\theta\le1$。** 取 $w_k=L$。在 $J$ 内各项先按 2 计，其余按 1 计。若 $k\in J$ 可扣 $2L$，否则至少扣 $(1+\theta)L$，因为 $-F_k\le-\theta$。再独立地选 $k\in J$，至少扣 $2m$。两次分子相同，得到

$$
Q_J\le1+\frac{W-(1+\theta)L}{w(J)},\qquad
Q_J\le1+\frac{W-2m}{w(J)}. \tag{2}
$$

若第一式分子中的 $W-(1+\theta)L$ 为负，已不超过 1。故逐关系上界连同基准 1 为

$$
\max\left(1,\min\left\{1+\frac{W-(1+\theta)L}{m},\frac Wm-1\right\}\right).
$$

$\theta=0$ 即 R246 的 $B_C$。对任意预算仍可只用 $e_i-F_i\le1$ 和 $F_k\ge0$ 得该文原上界。

**当 $\theta\ge1$。** 取最大权的端点世界得到 $\sum w_i H_i\le2(W-L)$。每一项 $F_i\ge\theta$，故

$$
Q_J\le\theta+\frac{2(W-L)-\theta W}{w(J)}. \tag{3}
$$

右侧在 $w(J)=m$ 或 $W$ 取最大。连同基准 1 得

$$
\max\left(1,\frac{2(W-L)}W,\frac{2(W-L)-\theta(W-m)}m\right).
$$

(3) 本身对全部 $\theta$ 有效。$\theta\ge1$ 时可将 $2(W-L)$ 替换成一个几何相关的线性规划最优值，得到任意空间的[精确式](FINITE.md)。所有上界只用相同观测下的真值属于 $S$，没有将不可同时实现的端点拼成一个真值。
