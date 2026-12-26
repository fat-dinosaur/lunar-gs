# E028　Bellec 对照的推导与反例

复核依据是 `fa83f01:03_参考文献/线性方向的单侧保护/最近先例归约.md` 第 2 节 对 Bellec (2018) 式 (2.7)、(3.3)、p.39 逐对指数式的转述，以及 [E026 定义](../blind_linear_risk/METHOD.md) 和 [本次计划](PLAN.md)。本次未重新核读外部论文。末节独立证明所用指数式，并给出一个更紧常数，未将其加入预定数值对照。

## 一项余量的尺度与费用

固定一景、一个真参数 $t$、一个损失 $Q$ 及一个余弦方向 $Hy$。写 $\Sigma_t=LL^\top$，取可逆方根。这里两端均正定，[周期核](../guarded_detail/segments.py) 的单轴符号为 $14+12\cos\omega+4\cos^2\omega\ge6$，故线段全程正定。设

$$
 y=\mu+L\xi,\quad \xi\sim N(0,I),\quad q=QHy,\quad
 K=L^\top QHL,\quad E=q^\top L\xi,\quad v=q^\top\Sigma_t q .
$$

白化 $Y'=L^{-1}y$ 后取辅助候选 $z=\rho K Y'=\rho L^\top q$ 与零，$\rho>0$ 在给定 $t$ 时事先固定。于是 $z=M\xi+b$，$M=\rho K$，$b=\rho L^\top QH\mu$ 任意固定。逐对量为 $2(\xi^\top z-\operatorname{tr}M)=2\rho(E-\operatorname{tr}K)$，且 $\|z\|^2=\rho^2v$，$\phi=\max(1,\|M\|_{\rm op}/2)$。对

$$
 \mathbb E\exp\!\left(\frac{2\rho(E-\operatorname{tr}K)-\rho^2v/2}{30\phi^2}\right)\le1
$$

作一次 Markov，取 $\rho=2/\beta$，所得单侧上界为

$$
 U_B(t)=\operatorname{tr}K+\frac{v}{2\beta}
      +\frac{15a}{2}\max\{\beta,\|K\|_{\rm op}^2/\beta\}.
$$

失败概率至多 $e^{-a}$。迹带正号，只加一次。$QH$ 可非对称，不能把奇异值偷换成特征值绝对值或对称部分的范数。整个单位方差代入只用一对辅助候选，无须支付原文全体有序对的开销。

按 [原引擎](../blind_linear_risk/engine.py)，四景、两损失、七列取 $a=\log(56/\delta_d)$。校准时 $\delta_d=0.032$，另付筛选 $0.01$ 及相位 $0.008$，已知端点和整段时 $\delta_d=0.042$，相位份额不变。删相位也不退还份额。对固定真实 $t$ 建界，再与筛选覆盖事件取交，以区间上确界代入。无需条件于筛选，也不对连续 $t$ 重复付费。扣除上界后，$QB=0$ 给出 $q^\top(x-b(y))\ge q^\top(y-b(y))-U_B$，故与原法共用非负混合与完整二次代价。不同余量或不同尺度各自享有同预算，不能观测后挑最小者再沿用同一保证。这里同预算指失败概率份额相同，未承诺运行时间相同。

## 两种事前尺度与压缩

1. 专属尺度。$\mathbb Ev=\|K\|_F^2+\|L^\top QH\mu\|^2$。仅以纯噪声项 $\|K\|_F^2$ 代理 $v$，以 $R\ge\|K\|_{\rm op}$ 替代范数。在 $\beta\le R$ 上代理余量随 $\beta$ 递减，另一侧求导得端点选取 $\beta_e=\max(10^{-12},R_e,\|K_e\|_F/\sqrt{15a})$。此代理只决定尺度，检验中仍用实际 $v$。
2. 同尺度控制。直接复用 [schedule](../blind_linear_risk/engine.py) 的两个行列式尺度，仍使用上式全部三项。两方案各自按 $\beta(t)=(1-t)\beta_0+t\beta_1$ 内插。即便专属尺度也不能据两端断言内部 $\phi=1$。

按 [bank](../blind_linear_risk/bank.py) 的记号 $H=W^\top JW$，令 $A_j=WL_j$、$C_i=JWQL_i$，则 $K_{ij}=L_i^\top QHL_j=C_i^\top A_j$。记 $G_i=C_iC_i^\top$，$\|K_{ij}\|_{\rm op}^2=\lambda_{\max}(G_i^{1/2} A_j A_j^\top G_i^{1/2})$，这由 $K_{ij}^\top K_{ij}=A_j^\top G_i A_j$ 得出，秩亏也可用。不得用 $A_j C_i^\top$ 的范数替代。若数值上取保守上包，须对四块都核查。

## 连续参数与内部峰

令 $w=(1-t,t)$，$F=[\sqrt{w_0}L_0,\sqrt{w_1}L_1]$。因 $FF^\top=LL^\top$，$L^{-1}F$ 的行正交，故 $F^\top QHF$ 与 $K$ 的非零奇异值相同。将输入分两块，先对每一输出块用三角不等式，再以两行的 Cauchy 不等式求和，得到

$$
 \|K\|_{\rm op}^2\le B(t)=\sum_{i,j=0}^1 w_iw_j R_{ij}^2,\qquad
 R_{ij}\ge\|K_{ij}\|_{\rm op}.
$$

这是标量块范数矩阵的 Frobenius 上包，两交叉项均须保留。记 $T=\operatorname{tr}(\Sigma_t QH)$，$T,v$ 都是仿射。于是只需分别求以下两个分式的区间最大再取大者

$$
 \frac{2\beta T+v+15a\beta^2}{2\beta},\qquad
 \frac{2\beta T+v+15aB(t)}{2\beta}.
$$

对 $(A+Bt+Ct^2)/(d+et)$，正分母下导数的符号由 $(Bd-Ae)+2Cdt+Cet^2$ 决定。查区间两端及内部实根即可，常数分母降为线性导数，导数恒零则任取一点。无需解两支交点。另可作保守核验。对任一子区间左右端和中点 $l,r,m$，分子 $P$ 的二次 Bernstein 系数为 $P(l),\,2P(m)-(P(l)+P(r))/2,\,P(r)$，分母系数为对应左、中、右值且均正。函数值为三个系数比值的凸组合，最大比值可作全段上界。以上为实数推导，浮点求根或特征值的保护侧舍入仍需另核。

**反例。** 取 $Q=\operatorname{diag}(1,0)$，$H$ 交换两坐标，$L_0=\operatorname{diag}(1,1/2)$、$L_1=\operatorname{diag}(1/2,1)$，$y=0$，$a\ge1$。取准确块范数，专属尺度两端均为 $1/2$，$T=v=0$。此时 $K$ 仅右上角非零，

$$
 \|K\|_{\rm op}^2=B(t)=(1-3t/4)(1/4+3t/4).
$$

此凹二次在两端达最小 $1/4$，中点达最大 $25/64$，中点余量是端点的 $25/16$ 倍。故只查端点或忽略内部放大均会漏峰。此例证伪的是包络算法，单凭漏峰不能断言实际失覆盖。

## 附注　独立验算与更紧常数（不参与预定对照）

对任意实方阵 $M$ 与固定向量 $b$，写 $z=M\xi+b$，$\phi=\max(1,\|M\|_{\rm op}/2)$。令 $k_*$ 为 $\log(1+6k)=4k$ 的唯一正根，左减右严格凹，在零处函数值为零、导数为正。由 $\log2>2/3$ 和 $\exp(4/5)>1+4/5+(4/5)^2/2+(4/5)^3/6>11/5$ 得 $1/6<k_*<1/5$。当 $0<k\le k_*$ 且 $s=k/\phi^2$ 时有

$$
 \mathbb E\exp\{s(\xi^\top z-\operatorname{tr}M-\|z\|^2/4)\}\le1 .
$$

证明从高斯密度合并指数。除 $-s\operatorname{tr}M$ 外，总指数正好为

$$
 -\tfrac12\left[(1-2s)\|\xi\|^2+(s/2)\|(M-2I)\xi+b\|^2\right].
$$

括号内最小值非负，配方积分至多给出 $\exp(-s\operatorname{tr}M)/\sqrt{\det D}$，其中 $D=(1-2s)I+(s/2)(M-2I)^\top(M-2I)$。对 $M$ 作复 Schur 分解，在酉基内用 Cauchy–Binet 展开该行列式。具体地，设 $T$ 为 $M-2I$ 的酉相似上三角阵且维数为 $n$，第 $j$ 阶展开项是 $(1-2s)^{n-j}(s/2)^j\sum_{|I|=|J|=j}|\det T_{I,J}|^2$。只保留 $I=J$ 的主子式，因上三角阵的主子式为相应对角元之积，得到

$$
 \det D\ge\prod_{\lambda\in\operatorname{spec}M}
 [1-2s+(s/2)|\lambda-2|^2],
$$

特征值按代数重数计。令 $x=\Re\lambda$，每个因子至少为 $d(x)=1-2sx+sx^2/2$。对 $g(x)=\log d(x)+2sx$ 有 $g'(x)=sx(1-4s+sx)/d(x)$。因 $s<1/4$，另一个驻点 $4-1/s<0$ 只会是局部极大，正半轴严格递增，故在 $[-2\phi,2\phi]$ 的最小值只可能位于零或左端。$g(0)=0$，令 $u=1/\phi\le1$，则

$$
 g(-2\phi)=\log(1+2k+4ku)-4ku\ge\log(1+6k)-4k\ge0.
$$

第一步因左式随 $u$ 递减。逐项求和即有 $\log\det D\ge-2s\operatorname{tr}M$，证毕。

$k=1/15$ 直接复核本文开头所需指数式。$k=1/6$ 则允许保留同一 $\rho$ 和 $\phi$，把余量中的 $15/2$ 改为 $3$，极限可达 $1/(2k_*)$。一维 $M=-2,b=0$ 时指数矩恰为 $\exp(2k)/\sqrt{1+6k}$，故更大 $k$ 对全矩阵类无此指数矩保证。最优性仅限这个统一指数形式，未主张尾概率或 E026 特定字典最优。此改进独立于原文归约，未用于已登记的 Bellec 成绩。
