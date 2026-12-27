# 反查式 (18) · 分布、条件熵和极限

审查 [R197 第 435–582 行](https://github.com/fat-dinosaur/lunar-gs/blob/91deb3436059a5f51fc2d8d0db3ee4961216aef6/06_实验与结果/reviews/R197/main.tex#L435-L582)。固定任意有限族 $x_i\in\mathbb R^d$，不同于主问题中的单位向量族。令
$$
 H(y)=\max_i(x_i\cdot y-|x_i|^2/2),\quad
 J_x=E_\gamma e^H,\quad d\nu=e^H d\gamma/J_x,\quad
 w=E_\gamma\max_i x_i\cdot G,\quad \Delta=w-\log J_x.
$$
$\gamma$ 为白高斯律，$X$ 为 $Y\sim\nu$ 的赢家向量。可先合并重复点，不同点并列只有有限个超平面。$d=0$ 直接成立。以下 $d\ge1$。

## 1. 随机格点的概率账

$\nu$ 对 Lebesgue 的密度为 $\max_i\phi_d(y-x_i)/J_x$，处处为正，二阶矩和密度对数的绝对期望都有限。取有限 Borel 分割 $C_j$，舍弃零质量格，用 $p_j,y_j,V_j$ 记格概率、条件均值和条件协方差。先截去二阶矩不超过 $\varepsilon^2/2$ 的尾部，余下细分到格直径不超过 $\varepsilon/\sqrt2$。条件均值是格内最佳常数，故 $\sum p_j\operatorname{tr} V_j\le\varepsilon^2$。格心可重合。给定 $G\sim\gamma$ 取
$$
 w_j(g)\propto e^{y_j\cdot g/\varepsilon+\alpha_j},\quad E w_j(G)=p_j.
$$
原稿的凸目标在 $\max\alpha_j=0$ 时至少为 $p_{\min}\|\alpha\|_\infty$，因为选任一最大偏置项后其高斯线性部分期望为零。故极小值存在。平移不变保证它也是无约束极小点，梯度方程成立。无需控制 $p_{\min}$ 随分区的下界。

用 $B$ 表格号，给定 $G$ 抽 $B$ 后独立于 $G$ 按原格内律抽 $Y$。联合律相对 $\gamma\otimes\nu$ 的密度恰为
$$
 \sum_j w_j(g)\mathbf1_{\{y\in C_j\}}/p_j .
$$
对 $y$ 积分给一，对 $g$ 积分也给一。不能用格心替代 $Y$。由此得
$$
 \begin{aligned}
 T&=E[Y\mid G]=\sum_j w_j y_j,\quad
 A=DT=\varepsilon^{-1}\operatorname{Cov}(y_B\mid G),\\
 D&=\varepsilon^{-1}\sum_j w_j V_j,\qquad
 C=\varepsilon^{-1}\operatorname{Cov}(Y\mid G)=A+D,\quad E\operatorname{tr}D\le\varepsilon .
 \end{aligned}
$$
这里 $A,C,D$ 对应原稿 $A_0,C_0,D_0$。指望 $A$ 正定会出错。每个格内律绝对连续，任一非零方向的投影不能几乎处处常数，所以 $V_j\succ0$。对固定分区，$C$ 的最小特征值至少为 $\min_j\lambda_{\min}(V_j)/\varepsilon>0$，上端也有界。此处不要求上下界对分区一致。固定分区下 $T$ 及其导数有界，故
$$
 E G\cdot Y=E G\cdot T=E\operatorname{tr}A\le\sqrt{dE|Y|^2},\qquad
 E|Y-T|^2=\varepsilon E\operatorname{tr} C\le\varepsilon\sqrt{dE|Y|^2}+\varepsilon^2 .
$$
右侧的 $Y$ 边缘与 $\varepsilon$ 无关。

## 2. 反向熵必须下界

格号由 $Y$ 确定且 $G\perp Y\mid B$，所以 $h(G\mid Y)=h(G\mid B)$。互信息 $I(G;Y)=I(G;B)\le H(B)$，故边缘熵相减合法。记 $b_\varepsilon=(d/2)\log(2\pi e\varepsilon)$。由条件最大熵，
$$
 h(Y\mid G)\le b_\varepsilon+\tfrac12 E\log\det C .
$$
反向密度 $\rho_j=\phi_d w_j/p_j$ 的得分为 $-g+(y_j-T(g))/\varepsilon$。先在给定 $G$ 下平均，交叉项为零，故 $\sum p_j I_j=d+E\operatorname{tr} A/\varepsilon$，$I_j$ 为标量 Fisher 信息。

独立检查原稿式 (15)。给 $W\sim\rho_j$ 加独立 $\sqrt t N$。和的得分是原得分以及噪声得分各自条件于和的期望。取组合权 $\varepsilon/(\varepsilon+t)$ 和 $t/(\varepsilon+t)$，再用 Jensen 和独立性，得
$$
 2h'_t=I_t\le\frac{\varepsilon^2 I_j+dt}{(\varepsilon+t)^2}.
$$
$\rho_j$ 的对数有二次增长界，前两阶导数有高斯包络，常数允许依赖格和 $\varepsilon$。卷积在紧时间区间保留这些界。可先在 $t>0$ 以热方程积分分部，再以支配收敛取 $t\downarrow0$，不必对 $\nu$ 的非光滑赢家边界求导。积分到 $T_*>0$，右边积分为
$d\log(1+T_*/\varepsilon)+(\varepsilon I_j-d)T_*/(\varepsilon+T_*)$。由 $h_{T_*}\ge(d/2)\log(2\pi e T_*)$ 及 $T_*\to\infty$ 得
$h(W)\ge b_\varepsilon+(d-\varepsilon I_j)/2$。因此
$$
 h(G\mid Y)\ge b_\varepsilon+\tfrac12(d-\varepsilon d-E\operatorname{tr}A).
$$

令 $\mathcal H$ 表相对熵。写出常数可避免把两个条件熵减反，
$$
 \begin{aligned}
 h(Y)-h(G)
 &\le \tfrac12\big(E\log\det C-d+\varepsilon d+E\operatorname{tr}A\big),\\
 \mathcal H(\nu\mid\gamma)-\tfrac12 E|Y-G|^2
 &=E\operatorname{tr}A-d-h(Y)+h(G)\\
 &\ge\tfrac12 E[\operatorname{tr} C-d-\log\det C]
       -\tfrac12(\varepsilon d+E\operatorname{tr}D).
 \end{aligned}
$$
展开平方并代 $\mathcal H=E H(Y)-\log J_x$ 得到更便于排错的形式
$$
 E|Y-G-X|^2+E\operatorname{tr}f(C)+
 2E[\max_i x_i\cdot G-X\cdot G]\le 2\Delta+\varepsilon(d+1),
 \qquad f(v)=v-1-\log v .
$$
最后一项非负，去掉就得到式 (18)。该推导没有把 $h(Y\mid G)$ 误写为格心的离散熵。

**与首轮 A 的不同算法交叉。** 对每格设 $N_j=\varepsilon I_d+E[A\mid B=j]$。直接算 $-\nabla^2\log\rho_j=I_d+A/\varepsilon$，其条件均值是 Fisher 矩阵 $\mathcal I_j=N_j/\varepsilon$。把上述标量熵界用在 $\mathcal I_j^{1/2}W$，其 Fisher 矩阵为单位阵，取参数一并扣除线性变换的熵增量，得 $h(W)\ge b_\varepsilon-\frac12\log\det N_j$。所以左边还可保留 $E\operatorname{tr} f(N_B)$。这也复核了 $D$ 前的负号及迹余项的一半。这里的线性变换只对白高斯加权的平滑反向密度使用，无需把 $G$ 确定性推到 $Y$。

## 3. 从条件矩到无维数常数

设 $a=2\Delta+\varepsilon(d+1)$。由 $f(v)\ge(v-1)^2/(2+2|v-1|)$ 及 $z^2/(2+2z)$ 的凸性，$m=E\|C-I_d\|_{\rm HS}$ 满足 $m^2\le2a(1+m)$，即 $m\le2a+\sqrt{2a}$。$\|D\|_{\rm HS}\le\operatorname{tr}D$，可把 $C$ 换成 $A$ 并付出 $\varepsilon$。对 $F=T-\mathrm{id}$，高斯旋转路径的速度独立于当前位置，条件二阶矩等于 $\|DF\|_{\rm HS}^2$。先对速度取一阶矩再对位置平均，故
$$
 E|F-EF|\le\tfrac\pi2 E\|A-I_d\|_{\rm HS}.
$$
其余项可在居中后用二阶矩，$E|U-EU|\le(E|U|^2)^{1/2}$。对 $X=F+(Y-T)-(Y-G-X)$ 使用上面的界，先固定族再令 $\varepsilon\downarrow0$，得到例如
$$
 E_\nu|X-E_\nu X|\le(\pi+\sqrt2)\sqrt\Delta+2\pi\Delta .
$$
取极限的是数值不等式，既没有用不同网格上的 $T$ 收敛，也没有从格心分布弱收敛推熵收敛。若令 $d$ 与网格同时变化，$\varepsilon d$ 可能不消失。原稿的逐族证明足够先得绝对常数再取上确界。$\Delta=0$ 时 $X$ 必常量，而每个不同的 $x_i$ 在其自身附近严格胜出，故只剩单点。

## 4. 三处可复算的失败例

- **漏掉格内项。** $d=1,x_1=0$，$\nu=\gamma$，按正负半轴分格，取 $\varepsilon=7/10$。格心 $\pm\sqrt{2/\pi}$，格内方差 $1-2/\pi<\varepsilon^2$。由对称性偏置可同取零，$\varepsilon A=(2/\pi)\operatorname{sech}^2(\sqrt{2/\pi}\,g/\varepsilon)$ 在 $g\to\infty$ 时趋零，真实条件方差却趋 $1-2/\pi$。$h(Y\mid G=g)$ 趋向半正态熵 $h(\gamma)-\log2$，故以 $A$ 直接代 $C$ 的逐点熵上界失败。
- **双向都取最大熵。** 上例 $G\mid B$ 的对数密度二阶导数随 $g$ 变，故反向条件律为非高斯。最大熵比较在此给严格上界，若把它当下界则方向错误。
- **中心化或增长阶缺一。** 单点 $x_1\ne0$ 时 $\Delta=0$，未中心化矩非零。取一维 $\{-b,b\}$，$b>0$，有 $E_\nu|X-E_\nu X|=b$，$\Delta=\sqrt{2/\pi}\,b-\log(2\Phi(b))$。在零附近为 $b^2/\pi+O(b^3)$，在无穷远处为 $\sqrt{2/\pi}\,b-\log2+o(1)$。统一只留 $\Delta$ 或只留 $\sqrt\Delta$ 都不成立。
