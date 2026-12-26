# R109　从 R103 的全轴界到有限窗等号

只通过 `git show` 审查 R103 的 `0bb2f10` 与 `0430ca6`，后者含 `RADIUS.md` 和 `CRITICAL.md`。本页**以 GLOBAL (1)–(4) 为假设**，不重复 R110 的滤波核审查。固定带宽，采用 [CHECK](CHECK.md) 的记号，另写 $w=R^{-1/3}$、$\sigma=h^{1/3}/25$。本页的 $M$ 是 R103 盘函数 $M_R$，不指最小损失。

## 1　半径方向与阶

记 $I=(z+q)/(1+qz)$、$V=(1+qz)O$、$A=-VM/(z+q)$。在 $-q$ 的固定紧邻域内，
$$
 M(z)=1+\frac{1+z}{50k(1-z)}+O_B(R^{-1/2}),\qquad
 k=(Rh^2/8)^{1/3}.
$$
这里用 $H(s)=1+1/(25s)+O(s^{-2})$ 及 $L_\delta=1+O_B(R^{-1/2})$，在稍大紧邻域仍成立，故可以取一阶导。特别地
$$
 M(-q)=1+\sigma w+O_B(R^{-1/2}),\qquad
 (1-q^2)M'(-q)=2\sigma w+O_B(R^{-1/2}).
$$
第二式为正号。$O(-q)=\sqrt{\pi hq}$ 给 $V(-q)=q c_*T$。减去主部后解析且在闭盘连续，故圆周 Laurent 系数为
$$
 A_{-j}=c_* T M(-q)(-q)^j\quad (j\ge1).
$$
乘 $z^R$ 后在零频以下仍有尾，不能先把负列砍掉。对 GLOBAL 的实奇场 $g^*$，直接由 $\cos(i\theta)$ 正交得到
$$
 (-1)^R u_i^*/\sqrt R=A_{i-R}+A_{-i-R}\quad(i\ge0).
$$
特别 $i=0$ 时为 $2A_{-R}$。若漏掉此项，即使误差很小也没有精确的有限样本等式。

令 $m=\sum\pi_n d_n$，$\|d\|_\infty\le 2T$，$\lambda=m/(TM(-q))$。把 $g^*$ 乘 $\lambda$，再对差矩 $u_i-\lambda u_i^*$ 用 [CHECK 第 2 节](CHECK.md) 的三次 Hermite 修正算子。由 [R093 (5)](../R093/LIMIT.md)，归一化差矩在权 $(1+R-i)^2$ 下的绝对和为 $O_B(R^{-1})$，其中反射列的贡献是 $O_B(R^2 q^R)$。半权只对 $i=0$ 用于构造补项。由该算子的全轴界，补项 $J$ 满足 $\|J\|\le K_B/R$。这也独立验证 R103 所用的另一种反射补矩，后者所需的不等式直接由
$$
 \sum_{j<R}(R+1-j)\left|\Delta u_0+2\sum_{i=1}^j\Delta u_i\right|
 \le 2\sum_{i<R}(1+R-i)^2|\Delta u_i|
$$
得到。两种补法均没有在补后再缩放。

于是 $S_R(d)$ 的一个代表为 $\lambda g^*+J$，从而
$$
 \|S_R(d)\|\le
 \frac{|m|}{T M(-q)}(1+K_B R^{-1/2})+K_B/R .
$$
取 $d=\mathbf1$ 时若 $2T<1$，先取 $d=T\mathbf1$ 再用齐次性。对有界立方体取上确界，$s_R=\sum\pi_n=1+O_B(R^{-1})$，故
$$
 \|S_R\|_{\ell^\infty\to X_B/\ker}
 \le T^{-1}(1-\sigma w+O_B(R^{-1/2})),\qquad
 T_R\ge t_R\ge T(1+\sigma w-K_B R^{-1/2}).
 \tag{16}
$$
这是商范数的**上界**、半径的**下界**。它不提供等价系数或半径上界。反过来，仅以满足 $d_n=T$ 的一个场及相同裕量起步，也能用 [CHECK 第 2 节](CHECK.md) 把同阶下界从交替半径移到任意样本半径。

## 2　余量的符号和适用域

记 $E(g)=q^{-R}(g'(0)-\mathcal L_{P_R}(g))$。$E$ 的范数有统一上界，$E(J)=O_B(R^{-1})$。把 $i=R+j$ 代入上面的精确双项式，$(-1)^i$ 与 $(-1)^R$ 只留下 $(-1)^j$。由 [R093 (6)](../R093/LIMIT.md) 的系数展开、$\sup_j |A_j|\le C_B$ 和反射项的几何界，
$$
 E(g^*)=\sqrt{\pi/h}\sum_{j\ge0}A_j(-q)^j+O_B(R^{-1})
 =-\sqrt{\pi/h}\,(VM)'(-q)+O_B(R^{-1}).
$$
第二个等号是去极点后的解析值。$V'(-q)/O(-q)=-2(1-q)$，故
$$
 E(\lambda g^*+J)=\frac{Cm}{T}
 \left(2(1-q)-(1-q^2)\frac{M'(-q)}{M(-q)}\right)+O_B(R^{-1}).
 \tag{17}
$$
特别 $d=T\mathbf1$ 时为 $G(T)-2C\sigma w+O_B(R^{-1/2})$。这是构造值，给 $G_R(T)$ 的单边下界，不是最优性的次项。负目标取反。

若 $x_R\to T$ 且 $\limsup (x_R/T-1)/w<\sigma$，则全正目标精确可行，最小损失等于零。由 [LAYER (12)](LAYER.md) 得 $G_R(x_R)\to G(T)$、$R[I_R(x_R)-\log R-\kappa_B]\to1/2$。在 $\limsup=\sigma$ 时若没有额外信息，误差 $O_B(R^{-1/2})$ 的符号仍不足以比较 $\log R/R$ 的窄带。这里及 R103 都扣除了 $D_R(0)$。直接除以 $\epsilon$ 时后一个系数为 $1/2+C/T$。

## 3　把上侧见证用于凹函数的切线

令 $P(x)=G(T)+G'(T)(x-T)=2C-2Cq x/T$。取
$$
 x_+=T(1+\sigma w-K_B R^{-1/2})
$$
且 K 足够大。式 (16)–(17) 给
$$
 G_R(x_+)\ge P(x_+)-O_B(R^{-1/2}). \tag{18}
$$
这里 $2C(1-q)\sigma w-2C\sigma w=-2Cq\sigma w$，一阶代价与切线斜率精确配平。对固定 $0<a<T$，$G_R(a)=P(a)-C(T-a)^2/T^2+o(1)$。以 $a,x_+$ 两点线性内插，$x=T+O(w)\le x_+$ 时，左端混合权为 $O(w/(T-a))$。先取 R 极限再令 $a\uparrow T$，得到
$$
 G_R(x)\ge P(x)-o(w).
 \tag{19}
$$
故 R103 (3) 的负 $w$ 系数在等号处还可消去。这一步不需要左内点收敛速度。

从 (18) 已知任意最优斜率满足
$$
 W_R(T)\ge G'(T)-\frac{G_R(T)-P(T)+O_B(R^{-1/2})}{x_+-T}.
 \tag{20}
$$
仅用 $G_R(T)\to G(T)$ 与 [SIDES](../R102/SIDES.md) 给 $W_R(T)=o(R^{1/3})$、$\limsup W_R(T)\le G'(T)$，所以 $N_R=A_R+o(R^{-2/3})$。若再能证明 $G_R(T)\le P(T)+o(w)$，则 (20) 会给 **所有** 最优规则的 $W_R(T)\to G'(T)$。一般 $o(1)$ 上界不足以除以 $w$。这个缺口涉及任意输入的定量上界，不能用构造场的导数或商范数正裕量直接填上。
