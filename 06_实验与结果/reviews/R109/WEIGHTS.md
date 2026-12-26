# R109　最优列误差与移动预算的反例

[CHECK](CHECK.md) 中的 (6) 只管普通截断列。这里给任意最优奇规则的列估计，处理 $x=x_R\to T$ 的所有速度。仅第 2 节使用 [TANGENT (31)](TANGENT.md) 及所假设的 R103 全轴引理。

## 1　绝对权和及其符号

设最优奇微分规则 p 的改号系数为 $b_n=(-1)^{n-1}[p]_n$，截断列为 $a_n$。写
$$
 r_n=R(b_n-a_n),\quad S=\sum r_n,\quad
 W=R(\|b\|_1-A_R)=S+2R\sum(-b_n)_+.
$$
两者通常不能预先等同。由 [SIDES](../R102/SIDES.md) 有 $\limsup W\le -2Cq/T<0$，且 $W=o(R)$。后者可用 $G_R(x)/R\to0$ 配合固定 $u>T$ 的右割线得出，因为 $G_R(u)/R\to-2u E_1(\log(2u/(u-T)))$，再除 $u-T$ 仍趋 0 当 $u\downarrow T$。

最优规则的归一无噪残差范数为 $G_R(x)-xW\ge0$。故商空间上的线性泛函
$$
 \Phi(S_R(d))=q^{-R}\mathcal L_{p-P_R}(g)=r\cdot d
$$
满足 $\|\Phi\|\le G_R(x)-xW+\|E\|=O(1+|W|)$。由 [R102 (7)](../R102/PROFILES.md)，对每个固定 N，
$$
 |r_n-S\pi_n/s_R|\le C_N(1+|W|)R^{-3/2}(1+x_n)^{-N},\qquad
 \|r-S\pi/s_R\|_1=O((1+|W|)/R)=o(1). \tag{32}
$$
式中粗体列的 $\pi$ 指 $(\pi_n)_{1\le n\le R}$。由 $|S|\le\|\Phi\|/T_R$，$S\le W<0$，可设
$$
 c=-S/(Rs_R)>0,\qquad c=o(1).
$$
用 (32) 把 $b$ 换成 $a-c\pi$ 对 $2R\sum(-b_n)_+$ 只损 $o(1)$。再把 a 换成 $\psi$，变化仅在 $a_n<c\pi_n$ 或 $\psi_n<c\pi_n$ 的位置；该并集上的 $\psi$ 质量 $\le c s_R+\|a-\psi\|_1=o(1)$。用 [LAYER (13)、(15)](LAYER.md) 得
$$
 2R\sum(-b_n)_+=RH(c)+o(1),\quad
 W=-Rc+RH(c)+o(1),\qquad -W\sim Rc . \tag{33}
$$
其中 $H(c)=2[c e^{-1/c}-E_1(1/c)]$，$H(c)/c\to0$，且 $Rc$ 的下限严格正。故任意趋近序列都有
$$
 \|b-a+c\pi\|_1=o(1/R).
$$
列形状的比例是带符号和 S 确定的，不能直接把绝对和 W 代入。

## 2　恒等号和 R103 裕量域

若 $x_R$ 满足 [TANGENT (31)](TANGENT.md) 的条件，包括恒取 T，则 $W\to G'(T)$。所以 $c=O(1/R)$，$RH(c)\to0$，从而
$$
 \|R(b-a)-G'(T)\pi/s_R\|_1\to0,\qquad
 \|b-a\|_1=\frac{2Cq}{TR}+o(R^{-1}).
 \tag{34}
$$
逐列还有 (32) 的带权余项，主项须保留 S，不能对 $S-G'(T)$ 任意赋速。最优规则的归一无噪残差范数趋 $G(T)-TG'(T)=2C$。相反，截断权的残差由 $\|E\|$ 决定，无理由把它也设为 $2C$。

更细地，任意固定 $M>0$ 时 $\sum(-b_n)_+=O_M(R^{-M})$。如下仅需 $W=O(1)$ 和 $S=O(1)$。对任意固定 $A>1$，在 $y_n\le A\log R$ 有 $|r_n|\lesssim_A\pi_n$，由 [R102 (11)](../R102/PROFILES.md) 得。在 $y_n\le1$ 时 $a_n\ge\psi_n/2$。在 $1<y_n\le A\log R$ 时使用原和 $a_n=\sum_{j<R} c_j b_{j,n}$（$b_{j,n}$ 是 R102 的反射系数）。对 $R-R/\log R\le j<R$，由其 (5) 取固定 $K>2A+3$，有
$$
 c_j b_{j,n}\gtrsim_A \pi_n/R.
$$
因为 $\exp(-hn^2/j)$ 与 $\exp(-y_n)$ 的比有正下界，其余多项式项相对小，余项也相对小。较早项的负贡献合计至多 $c_{n+1}/2$，由 [R093 正号证明](../R093/LIMIT.md) 的平移 Taylor 展开，只有零次项能贡献负号，且负号只在 $j=n+1$。此处 $n\gtrsim\sqrt R$，损失指数小。故 $a_n\gtrsim_A\pi_n/\log R$，足以使上述整个中段 $b_n>0$。其余列的商范数和取 A 足够大即为 $O_M(R^{-M})$，见 [CHECK 第 2 节](CHECK.md)，且 $a_n\ge0$，故负质量满足所称界。没有证明有限 R 的每个槽严格同号。

## 3　不对小余项求导

设 $\delta=(x-T_R)_+$，$\mathcal J_x$ 如 [LAYER](LAYER.md)。测试最优规则的无噪残差时，可取任意实现交替满额 $T_R\mathbf1$ 的单位球场，**不要求它满足预算 x**。该场由饱和刚性给 $E=G(T)+o(1)$。于是
$$
 \begin{aligned}
 G_R(x)&\ge G(T)-T_R S+xW+o(1)\\
 &=G(T)+R\{xH(c)-c(x-T_R)\}+o(1).
 \end{aligned}
$$
配合 [LAYER (12)](LAYER.md) 及连续标量对偶，得到
$$
 \boxed{0\le R\big[xH(c)-c(x-T_R)+\mathcal J_x(\delta)\big]=o(1).} \tag{35}
$$
这是所有最优规则都满足的近等号，绝对误差 $o(1)$。没有对 $G_R$ 的渐近余项求导。

* 若 $x\le T_R$，则 $RH(c)\to0$、$|W|(T_R-x)\to0$。特别只知道 $T_R-x\gtrsim R^{-1/3}$ 时，仅靠此链得到 $W=o(R^{1/3})$。即使恰取 $x=T_R$，由 $H(c)\sim2c^2 e^{-1/c}$ 可得 $1/c-\log R+2\log\log R\to+\infty$。确实 $1/c+2\log(1/c)-\log R\to+\infty$，按 $1/c\le 2\log R$ 与否分开即可。这里的 $x=T_R$ 不等于 $x=T$。
* 若 $\liminf R\delta/\log R>0$，写 $Y=\log(2x/\delta)$，则 $cY\to1$ 且 $W\sim-R/Y$。事实上 $\liminf R\delta/Y>0$。若 $c\le(1-\eta)/Y$，(35) 方括号至少为 $(\eta-o(1))\delta/Y$。若 $c\ge(1+\eta)/Y$，该括号在 $c\ge1/Y$ 单调不减，在左端 $(1+\eta)/Y$ 处已有 $H((1+\eta)/Y)\gg\delta/Y$，矛盾。这里 $\eta\in(0,1)$ 固定，$\gg$ 表示比值趋于正无穷。
* 若进一步 $\liminf R\delta/Y^2>0$，则 $1/c=Y+o(1)$。从 $1/Y$ 到 c 积分 $xH'(v)-\delta$，代入 $s=1/v-Y$，损失为 $\delta\int_0^{1/c-Y}(1-e^{-s})(Y+s)^{-2}ds$。上限若离 0 有固定距离，则乘 R 后不能趋零。

## 4　实际带限模型中的量词反例

取 $x_R=T_R+\lambda\log R/R$，固定 $\lambda>0$。由 (12)、(35) 有
$$
 G_R(x_R)\to G(T)-\lambda,\qquad
 W_R(x_R)\sim-R/\log R.
$$
此时 $N_R=A_R-(1+o(1))/\log R$，不是 $A_R+O(1/R)$。进一步按 $\lambda_j=1/j$ 作对角序列，让 R 大到对该 j 的所有最优斜率均满足 $|W_R\log R/R+1|<1/j$，再逐段增加 j。这样 $G_R(x_R)\to G(T)$、增量系数仍是 $1/2$，但 $W_R\sim -R/\log R$。故即使增量系数完全相同，也不能只凭它推回最优权的 $1/R$ 修正。联合 [SIDES](../R102/SIDES.md) 的可达性，允许选择最优规则时，二者的扩展联合极限集恰为
$$
 \big(\{G(T)\}\times[-\infty,G'(T)]\big)
 \ \cup\ \big([-\infty,G(T)]\times\{-\infty\}\big).
$$
这些移动预算都只用有限窗半径定义。额外假定 R103 的全轴引理时，上面的正超额例确实最终从 T 右侧逼近。

## 5　再分辨发散斜率

独立复核还给出一个有用的区分。令 $Z_R=W_R\log R/R$，允许选择最优规则，则 $(G_R,Z_R)$ 的扩展联合极限集恰为
$$
 \big(\{G(T)\}\times[-1,0]\big)
 \ \cup\ \big([-\infty,G(T)]\times\{-1\}\big)
 \ \cup\ \big(\{-\infty\}\times[-\infty,-1]\big).
$$
确实，$R\delta/\log R$ 有界时 $Z_R\ge-1-o(1)$。否则沿子列 $c\ge(1+\eta)/\log R$，有 $RH(c)\gtrsim R^{\eta/(1+\eta)}/\log^2 R$，远大于 $Rc\delta=O(\log R)$，与 (35) 矛盾。$R\delta/\log R$ 趋有限正数时 $Z_R\to-1$，趋无穷时 $\limsup Z_R\le-1$，均见第 3 节。结合 (12) 得必要性。特别下界 $-1$ 不适用于所有趋近速度。

为证可达，取 $\delta=R^{-\alpha}$，$0<\alpha<1$，得到 $G_R\to-\infty$、$Z_R\to-1/\alpha$。取 $\delta=1/\log R$ 或 $\log^2 R/R$ 给同一值极限，另一个坐标分别趋 $-\infty$ 或 $-1$。有限正超额系数及第 4 节对角例给整条 $Z_R\to-1$ 的边。取 $x=T_R-R^{-1/2}$ 时由 (35) 得 $Z_R\to0$。取 $x=T_R+\log R/R$ 时有 $Z_R\to-1$。其间指定 $z\in(-1,0)$，最大化 $G_R(x)-zxR/\log R$，由 [CHECK 第 3 节](CHECK.md) 的活跃规则论证可实现 $Z_R=z$。这排除 $R\delta/\log R$ 的任意正聚点，故 $G_R\to G(T)$。对应预算均定义于实际带限模型，不要求极值规则唯一。

最后，在 $\liminf R\delta/Y^2>0$ 下，设 $t=1/c-Y=o(1)$。第 3 节的积分式给 $(R\delta/Y^2)t^2=o(1)$，故
$$
 W_R=-R/Y+RH(1/Y)+o\big(\sqrt{R/\delta}/Y\big).
$$
这是用 $|c-1/Y|=o(1/(Y\sqrt{R\delta}))$ 代入 (33)，其中 $H'$ 有界。一般不能把 $RH(1/Y)$ 也并入这里的余项。
