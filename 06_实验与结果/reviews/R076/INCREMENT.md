# 一维双场噪声增量的加法常数

沿用 [一维稿](../../../01_基础知识/bandlimited_noise/THEOREM.md) 的模型、$L,h,q,x(\phi),W_k,P_R,a_n,A_R$。其中 $x(\phi)$ 是频率，下文 z 是空间。未知物面为分布谱有界场，$0<B<\pi$ 固定，$0<t\le1/2$。光学核频响 $H(x)=e^{-9x^2/32}\operatorname{sinc}(x/2)$。这里所有余项均对 t 一致。

**增量公式。** 存在只依赖 B 的 $c_B>0$，对充分大 R 及 $0<\epsilon\le c_B t\sqrt R\,q^R$ 有
$$
\boxed{\displaystyle
\frac{M_R(\epsilon)-M_R(0)}{\epsilon}
=\log R+\gamma_E-\log h+K(t)+O_B\!\left(\frac1{t\sqrt R}\right),\qquad
K(t)=\frac{\pi}{\sin(\pi t)}+\frac1\pi\int_0^\pi x\cot(tx)\,dx .}
\tag{1}
$$
$\gamma_E$ 为 Euler 常数，[下文另证](KAPPA.md) $\kappa_B=\gamma_E-\log h$。$K(t)=2/t+\pi^2t/18+O(t^3)$。一维与二维沿格轴的极值相同，后者上界将两个光学场限制到中心行。相应一维物面是先沿另一轴用正归一核平均，再限制到此行，保留亮度和带宽。下界用不随另一坐标变化的物面。

特别地，$\epsilon=q^R$、固定 t 时，$M_R(0)/\epsilon$ 仍介于仅依赖 B 的两个正数之间，见 [R071](../R071/README.md)。式 (1) 并没有算出这个无噪常数的极限。直接把一维稿的奇测度子模型加法常数搬到完整问题，即使扣除基线，仍至少漏掉 $K(t)+o(1)$。若 $t\log R\to a>0$ 有限，$M_R(q^R)/(q^R\log R)\to1+2/a$。这些都是允许换场的结论。

## 1　任意双帧差值的小幅插值

设 $D=F-G$、$E=F(\cdot+t)-G(\cdot-t)$。任取实目标 $D(n),E(n)$，$|n|\le R$，每项模至多 $2\epsilon$。本节构造两个**有正有负**的物面扰动，光学输出使这两列矩精确成立，并证每个物面的全域模至多
$$
\eta=C_B\epsilon\,q^{-R}/(t\sqrt R).
\tag{2}
$$
这里暂不加半亮底，允许 $\eta$ 任意大。对每列单独拆成偶矩 $u_n$ 与奇矩 $v_n$，各项仍至多 $2\epsilon$。下文内积取 $[0,\pi]$ 上的 $d\phi$，写
$$
s=\cos\phi=(\cos x-1+L)/L,\quad r=\sin(\phi/2),\quad
b=\sqrt{1-Lr^2},\quad x=2\arcsin(\sqrt L r).
$$
令线性泛函 U、V 分别将 $\cos(nx)$、$\sin(nx)$ 映到 $u_n$、$v_n$，前者 $0\le n\le R$，后者 $1\le n\le R$。定义
$$
\alpha_k=U(W_k(s))\ (0\le k\le R),\qquad
\beta_k=V(\sin x\,W_k(s))\ (0\le k<R).
$$
两组自变量分别是相应次数的基，最高项非零。记
$$
Z_k(\phi)=\sin((k+\tfrac12)\phi)-\sin((2R+\tfrac32-k)\phi)
=2\cos((R+1)\phi)\sin((k-R-\tfrac12)\phi).
$$
用下列两个密度推前到 $x(\phi)$，以余弦积分和正弦积分合成该列光学差场
$$
\rho_e(\phi)=\frac{2r}{\pi}\sum_{k=0}^{R}\alpha_k Z_k(\phi),\qquad
\rho_o(\phi)=\frac1{\pi\sqrt L\,b}\sum_{k=0}^{R-1}\beta_k Z_k(\phi).
\tag{3}
$$
事实上 $W_j=\sin((j+1/2)\phi)/r$，$\sin x=2\sqrt L\,rb$。与基配对只剩半整数正弦的正交关系，反射指标 $2R+1-k>R$ 全部消去。因此 $D,E$ 的每个目标读数均精确达到。

**系数界。** 记三角多项式的指数系数绝对和为成本。统一有
$$
|\alpha_k|\le C_B\epsilon q^{-k},\qquad
|\beta_k|\le C_B\epsilon q^{-k}/\sqrt{k+1}.
\tag{4}
$$
第一式由 $W_k=1+2\sum_{j=1}^kT_j(s)$ 及 $T_j(s)$ 成本 $T_j(2/L-1)\le q^{-j}$ 得出。第二式的额外因子不可省略。把 $\sin x\,T_j(-s)$ 平移反射为
$\sin y\,T_j(z+(1/L-1)(1+z))$，$y=\pi-x,\ z=\cos y$。在 z 处作 Taylor 展开，所有正阶项的正弦系数非负。因为 $T'_n(\cos y)$ 是非负余弦组合，逐次求导后最后乘 $\sin y$ 得非负正弦组合，而乘 $1+\cos y$ 保持该性质。零阶项 $\sin y\cos(jy)$ 成本至多 1。故总成本至多 $2+|J_j|$，其中 $J_j$ 为一维稿的交替权和，$|J_j|\le C_Bq^{-j}/\sqrt{j+1}$。几何前缀求和得 (4)。

**反演与亮度。** 在正负频率上分别写出余弦、正弦的复指数测度。两物面扰动的谱由
$$
\widehat f=\frac{\widehat E-e^{-itx}\widehat D}{2i\sin(tx)\,H(x)},\qquad
\widehat g=\frac{\widehat E-e^{itx}\widehat D}{2i\sin(tx)\,H(x)}
\tag{5}
$$
给出。这里 $x$ 带符号。共轭对称保证实值。原点无原子，(3) 使除法后仍可积。具体地，$t r/\sin(tx)$、$1/b$、$1/H(x)$ 和相位因子及各自对 $\phi$ 的一阶导数均一致有界，第一项在零端按连续极限定义。令 $d_k=R+1-k$。奇密度中 $|Z_k|/r\le C d_k$，故奇部分的全域模至多
$$
(C_B/t)\sum_{k<R}d_k|\beta_k|\le C_B\epsilon q^{-R}/(t\sqrt R).
$$
偶部分仅作绝对估计会少一个 $\sqrt R$。由 (3)，抽出 $\cos((R+1)\phi)$，每项还含 $\sin((k-R-1/2)\phi)$。连同 (5) 的光滑因子，其振幅（已提出 $\alpha_k/t$）在零端消失，导数至多 $C_B d_k$。以下对所有实 z 一致成立
$$
\left|\int_0^\pi a(\phi)e^{izx(\phi)}\cos(N\phi)\,d\phi\right|
\le C_B\|a'\|_\infty/\sqrt N,\qquad a(0)=0,\quad N=R+1 .
\tag{6}
$$
确实，$|x'|\le1$，$-x''=\sqrt L(1-L)r/(2b^3)\ge c_B\phi$。若 $|z|<N/2$，分成两个相位后各一阶导单调且模至少 $N/2$，分部积分即可。否则在二进片 $[s,2s]\subset(0,\pi]$ 上相位二阶导模至少 $c_B Ns$。一阶导模低于 $\sqrt{Ns}$ 的区间长至多 $C_B/\sqrt{Ns}$，余段分部积分。振幅上确界和片内变差均至多 $2s\|a'\|_\infty$，合计 $C_B\|a'\|_\infty\sqrt{s/N}$，几何求和即证。故偶部分至多
$(C_B/(t\sqrt R))\sum_{k\le R}d_k|\alpha_k|$，得到 (2)。这是 [R071 零矩相位估计](../R071/LOWER.md) 的一次应用。反射项保证用在 (6) 的振幅在零端消失。

## 2　所有可选差值的最大线性贡献

对第 1 节插值所得的场，记 $J$ 为其第一个光学输出的中心导数。令
$$
d(x)=-x\cot(tx)/2,\qquad e(x)=x/(2\sin(tx)).
$$
下标 n 表示在 $[-\pi,\pi]$ 上的指数 Fourier 系数。两个偶函数均在零端取极限。频率恒等式为 $F'=(ix/2+d)D+eE$，右侧指乘子作用。对 $ix$ 用一维稿的 $iP_R$。对 d、e 保留其带内 Chebyshev 级数到 R 次，分别记为 $d^{[R]},e^{[R]}$。在带内一致误差分别为 $O_B(q^R/\sqrt R)$ 与 $O_B(tq^R/R)$，见一维稿第 2、4 节。由 (3)、(4)，每列光学偶密度总变差至多 $C_B\epsilon q^{-R}$，奇密度至多 $C_B\epsilon q^{-R}/\sqrt R$。中心处由奇偶性，第一项只配奇密度，后两项只配偶密度。因此用有限三角多项式替代的总误差至多 $C_B\epsilon/R$。

需要将偶函数的**有限**权与全周期系数比较。对 d、e 各有
$$
\|d^{[R]}-d\|_\infty\le C_B t/\sqrt R,\qquad
\sum_{|n|\le R}|d_n^{[R]}-d_n|\le C_B t/\sqrt R
\tag{7}
$$
（e 同样）。第二式不能从第一式乘项数得到。直接用 [R071 上界式 (2)](../R071/UPPER.md) 的偶部系数 $O_B(t q^k k^{-3/2})$，减掉常数 $\mp1/(2t)$ 后两函数满足该式所需的统一解析界。$T_k(s)$ 的成本不超过 $q^{-k}$，故尾成本为 $O_B(t/\sqrt R)$。和在全周期代表原函数，因 $|x|<\pi$ 的解析延拓及端点连续。由此得 (7)，也可取全体 n 求和。

对所有目标差值取最大 J，每个样点可独立选符号，故除以 $\epsilon$ 后最大值等于
$$
2\left[ |d_0|+\sum_{n=1}^R\max(|a_n|/2,2|d_n|)+\sum_{n\in\mathbb Z}|e_n| \right]+O_B(R^{-1/2}).
\tag{8}
$$
此处把 D 的正、负 n 权配成 $|d_n+a_n/4|+|d_n-a_n/4|$，E 的尾部已由 (7) 控制。

$d$ 在 $[0,\pi]$ 单调增加，$d_0<0$，总变差 $(1-\pi t\cot(\pi t))/(2t)\le1$。末式可从 $1-z\cot z$ 的非负偶次幂级数得出，该商在 $t=1/2$ 取 1。因此一次分部积分给 $|d_n|\le1/(\pi n)$，二次给 $|d_n|\le C t/n^2$。另一方面
$$
a_n=2(-1)^{n+1}/n+O_B(R^{-1/2})
$$
一致成立。可用 [R071 首项第 2 节](../R071/LEADING.md) 对普通截断的全周期一范数误差，那里 b 可取 B。也可直接把每个 $\sin x\,T_k(-s)$ 的一范数估为 $O_B(q^{-k}/(k+1))$，在 $\pi-x=y$ 近零处积分 $y e^{-c_Bky^2}$，其余指数更小，乘 $c_k$ 后求尾和即得。故 $n\le c'_B\sqrt R$ 时，(8) 中最大值取第一项，其余 n 的额外代价至多 $O_B(t/\sqrt R)$。最后 $e$ 的所有 Fourier 系数满足 $(-1)^ne_n\ge0$，因为其 $\sin^2(x/2)$ 的幂级数系数非负且在 1 可和。故 $\sum|e_n|=e(\pi)$。式 (8) 化成
$$
\sup J/\epsilon=A_R-2d_0+2e(\pi)+O_B(R^{-1/2})=A_R+K(t)+O_B(R^{-1/2}).
\tag{9}
$$
实际取值可直接选 $D(0)=-2\epsilon$、$D(n)=2\epsilon(-1)^{n+1}$（正 n，负 n 取反）、$E(n)=2\epsilon(-1)^n$。D 的成对权至多损失上述尾项。

## 3　把有噪声与无噪声的最优值分离

取 $\eta$ 如 (2)，令 $c_B$ 足够小以使 $2\eta\le1$。所有物面先减半亮。给任意可行场对，减去与其 D、E 差值完全一致的插值扰动，再除以 $1+2\eta$，得到可行的零差值场对。反向将任一零差值场对乘 $1-2\eta$ 再加扰动，仍符合亮度预算。需要时两场一同反号，故可取有符号导数上确界。加回半亮后两次操作都保留谱支撑。于是
$$
(1-2\eta)M_R(0)+\sup J
\le M_R(\epsilon)\le
(1+2\eta)M_R(0)+\sup J.
$$
用 $M_R(0)\le C_Bq^R$、(9) 与 $A_R=\log R+\kappa_B+O_B(1/R)$ 即得 (1)。没有假设极值达到，也没有将可行场的分布谱替换成测度。有限测度只用于插入与抽走的扰动。
