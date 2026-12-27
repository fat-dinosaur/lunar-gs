# R153 · 最近项反例、全轴上界与闭谱修复

按 `c7d05a9` 的 [upper.tex](../R151/upper.tex) 行号。用 $\ell=\log\log R$，$r=\ell^{1/3}$，$L=\pi/2$，$\kappa=1/L$。以下用[网格核验](MESH.md)的三个估计。每一列可有自己的平移 $\theta$，列的选择只依赖 $n,R,t$ 及固定构造参数。

## 第 2–43 行 · 网格尺度与绝对行和

删去对应因子后，归一化常数的绝对值为 $1/(2|J'(v)|)\lesssim e^\ell h(v)$。余下各双曲正切因子模不超过 1，且
$$
 \delta A\Re\operatorname{sech} u-\delta|\Im z|
 =\delta A\frac{\cos(\Im u)}{\cosh(\Re u)+|\sin(\Im u)|}\ge0 .
$$
故 $H_n(n)=1$，$|H_n(z)|\le K e^{-\delta|\Im z|}$，$K=C e^\ell/r$。这里用上界的 $D=1$，换成下界的 $D$ 会失去外段余量。

设 $s=x/A$，$b_x=A(1-s^2)h(u)$，$u=\operatorname{atanh}s$。内段 $1-s^2\gtrsim1/\ell$，而 $h(u)=1/[r(1+r^2s^2)]$，所以 $R/\ell^2\lesssim b_x\lesssim R/r$。近段 $k=|x-n|\le c_1 b_x$ 中，沿线段 $1-s^2$ 的相对变化为 $O(k/(A(1-s^2)))=O(c_1/r)$，于是 $|u-v|\lesssim h(u)k/b_x$。由 $h'$ 一致有界，$h(v)\asymp h(u)$。积分删因子后的对数导数，注意 $(u-v)/(2\tanh((u-v)/2))=1+O((u-v)^2)$，得 $H_n(x)=1+O(k/b_x)$，实轴近段符号不变。

**第 30 行应明确用 1 约束 sinc。** 最近项取 $k\le1/2$ 时整个乘积至多 $1+O(1/b_x)$。若窗内没有这样的整数，直接从距离 $1/2$ 开始估计。其余近项用 $1/(\pi k)$，乘上误差后每项只付 $O(1/b_x)$。两侧各一列间距 1 的倒数，故合计至多 $(2/\pi)\log b_x+O(1)$。不需要整项严格小于等于 1。

**若把 1 用在整个乘积上，可构造反例。** 取 $t=\kappa\ell$，固定一个可行的 $b,M,T$，并在选择 $T$ 时给扰动留严格裕量。写 $q_R$ 表示这一构造的计数函数。在有界 $y$ 区间，
$$
 q_R(y/r)\longrightarrow Q(y)=\int_0^y\left(\frac{\kappa}{\pi}s^2+M b(s/T)\right)\,ds .
$$
收敛在紧集上一致，因常数项 $\ell(\alpha-d_*)/(\pi r)=-\kappa/(\pi r)$ 消失，$r^2\tanh^2(s/r)\to s^2$。$Q$ 严格递增。令 $Q(y_0)=1/4$，取 $n_R$ 为最接近 $A\tanh(y_0/r)$ 的整数。对大 $R$ 它在窗内，$v=\operatorname{atanh}(n_R/A)$，$q_R(v)\to1/4$。因此该列的缩放节点趋于 $Q^{-1}(j+1/4)$。

使 $T$ 足够大，正侧 $(T,2T)$ 中存在这样的一个极限节点 $y_1$，因为对应计数长度可超过 2。其镜像 $-y_1$ 不是节点，原因是 $-1/4$ 与 $1/4$ 模 1 不同。取 $y_1$ 的小开邻域 $I$，使 $\overline I\subset(T,2T)$ 且 $\overline I\cup(-\overline I)$ 中只有这一个极限节点。取光滑函数 $\chi$ 支撑于 $I$，$\chi(y_1)\ne0$。把 $b(s)$ 改成
$$
 b(s)+\eta\chi'(T|s|),
$$
其中 $\eta\ne0$ 为充分小的固定实数。扰动光滑偶对称，在正半轴积分也是零，仍满足全部密度要求。它使 $q_R(y/r)$ 在 $y>0$ 改变 $M\eta\chi(y)$，因此对所有充分大 $R$，平移 $\theta$ 及其余全部节点不变，只有一个节点从 $v_j$ 变为 $\widetilde v_j\ne v_j$。

两种构造的 $\partial_u\log|H_{n_R}(A\tanh u)|$ 在 $u=v$ 的差正好为
$$
 \operatorname{csch}(v-\widetilde v_j)-\operatorname{csch}(v-v_j)\ne0 .
$$
归一化常数不参与求导。故两种固定构造中至少一种在无穷多个 $R$ 上有非零斜率。由于 sinc 在中心值为 1、导数为零，整个最近项在该整数一侧可严格超过 1。此反例仅排除加强读法，上述行和界保持有效。

**第 32–43 行远项。** 利用
$$
 \frac1{|\tanh(u-v)|}
 =\frac{A(1-s\,n/A)}{k}\le\frac{A(1-s^2)}{k}+1
$$
及实轴乘积界，每项至多 $C h(v)(A(1-s^2)/k^2+1/k)$。第二部分从 $c_1 b_x$ 到 $O(R)$，和为 $O((1+\log\ell)/r)$。第一部分在 $|s|\le1/r$ 或 $k\le A|s|/2$ 时由 $h(v)\lesssim h(u)$ 和 $\sum_{k>c_1 b_x}k^{-2}=O(1/b_x)$ 控制。剩下 $|s|>1/r,\ k>A|s|/2$，直接用 $h(v)\le1/r$ 得 $O(1/(r|s|))$。故没有第二个 $\log r$ 代价。

## 第 45–97 行 · 频谱方向与样本回填

在 $|\Re z|\le R+3R/(4\ell)$，令 $a=R/(8\ell)$。沿 $[n,z]$ 上各点的半径 $a$ 圆盘均留在割域内。由
$$
 \frac{1-H_n(z)}{z-n}=-\int_0^1 H_n'(n+s(z-n))\,ds
$$
及其导数，乘 $2R+1$ 后得 $Q=O(K\ell)$，$Q'=O(K\ell^2/R)$。外段 $|\Re z|\ge R+R/(4\ell)$ 用实部距离直接求和得 $O(K\log\ell)$。这些界容许在有限实轴取有界边界分布。

写 $Q=P-V$，其中 $P=\pi^{-1}\sum_n a_n/(z-n)$，$V=\pi^{-1}\sum_n a_nH_n(z)/(z-n)$。以 $e^{-ix\xi}$ 为 Fourier 约定，有
$$
 \frac1{x-i\epsilon}=i\int_{-\infty}^0 e^{\epsilon s}e^{ixs}\,ds,\qquad
 \widehat{P_-}(\xi)=2i\mathbf1_{\xi<0}\sum_n a_n e^{-in\xi}.
$$
$V_-=P_--Q_-$ 存在。对支撑于 $(-\delta,\infty)$ 的光滑紧支测试函数，先在两条严格负高度间移线。固定两高度时竖边由分部积分消失。下线 $-Y$ 上测试变换的 $L^1$ 界乘 $V$ 的上界至多 $C_R(1+Y)^2e^{-\eta Y}/Y$，其中 $\eta>0$ 为支撑间隙。取边界及 $Y\to\infty$，得 $\operatorname{supp}\widehat V_-\subset(-\infty,-\delta]$。这里固定 $R$ 再移线，$C_R$ 不作一致常数。

充分大 $R$ 有 $\delta<1/2$。当 $\xi>\pi-\delta$，共轭镜像支撑在 $[-\pi-1,-\pi+1]$，不贡献。故在该开集上分布意义下
$$
 \widehat W(\xi)=\frac{\widehat\psi(\xi-\pi)}{2i}\widehat P_-(\xi-\pi)
 =\mathbf1_{\xi<\pi}\sum_n d_ne^{-in\xi}=\widehat G(\xi).
$$
这里 $a_ne^{in\pi}=d_n$，而 $\widehat\psi=1$ 在所需区间 $[-\delta,0]$。结果包含旧端点 $\pi$ 附近的分布检验，未留下原子。实值反射给另一侧，从而 $E_0$ 闭谱合格。

设 $a_0=R/(4\ell)$。内段卷积取 $|y|\le a_0$，以 $Q'$ 界乘 $\int |y\psi(y)|dy$，其余用 $O_j(K\ell a_0^{-j})$。因 $\int\psi=1$，得
$$
 E_0d=G-\sin(\pi x)Q(x)+o(1)=\sum_n d_n\operatorname{sinc}(\pi(x-n))H_n(x)+o(1).
$$
外段卷积同样拆分得 $O(K\log\ell)+o(1)=o(\log R)$，$G=O(\log\ell)$，无需将局部核乘积解释为全轴带限函数。在整数处内段卷积严格实值，故 $\|T_RE_0-I\|_{\infty\to\infty}\le O_j(K\ell a_0^{-j})$。即使取 $j=1$，再乘 $O(\log R)$ 也趋零。Neumann 逆对所有数据共用，回填全轴变化 $o(1)$。没有直接补入带宽 $\pi$ 的基数和。

## 第 30 行的第二种反证 · 不调整密度

以下计算把反例固定在 $n$ 最接近 $A/2$ 的一列。记 $v=\operatorname{atanh}(n/A)$，$a=q(v)$，$X=q^{-1}$，由 $v$ 到原点有固定正距离。用光滑偶函数 $\chi$ 在零附近取 1，在一个充分小的固定邻域外取 0。定义
$$
 F(s)=\operatorname{csch}(v-X(a+s))+\rho(v)\frac{\chi(s/\ell)}s .
$$
展开 $X(a+s)=v+s/\rho(v)-\rho'(v)s^2/(2\rho(v)^3)+O_R(s^3)$ 得 $F(0)=-\rho'(v)/(2\rho(v))$。

这里 $\|F''\|_1=O(1/r)$，依据如下。

- $|s|\le c\ell$ 时，$X(a+s)$ 落在远离中心及修正支撑的固定紧区间。相对变量 $s/\ell$ 下逆映射的一阶导数有正下界，各固定阶导数有统一上界，原因是该区间上 $\rho/\ell$ 正且各阶一致有界。减去极部后 $F$ 关于此变量的二阶导数一致有界，故这段积分 $O(1/\ell)$。
- 选 $\chi$ 支撑在 $(-c,c)$。余段 $|v-X(a+s)|$ 有正下界，求导两次后积分受
$$
 C\int e^{-|v-X|}X'^2\,ds+C\int |X''|\,ds
 \le C'\sup X'+C\int\frac{|\rho'(y)|}{\rho(y)^2}\,dy
 =O(1/r)
$$
控制。末步在 $|y|\le1$ 用 $|\rho'|\lesssim r^2+\ell|y|$、$\rho\gtrsim r+\ell y^2$，其外用指数衰减。

在每个整数中心的单位格应用积分余项式的中点公式，误差总和至多 $C\|F''\|_1$。补入奇函数的主值积分及非零整数对称和均为零。$s=0$ 两侧小区间经 $X$ 映射的长度比趋 1，换元不改变主值。扣除 $F(0)$ 得
$$
 \sum_{k\ne0}\operatorname{csch}(v-X(a+k))=
 \operatorname{pv}\!\int\operatorname{csch}(v-y)\rho(y)\,dy
 +\frac{\rho'(v)}{2\rho(v)}+O(1/r).
$$
设 $p$ 为中心修正引起的势差。加上指数项的对数导数后，连续部分正好是 $-p'(v)$。零质量、支撑宽 $O(1/r)$ 及此处核导数光滑给 $p'(v)=O(1/r)$。所以
$$
 \left.\partial_u\log|H_n(A\tanh u)|\right|_{u=v}
 =\frac{\rho'(v)}{2\rho(v)}+O(1/r)
 \longrightarrow\frac{1-(1/2)^2}{1/2}=\frac32 .
$$
换到原坐标后导数约为 $2/A>0$，乘 sinc 不改变节点导数。故对每个充分大的 $R$，该列在 $n$ 右边足够近处都超过 1。这里的超额很小，不能用它否定加性 $O(1)$ 的行和结论。
