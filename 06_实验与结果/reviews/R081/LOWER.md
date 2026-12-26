# 任意固定维数的方向下界

固定整数 $d\ge2$，谱球 $\|\xi\|_2\le B<\pi$，$B>0$。空间仍取完整整数方窗 $\|n\|_\infty\le R$。核为标准差 $3/4$ 的各向同性高斯与坐标轴单位方箱，物面全域在 $[0,1]$，允许分布谱。沿单位向量 v 比较 $\pm tv$，$0<t\le 1/2$，允许分场，模型、极值定义见 [R071](../R071/README.md)。设 $q=\tan^2(B/4)$，$\epsilon>0$，$\ell=\log_+(\epsilon/q^R)$。有仅依赖 B、d 的常数 $C_0,C_1$ 使
$$
C_0\epsilon\le t\quad\Longrightarrow\quad
\boxed{\displaystyle\frac{M_R(\epsilon)}{\epsilon}\ge
\|v\|_1\log\left(1+\frac{R}{1+\ell}\right)+\frac2t-C_1.}
\tag{1}
$$
下界可用偏离半亮的频谱总变差受限的物面，任意固定正预算只改变两个常数。本证明是从 [R079 联合外推](../R079/SLACK.md) 与 [R075 斜率平均](../R075/REMAINDER.md) 延伸出的高维方案。横频使用固定分布的积分平均，不需要随机抽样。

## 一　低频项与加权距离

先反射使 $v_j\ge0$。取非负偶光滑密度 $\chi_v$，由以 $\pm Bv/3$ 为中心、半径 $B/12$ 的两个径向小团平均而成，总积分为 1。支撑上 $|w|=|v\cdot\xi|\ge B/4$。置
$$
c(z)=\int e^{i\xi\cdot z}\chi_v(\xi)d\xi,\qquad
S(z)=-i\epsilon\int e^{i\xi\cdot z}\cot(tw/2)\chi_v(\xi)d\xi .
$$
S 实奇，c 实偶。直接取两个光学扰动 $S-\epsilon c,S+\epsilon c$，则首帧差 $-2\epsilon c$、次帧差 $+2\epsilon c$，因 $\sin(tw)\cot(tw/2)=1+\cos(tw)$。中心导数为 $\epsilon\int w\cot(tw/2)\chi_v\,d\xi=2\epsilon/t+O_B(\epsilon t)$。频响在球上有正下界，反滤波后两物面扰动的谱总变差均为 $O_{B,d}(\epsilon/t)$，可用 $C_0$ 限在 $1/4$ 内。这里避开零纵频，省去 [R079 原函数](../R079/SMALL_T.md) 的分布极限。对非零格点 n，存在一致的 $\delta>0$，
$$
|c(n)|\le1-\delta,\qquad |c(n)|\le C_{B,d}(1+\|n\|_\infty)^{-2}.
\tag{2}
$$
这是固定光滑团的 Fourier 变换乘 $\cos(Bv\cdot n/3)$，非零点模严格小于 1。

再叠加 R079 的奇测度场 J、共同偶校正与半亮底。即 $J(z)=\int\sin(\xi\cdot z)d\mu$，共同校正为 $-\int \tan(tw/2)\cos(\xi\cdot z)d\mu$。固定小正总变差上限 $\lambda$，给两物面各留 $1/4$。两帧同时满足预算当且仅当 $|J(n)|\le\epsilon(1-|c(n)|)$。中心自动满足。由 [加权距离对偶](../R079/SMALL_T.md)，J 的最大中心方向导数除以 $\epsilon$ 等于
$$
\inf_P(A+\lambda Z),\quad
P(\xi)=\sum_n a_n\sin(n\cdot\xi),\quad
A=\sum_n(1-|c(n)|)|a_n|,\quad
Z=\epsilon^{-1}\|v\cdot\xi-P(\xi)\|_{\infty,\mathcal B}.
\tag{3}
$$
实系数，指标为窗内非零格点，$\mathcal B$ 为闭谱球。原因是消去子空间 $(P,-a)$ 的泛函由谱测度和其正弦矩构成，距离范数分别是 $\lambda/\epsilon$ 倍一致范数与加权一范数之和。目标中心导数再加上 S 的贡献。

## 二　分开主轴和横轴的积分权

取 $0<h\le u_0/2$，$0<u_0\le1$。记 $\phi(u)=(1-u/u_0)_+$，$u\ge0$，
$$
T(k)=\frac2\pi\int_h^{u_0}\phi(u)\sin(ku)\frac{du}u,\qquad k\in\mathbb R.
$$
由 [R079 式 (6)](../R079/SMALL_T.md) 的证明，对实 k 都有
$$
|T(k)|\le1-c_*\left[\frac1{1+u_0|k|}+\min(1,h|k|)\right].
\tag{4}
$$
亦有 $|T(k)-\operatorname{sgn}k|\le C[(1+u_0|k|)^{-1}+h|k|]$。后式由 $h=0$ 时的尾积分及首段直接绝对估计得到。

对每个 j，将 P 投影到第 j 轴奇、其他轴偶的部分
$$
P_j(\xi)=\sum_n a_n\sin(n_j\xi_j)\prod_{i\ne j}\cos(n_i\xi_i).
$$
各自的球上误差不超过 $\epsilon Z$，由坐标反射平均得到。取相互独立且同分布的实变量 $Y_i$，密度偶、光滑、支撑于 $1\le |Y_i|\le2$，固定不变。大常数 M 只依赖 d。定义
$$
I=\frac2\pi\sum_{j=1}^d\int_h^{u_0}\phi(u)
\,\mathbb E P_j(\xi_j=\pi-u,\ \xi_i=M Y_i u\ (i\ne j))\,\frac{du}u .
$$
每个系数 $a_n$ 的权是 $\sum_j(-1)^{n_j+1}W_j$，其中
$$
W_j=\mathbb E T(n_j+M\sum_{i\ne j} n_iY_i).
$$
以下将证明，若参数选取得当，则所有非零 n 满足
$$
\sum_j|W_j|\le 1-|c(n)|-\eta\min(1,hN),\qquad N=\|n\|_\infty
\tag{5}
$$
且 $\eta>0$ 固定。于是 $I\le A-\eta D$，$D=\sum_n |a_n|\min(1,hN)$。此处整个 d 维窗只有一份预算。

**第一步，比较大的两个频率。** 对每一固定 n 重排至 $|n_1|=N$、$\max_{i>1}|n_i|=rN$，$0\le r\le1$。设 $N'_j=\max_{i\ne j}|n_i|$。若 $N'_j>0$，有
$$
|W_j|\le C |n_j|/(M N'_j).
\tag{6}
$$
因 $\psi(s)=\mathbb E e^{isY}$ 可积且模至多 1，原积分中的 $\sin(n_ju)$ 按 $|n_j|u$ 放大，保留一个 $\psi(MN'_j u)$ 即可。若 $r\ge r_0$，选 $M\gg d/r_0$ 就使总和至多 $1/2$。$r_0$ 在下步选定。

**第二步，单一大频率。** 令 $r\le r_0\le1/(8d)$，$M\ge4$。主轴由 (4) 及横频分布对称性满足
$$
|W_1|\le1-c_*\left[\frac1{1+u_0(1+2dMr)N}+\frac12\min(1,hN)\right].
\tag{7}
$$
至少半数横移使自变量模不小于 N。对 $j>1$，写 $X=M\sum_{i\ne j} n_i Y_i$。因 Y 避开零，$|X|\ge MN(1-2dr)\ge3MN/4$。故 $|X+n_j|\ge MN/2$，且其符号与 X 相同，平均为零。$h=0$ 的尾积分给 $C/(1+u_0 MN)$。删掉的 $[0,h]$ 段先对 Y 平均，留下的正弦是 $\sin(n_j u)$，其贡献至多 $C h r N$。与 (6) 合起来，
$$
|W_j|\le C\min\left\{r/M,\ (1+u_0 MN)^{-1}+hrN\right\}.
$$
右边至多
$$
C'\left[\frac{1/M+(1+2d)r}{1+u_0(1+2dMr)N}
+r\min(1,hN)\right].
$$
确实 $\min(r/M,hrN)\le r\min(1,hN)$，而 $\min(r/M,(1+x)^{-1})(1+(1/M+2dr)x)\le r/M+1/M+2dr$。先取 $r_0$ 足够小，再选 M 足够大，就可由 (7) 的两项余量各支付所有次轴之和且至少留下各一半。合并两步，存在固定 $\eta_0>0$ 使
$$
\sum_j|W_j|\le1-\eta_0[(1+u_0 N)^{-1}+\min(1,hN)] .
$$
常数可依赖已选定的 M。

**第三步，加权。** 由 (2)，充分大的 N 上 $|c(n)|\le\eta_0/(2(1+N))$，故仍有缺额。其余有限个 N 用 $|W_j|\le2|n_j|u_0/\pi$，只需再缩小 $u_0$ 即可使总和至多 $\delta/2$。这证明了 (5)。

## 三　代入一维切片

每个 j 和每组 Y 固定后，记 $Q(x)=P_j(x,M u Y_{\ne j})$（x 放在 j 轴），
$b=(B^2-M^2u^2\sum_{i\ne j}Y_i^2)^{1/2}$。缩小 $u_0$，对所有切片同时有 $b\ge B/2$、$B-b\le C_{B,d}u^2$。带内 $|Q(x)-v_j x|\le\epsilon Z$，另有
$$
|Q(\pi-s)|\le(u/h)D,\qquad |s|\le u,\quad h\le u .
$$
这次不需联合切片。按 [R079 式 (5)](../R079/SLACK.md) 的 Taylor 传播法，当 $Ru^2\ge1$ 时
$$
|Q(\pi-u)-v_j(\pi-u)|
\le C_{B,d}\,[1+(u/h)D+(1+Z)e^\ell]e^{-c_{B,d}Ru^2}.
\tag{8}
$$
引理只用两条输入界和 $0\le-\log q_b+\log q=O_{B,d}(u^2)$。对上界中的常数，先定横频 M，再定 Taylor 外推的小实段比例和次数因子，最后缩小 $u_0$，可令复盘尾项的指数损失抵销全部 $O_{B,d}(Ru^2)$，无需随 Y 改变。

取 $h^2=L(1+\ell)/R$，L 为足够大的固定数。若 $h>u_0/2$，(1) 中对数已被常数控制，取奇场为零即可。否则 $Ru^2\ge1$，用 (8) 下估 I，以 $u/h$ 换元，误差不超过
$$
C_{B,d}\int_1^\infty [1+sD+(1+Z)e^\ell]
 e^{-c_{B,d} L(1+\ell)s^2}\,\frac{ds}{s}
\le 1+\eta D/2+\lambda Z/2 .
$$
这里 L 的选择对所有 $\ell\ge0$ 一致。线性目标的积分为 $2\|v\|_1\log(1/h)+O_{B,d}(1)$。结合 (5)，得 $A+\lambda Z\ge\|v\|_1\log(1+R/(1+\ell))-O_{B,d}(1)$。取下确界并加上低频项即得 (1)。当 $C_0\epsilon>t$，取低频扰动为零，同一证明仍给出不含 $2/t$ 的方向下界。
