# 小位移的中心项与二维方向项可以同时取得

这是 R079 的审稿后探索。它在 [单斜率下界](SLACK.md) 上加入一对平滑扰动。关键在于给测量误差留出**随格点变化**的额度。若直接把全部误差统一打折，方向项的首系数也会被打折。

## 一　结论

模型和极值均按 [R071](../R071/README.md)。闭圆盘带宽 $0<B<\pi$ 固定，$q=\tan^2(B/4)$，$R\ge1$ 为整数，$|v|=1$。存在只依赖 B 的有限常数 $C_0,C_1$，对 $C_0q^R\le t\le1/2$ 一致有
$$
\boxed{\left|\frac{M_R(q^R)}{q^R}
-\|v\|_1\log R-\frac2t\right|\le C_1 .}
\tag{1}
$$
上侧直接来自 [R075 圆盘上界](../R075/DISK.md)。下侧将证明更一般的形式。设 $\epsilon>0$，$\ell=\log_+(\epsilon/q^R)$，$C_0\epsilon\le t\le1/2$，则
$$
M_R(\epsilon)\ \ge\
\epsilon\left[\|v\|_1\log\left(1+\frac R{1+\ell}\right)+\frac2t-C_1\right].
\tag{2}
$$
这里 $\log_+ a=\max(0,\log a)$。没有断言任意噪声的相应上侧，或 $t<C_0\epsilon$ 时仍能按此式取得中心项。后一个限制有实际意义，因为物面亮度受限，光学场导数全域有固定上界。

特别地，若 $v$ 固定且 $t\log R\to a\in(0,\infty)$，则极限为
$$
\frac{M_R(q^R)}{q^R\log R}\ \longrightarrow\ \|v\|_1+2/a.
$$
若 $C_0q^R\le t$ 且 $t\log R\to0$，则 $t M_R(q^R)/q^R\to2$。这两种极限均允许方向变化，前一种须相应将 $\|v\|_1$ 留在差式左侧或要求其收敛。

## 二　花掉中心点的两份误差

写 $s=z\cdot v$，$y=z-sv$，$w=\xi\cdot v$。取径向非负 $\chi\in C_c^\infty(\{|\xi|< B/2\})$，积分为 1。约定用 $e^{i\xi\cdot z}$ 合成。置
$$
c(z)=\int e^{i\xi\cdot z}\chi(\xi)\,d\xi,\qquad
b_t(z)=\int e^{i\xi\cdot z}w\cot(tw/2)\chi(\xi)\,d\xi.
$$
零频率因子取 $2/t$。两函数为实偶函数。$c(0)=1$，任意 $z\ne0$ 有 $|c(z)|<1$，否则相位在一个开集上常值。c 快速衰减。$t b_t$ 的全部 Schwartz 半范数在 v、t 上一致有界，因为 $tw\cot(tw/2)$ 的可去延拓在所需紧区间解析且乘了固定光滑截断。

令
$$
S(z)=\epsilon\int_0^s b_t(y+r v)\,dr,\quad
F_e=S-\epsilon c,\quad G_e=S+\epsilon c .
$$
有 $\|S\|_\infty\le C_B\epsilon/t$，由 $|t b_t(y+r v)|\le C_B/(1+r^2)$ 可知。S 的分布谱也在闭盘 $|\xi|\le B/2$。一种直接证明是对 $b_t$ 的积分逐频率沿 v 积分，得到因子 $(e^{iws}-1)/(iw)$。在 $|w|\le\delta$ 先删去一条窄带。其余积分是支撑在 $\xi$ 和 $\xi-wv$ 两类频率的有限测度，后者是正交投影，仍在原盘。令 $\delta\downarrow0$，由差商模至多 $|s|$ 得温和分布收敛。这里未对 $1/w$ 单独取绝对积分。

直接平移积分，得到
$$
S(z+tv)-S(z-tv)
=\epsilon\int e^{i\xi\cdot z}\,2[1+\cos(tw)]\chi(\xi)\,d\xi.
$$
故两个有符号光学校正恰满足
$$
F_e-G_e=-2\epsilon c,\qquad
F_e(\cdot+tv)-G_e(\cdot-tv)=2\epsilon c,\qquad
\partial_v F_e(0)=\epsilon b_t(0)=2\epsilon/t+O_B(\epsilon t).
\tag{3}
$$
最后一步由 $tw\cot(tw/2)=2+O((tw)^2)$ 得出。取闭盘邻域上的光滑截断逆传递率，逆变换一范数仅依赖 B，因指定高斯及方箱的频响在所需区域无零。两个校正可由支撑不变、实值、有符号物面产生，全域模至多 $C_B\epsilon/t$。选 $C_0$ 大到让后者至多 $1/4$。

## 三　只扣去格点上已经花掉的误差

另用 R075 的奇正弦测度及共同偶校正，把它们的物面幅度预算也取为 $1/4$。即取固定
$$
0<\delta_B\le
\frac{\min_{\mathcal B} H}{4[1+\tan(B/4)]}
$$
作光学测度总变差预算。其两帧之差同为 $2J$。与 (3) 及半亮底叠加后，物面全域在单位区间。两帧差同时落在 $[-2\epsilon,2\epsilon]$ 内等价于
$$
|J(n,m)|\le\epsilon(1-|c(n,m)|).
\tag{4}
$$
这是 $|a+b|\vee|a-b|=|a|+|b|$ 的逐格点应用。中心点 $J(0,0)=0$ 自动满足。去掉此恒零坐标，其余权重均正，原距离对偶逐坐标加权后，奇场所能取得的最大方向导数除以 $\epsilon$ 等于
$$
\inf_P \left[
\sum_{(n,m)\ne(0,0)}(1-|c(n,m)|)|a_{nm}|+
\delta_B Z\right],\qquad
Z=\epsilon^{-1}\|v\cdot\xi-P\|_{\mathcal B}.
\tag{5}
$$

## 四　证明加权后只损失常数

在 [单斜率证明](SLACK.md) 中，将 $\phi(u)\cot(u/2)/\pi$ 改为 $2\phi(u)/(\pi u)$，其中 $\phi(u)=(1-u/u_0)_+$ 对 $u\ge0$。这个核也见 R075 的 REMAINDER.md（94b7b7a）。对应
$$
T_h(k)=\frac2\pi\int_h^{u_0}\phi(u)\sin(ku)\,\frac{du}{u},\qquad 0<h\le u_0/2.
$$
除原有的高频余量，还需要小频率的余量。对 $0<u_0\le1$ 有绝对常数 $c_*>0$ 使
$$
1-|T_h(k)|\ \ge\ c_*
\left[\frac1{1+u_0|k|}+\min(1,h|k|)\right].
\tag{6}
$$
只需考虑 $k\ge0$。微分 $T_0$，并由正弦积分极限可得
$$
1-T_0(k)=\frac2\pi\int_{ku_0}^\infty\frac{1-\cos x}{x^2}\,dx
\ge \frac{c}{1+ku_0}.
$$
下界例如只积 $[a,2a]$，$a=4+ku_0$，分子积分至少 $a-2$。当 $kh\le\pi/2$ 时，去掉的首段在 $2kh/\pi^2$ 与 $2\int_0^{\pi/2}(\sin x)/x\,dx\,/\,\pi<1$ 之间。若 $T_h\ge0$，两项余量相加。若 $T_h<0$，仍有固定正常数余量。当 $kh>\pi/2$，直接用递减权振荡积分得 $|T_h(k)|\le 8/\pi^2<1$。故 (6) 成立。

令 $k=k_{nm}=n+(-1)^{n+m}m$。由 $|k|\le |n|+|m|$ 及 c 的快速衰减，可选固定 $N_B$，使 $|n|+|m|>N_B$ 时
$$
|c(n,m)|\le c_*/[2(1+|k|)].
$$
因此这些指标扣去 $|c(n,m)|$ 后仍至少留有原缺额的一半。对其余有限多个非零格点，$1-|c(n,m)|$ 有严格正下界。再缩小 $u_0$ 使 $2|k|u_0/\pi\le(1-|c(n,m)|)/2$ 全部成立。由 $|T_h(k)|\le2|k|u_0/\pi$ 得
$$
1-|c(n,m)|-|T_h(k_{nm})|\ \ge\
c'_B\min(1,h|k_{nm}|)
\tag{7}
$$
对全部非零指标成立。$u_0$ 只缩小，仍满足外推所需的那些上界。

将 [单斜率证明](SLACK.md) 中的 $S$ 换成 (7) 左侧乘 $|a_{nm}|$ 后的和，A 换成 (5) 的加权和。该文式 (4) 的两条不等式继续成立，第二条只需把常数换为 $2/c'_B$。实段外推用的是第二条，复盘外推用的是 Z，两者都未用未加权的总成本。因此余下推导逐行成立，$h^2=L_B(1+\ell)/R$，$L_B$ 足够大，可以吸收 $S$ 和 $\delta_B Z$。目标项的积分仍为 $2\|v\|_1\log(1/h)+O_B(1)$。若 h 太大则奇场取零即可。于是 (5) 不小于 $\|v\|_1\log(1+R/(1+\ell))-C_B$。与 (3) 相加得到 (2)。

**边界。** (5) 中达到该值的测度可依赖方向和 R，且两世界允许不同物面。偶校正的有界原函数可能不是有限测度生成，所用模型只要求物面有界且为分布带限。这一构造没有给出给定纹理的估计误差，亦没有证明固定 t 下剩余有界常数的极限。
