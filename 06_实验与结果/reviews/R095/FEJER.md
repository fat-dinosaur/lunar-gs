# 一条无需二尺度弱星提取的上界证明

这是 `3308053` 的替代证明，可与原文的联合密度路线互查。它仍用振荡相位，但不需先证明极限信号的高次谐波消去推出实值边界幅度。下面只在频谱矩上取子列。所有测试频率 m 和紧支撑均先固定，再使 R 趋于无穷。

设 $\omega(\theta)=2\arcsin(b\sin(\theta/2))$，$r(\theta)=1/\omega'(\theta)$，$\theta_y=r^{-1}(y)$，$\varphi(y)=\theta_y-y\omega(\theta_y)$。令 $g_R$ 为归一化的奇函数零样本列。按原稿 `ba:moments` 提取 $u_{R+j}/\sqrt R\to a_j$，$A(z)=\sum_{j\ge0}a_j z^j$。

## 一　局部振荡积分

给定实 $\chi\in C_c^\infty((1/b,\infty))$，记
$$
 L_m^{(R)}=\int \chi(y)\,g_R(-Ry)e^{-imR\varphi(y)}\,dy .
$$
原稿的余弦重建也可由以下形式得到。只需正频支，写
$$
 f_{m,R}(\xi)=\int\chi(y)e^{-iR(m\varphi(y)+y\xi)}\,dy.
$$
当 $m\ge1$，$m\varphi'(y)+\xi=\xi-m\omega(\theta_y)$ 在非正频率及零频邻域上远离零，由分部积分可删去这一部分。删去的误差在任意固定阶导数上都为 $O_N(R^{-N})$。在其余部分先乘固定的正频光滑截断，记为 f。下式各项都作用于闭频带上的光滑函数
$$
 L_m^{(R)}
 =\frac1{\pi i}\sum_{k\ge R}u_k
 \int_0^\pi \frac{f(\omega(\theta))}{\sin\omega(\theta)}
               \cos(k\theta)\,d\theta+o(1).
\tag{1}
$$
系数 $1/\pi$ 由取奇部的 $1/2$ 和正余弦系数 $2/\pi$ 相乘。f 在原点附近为零，且在 $\pi$ 端反射后光滑。每一固定 R 的余弦级数按闭频带上的三阶导数收敛，之后才与紧支撑分布配对。不要求这些级数截断对 R 一致。

当 $m\ge2$，两个相位为 $-R[m\varphi(y)+y\omega(\theta)]\pm k\theta$。若纵向驻相则 $\omega(\theta)=m\omega(\theta_y)$，由单调性 $\theta>\theta_y$，从而 $y\omega'(\theta)<1$，不可能同时有 $k/R\ge1$ 的横向驻相。负弧上符号相反、模相同。先把余弦反射成整圆积分，在 $\theta=0$ 邻域由截断消去，$\theta=\pi$ 无端点项。$k/R$ 在有界区间时按紧性得统一的相位梯度下界 $c_{m,\chi}(R+k)$，其余 $k/R$ 直接用角向导数。对每个相位用梯度分部积分四次，和式由 $\sum_{k\ge R} C\sqrt{k+1}(R+k)^{-4}=o(1)$ 控制。

当 $m=1$，先按 y 作驻相。二阶导 $\varphi''=-\omega'/r'$，振荡指数带负号，故高斯相位为 $+i\pi/4$。消去 $e^{-iR\theta}$ 后余项在四阶导数上一致 $O(1/R)$，可由对二次相位作 Fourier 反演验证。取 $k=R+j$，余弦分成正支 $e^{ij\theta}/2$ 和反支 $e^{-i(2R+j)\theta}/2$。对紧支撑弧积分四次分部，主导函数 $C(1+j)^{1/2-4}$ 可和。于是沿所取子列
$$
 L_1^{(R)}\longrightarrow L(\chi)=
 \frac{e^{i\pi/4}}{i\sqrt{2\pi}}
 \int_0^\pi A(e^{i\theta})
  \frac{\chi(r(\theta))}{\sin\omega(\theta)}
  \sqrt{\frac{r'(\theta)}{\omega'(\theta)}}\,d\theta .
\tag{2}
$$
这里用分布配对记号，未预设 A 在边界可积。

## 二　有限 Fourier 核逼近两个相反的相位

取
$$
 F_N(\alpha)=\frac1{N+1}\left|\sum_{j=0}^N e^{ij\alpha}\right|^2,\qquad
 P_{N,\beta}(\alpha)=\tfrac12[F_N(\alpha-\beta)-F_N(\alpha-\beta-\pi)] .
$$
$F_N$ 非负，关于 $d\alpha/(2\pi)$ 的质量为 1。$P_{N,\beta}$ 无常数项，绝对质量至多 1，正一次 Fourier 系数为 $e^{-i\beta}N/(N+1)$。于是 (1)、(2) 及 $L_{-m}^{(R)}=\overline{L_m^{(R)}}$ 给
$$
\lim_R\int \chi(y)g_R(-Ry)P_{N,\beta}(R\varphi(y))\,dy
=2\frac{N}{N+1}\operatorname{Re}\big(e^{i\beta}L(\chi)\big).
$$
左侧的绝对值上界为
$$
\lim_R \int |\chi(y)|\,|P_{N,\beta}(R\varphi(y))|\,dy
=\|\chi\|_1 \int_0^{2\pi}|P_{N,\beta}(\alpha)|\,\frac{d\alpha}{2\pi}
\le\|\chi\|_1.
$$
等式来自 $\varphi'$ 在所选紧支撑上远离零。换元后对每个非零 Fourier 模用 Riemann–Lebesgue，再一致逼近连续周期函数 $|P_{N,\beta}|$。不需要有随 N 一致的积分误差。选定 $\beta$ 再令 $N\to\infty$，得
$$
|L(\chi)|\le\tfrac12\|\chi\|_1 .
\tag{3}
$$
这一步只有两个相反相位的差能同时消去未知常数模并保留一次系数的极限模 1。若只用单个非负峰，常数模必须另行处理。

对实测试的 (3) 先分别表示实部和虚部的有界密度，再取可数稠密相位 $\beta$，得 $L(\chi)=\int\chi(y)\Gamma(y)\,dy$ 且 $|\Gamma|\le1/2$ 几乎处处。将 (2) 换元回 $dy=r'd\theta$，取模即得原稿 `ba:modulus`。

## 三　不使用点支撑分布分类也可去掉端点

A 的边界 Fourier 系数有界，故阶数至多二。设 f 为两条开弧上得到的可积密度。分布 $T=A-f$ 支撑在 $\{0,\pi\}$。将 $(1-e^{2i\theta})^3$ 乘到 T 上即得零，因为它在两点三阶消失，用宽度趋零的截断后 $C^2$ 模趋零。若 $t_n$ 是 T 的 Fourier 系数，便有
$$
 t_n-3t_{n-2}+3t_{n-4}-t_{n-6}=0 .
$$
每个奇偶子列都在整个整数轴上为二次以下多项式。A 无负频且 f 的负频系数趋零，故这两个多项式均为零。于是 A 是 f 的解析 Poisson 延拓。与原稿相同，用
$$
 Q_\lambda(z)=\left(\frac{1+\lambda}{2}
                \frac{1-z}{1-\lambda z}\right)^2,\qquad0<\lambda<1
$$
将 $A/\mathcal O_B$ 正则化。$Q_\lambda/\mathcal O_B$ 连续至闭盘，且 $|Q_\lambda|\le1$。边界数据的 $L^1$ 收敛经有界乘子保留，Poisson 公式和 $\lambda\uparrow1$ 给盘内 $|A|\le|\mathcal O_B|$，可在 $-q$ 处求值。

以上推导还可放宽初始矩界。只对 $T_j-T_{j-2}$ 带外续零，逆变换一范数 $O_B(\sqrt j)$，通过先缩带后还原可得 $|u_j-u_{j-2}|\le C_B\sqrt j$。利用前 R 个零矩，对 $R\ge2$ 得 $|u_{R+j}|\le C_B(1+j)\sqrt{R+j}$。这已足够，四次分部的支配项改成 $(1+j)^{-5/2}$，几何主导改成 $(1+j)q^j$，端点消去时将三次幂改成四次幂即可。原稿的分片证明给独立于零矩条件的更强初始界，可以保留。
