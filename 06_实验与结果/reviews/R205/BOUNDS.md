# 逐族、最坏与达到 · 反查式 (1)–(13)

沿用 [R197 符号表](https://github.com/fat-dinosaur/lunar-gs/blob/91deb3436059a5f51fc2d8d0db3ee4961216aef6/06_实验与结果/reviews/R197/main.tex#L51-L78)。有限非空单位向量族 $A$ 可随 $c\ge1$ 改变，$G$ 为白高斯，$M=\max_i a_i\cdot G$，$V=EM,\ L=cV,\ R=P(M>c)/Q(c),\ J=E e^{cM-c^2/2}$。$Q$ 是标准正态右尾。$D_-,D_+,D$ 分别在 $L\le K$ 取 $(J-R)_+,(R-J)_+,|R-J|$ 的上确界。以下常数均与点数、维数、相关结构及非空保留集的质量无关。

## 1. 比较和随机子集

[第 145–239 行](https://github.com/fat-dinosaur/lunar-gs/blob/91deb3436059a5f51fc2d8d0db3ee4961216aef6/06_实验与结果/reviews/R197/main.tex#L145-L239) 的两类近似最大函数都可直接微分。令 $s_i=e^{p z_i}/\sum_j e^{p z_j}$。异指标的二阶导数，平滑最大值给 $-p s_i s_j$，指数型平滑最大值 $F$ 给 $(1-p)F s_i s_j$。Hessian 行和分别为零和 $F_i$。后一式的方差平移导数抵消对角修正，得到 $-\sum_{ij}(d_{ij}^2)'E F_{ij}/4$。在独立的标准输入上分部积分，不必逆协方差矩阵。取 $p\to\infty$ 时族固定。相同长度时，用相关参数的高斯插值给 Lipschitz 最大值的矩母函数上界，平滑梯度为向量的凸组合。任意有限组补一坐标到同半径 $T$ 后沿该坐标减 $T$，余坐标有界且附加坐标趋零。平移不变性给出 $\log\mathcal J(x)\le w(x)$。上述比较对有限集合本身有效，不能把距离积分擅改为到凸包的距离。

原宽度赢家均值记为 $m$，并列按序，重复向量可先合并。两点计算给 $\operatorname{diam} A\le\sqrt{2\pi} V$。$V=0$ 只剩一条方向，$R=J=1$，以下用 $V>0$。对子集质量假设，令 $r=s/c,\ k=Q(1)/2,\ \lambda=kr/V$，定义
$$
 D(z)=E_G\max_i\{a_i\cdot G+\lambda(a_i-m)\cdot z\}-V .
$$
保留原赢家得 $D(z)\ge0$。对独立白高斯 $Z$，$E D(Z)\le \lambda^2 V/2$，故 $D(Z)>\lambda r/2$ 的概率至多 $k$。好事件上，随机集合 $\{i:(a_i-m)\cdot Z\ge r\}$ 若非空则宽度至多 $V-\lambda r/2$。每个 $|a_i-m|\ge r$ 的索引同时入选且事件良好的概率至少 $Q(1)-k=k$，不需要独立。由确定性子集假设求期望，
$$
 e^{-L}\sum_{c|a_i-m|\ge s}\mu_i\le k^{-1}e^{\delta L-ks^2/(2L)} . \tag{A}
$$
空随机集计零，若宽度上界为负则好事件上只能空。$\delta\ge0$ 使负指数只会更强。这个论证不依赖 $m$ 是新质量的均值。

对任意切向选择 $X=x_i$，$H=X\cdot Y-|X|^2/2,\ U=X\cdot Y-|X|^2$，$d\sigma=e^{H-L}d\gamma$。展开指数即得
$$
 \int e^{tU-t^2|X|^2/2}d\sigma\le\exp(|1+t|w(x)-L).
$$
当 $|X|\le CL,\ w(x)\le L+\eta,\ \eta\le C\min(1,L)$，$t=\pm1/L$ 时上端指数至多 $1+\eta+\eta/L$，二次补偿也有界。负缩放时用高斯反射，故 $\int e^{|U|/L}d\sigma\le C$ 对任意 $L>0$ 成立。它控制的是有限测度积分，没有除以 $\sigma$ 的总质量。

## 2. 正侧的原证明

[第 241–280 行](https://github.com/fat-dinosaur/lunar-gs/blob/91deb3436059a5f51fc2d8d0db3ee4961216aef6/06_实验与结果/reviews/R197/main.tex#L241-L280) 取 $u=m/|m|$，$m$ 是 $A$ 中各点的凸组合，$|a_i-u|\le2|a_i-m|$。$V$ 足够小时 $|m|>0,\ \rho_i=a_i\cdot u\ge1/2$。切向 $x_i=c(a_i-\rho_i u)$ 长度至多 $CL$，宽度至多 $L$。给定垂轴分量 $Y$，取使 $z=(c-X\cdot Y/c)/\rho$ 最小的索引。所有 $\rho_i>0$，所以对原高斯律 $R=E Q(z)/Q(c)$。该选择一般不同于指数赢家。任意子集上 $\mu_i=E[e^H\mathbf1_{\{i(Y)=i\}}]$ 的和仍至多 $\mathcal J(x_B)$，再以投影收缩和比较定理上界为 $\exp(c w(A_B))$。全体和至多 $J$。

从 $z=c\rho-U/(c\rho)$ 展开 $(z+s)^2$，得到
$$
 Q(z)/\phi(c)=e^H\int_0^\infty e^{-c\rho s}e^{-(s-U/(c\rho))^2/2}\,ds .
$$
对 $s\ge0$，若 $(s-b)^2\ge s^2$ 增量非正，否则增量至多 $sb-b^2/2\le s|b|$。取 $b=U/(c\rho)$，零移位部分变元 $\rho s$ 后至多 $Q(c)/(\rho\phi(c))$，增量至多 $|U|/(c\rho)^3$。因此
$$
 R-J\le4\sum\mu_i|a_i-m|^2+C e^L c^{-2}\int |U|d\sigma
 \le C e^L L/c^2 .
$$
第一笔用 (A) 的二阶矩，第二笔用上节 $\sigma$ 的一阶矩。即使 $z<0$，恒等式及界仍成立。若把零移位积分先换成 $1/(c\rho)$，就会多出与 $L$ 无关的误差，极小预算不再能用。实际正侧的同阶必要性和首系数另见 [SMALL](SMALL.md)。

## 3. 负侧的三个不同索引

[第 303–390 行](https://github.com/fat-dinosaur/lunar-gs/blob/91deb3436059a5f51fc2d8d0db3ee4961216aef6/06_实验与结果/reviews/R197/main.tex#L303-L390) 有三个容易混用的分布。

1. $m$ 始终由原数组在未倾斜高斯下的宽度赢家定义。
2. 截断用原数组的指数贡献，$L\ge1$ 时 (A) 取 $\delta=0$，$s=c r_0$，$r_0^2=(8/k)(V/c)\log(1/V)$。损失至多 $k^{-1} e^L V^4$，因为保留赢家时最大值不变。$L<1$ 不截断。空集时直接结束。$V>v_0$ 的负侧只用 $J\le e^L\le v_0^{-2}e^L V^2$。
3. 非空保留集 $I$ 在每个候选轴上**重算**切向指数赢家。令 $y\in\operatorname{conv}A_I,\ u=y/|y|,\ \rho_i=a_i\cdot u,\ x_i=c(a_i/\rho_i-u)$。直径 $d_I$ 小，$|a_i-u|\le2d_I,\ \rho_i\ge1/2$。因
$$
 |x_i-x_j|^2/c^2=|a_i-a_j|^2/(\rho_i\rho_j)+(\rho_i^{-1}-\rho_j^{-1})^2,
$$
且 $|\rho_i-\rho_j|\le2d_I|a_i-a_j|$，相对 $cA_I$ 的距离扩大倍数在 $[1,1+\delta]$，$\delta=C d_I^2$。故 $J_I\le\mathcal J(x),\ w(x)\le L+\eta$。当 $L\ge1$，$\eta=\delta L\lesssim V^2\log(1/V)$，否则 $\eta\lesssim V^2L$。若省略截断，不能仅以 $V^2 L$ 控制增长窗。

重算的未归一贡献记 $\mu_i(y)$。$x_i$ 连续且互异，固定 $y$ 时并列零测度，沿收敛序列在极限点无并列即保证指标最终稳定。用共同环境高斯和固定族包络 $e^{CL|G|}$ 得连续性。单纯形映射权为 $(\mu_i/\rho_i)/\sum_j(\mu_j/\rho_j)$。原稿的面标号论证成立，单点可直接取不动点。在不动点，$\sum\mu_i a_i/\rho_i$ 平行 $u$，点乘 $u$ 恰为 $\mathcal J(x)$，故按 $\mu_i/\mathcal J(x)$ 取期望得到 $E_\nu X=0$。用 $\mu_i/\rho_i$ 作为赢家概率会错。

令 $q=e^{-L}\mathcal J(x)$，$\sigma=q\nu$，$M_p=\int |X|^p d\sigma$。$q\le e^{\eta-\Delta}$，但没有正的统一下界。对独立重抽的 $i,j$，用 $E_\nu X=0$ 作条件 Jensen，
$$
 M_p\le q E|x_i-x_j|^p
 \le 2^p(1+\delta)^p e^{-L}\sum_i\mu_i |c(a_i-m)|^p .
$$
只乘一次 $q$。对任意原子集，先取与 $I$ 的交集，非空时再比较距离，空时质量为零，所以 (A) 仍适用。由此 $M_p\lesssim_p L^{p/2}$。另由[中心化熵差](ENTROPY.md)，$M_1\le C e^{\eta-\Delta}(\sqrt\Delta+\Delta)\le C$。直接对有限测度 Hölder 插值得 $M_4\le M_1^{4/7}M_8^{3/7}\lesssim L^{12/7}$。这里及以下尖锐系数论证只用于 $L\ge1$。

## 4. 式 (13) 的方向与余项

[第 392–433 行](https://github.com/fat-dinosaur/lunar-gs/blob/91deb3436059a5f51fc2d8d0db3ee4961216aef6/06_实验与结果/reviews/R197/main.tex#L392-L433) 的切向指数赢家只给出一个越线候选，因而 $R\ge R_I\ge E_\gamma Q(z)/Q(c)$。写 $d_i=1/\rho_i-1,\ B_i=c^2d_i(1+d_i),\ S=U+B_i=X\cdot Y-c^2d_i$。则 $0\le B_i\le|X|^2$，$z=c-S/c$，
$$
 (c^2-z^2)/2=H+c^2d_i^2/2-S^2/(2c^2).
$$
$f(z)=\log\int_0^\infty e^{-zs-s^2/2}ds$ 在全实轴递减且凸，故 $f(z)-f(c)\ge-f'(c)S/c$。丢掉非负平方项后指数下界用 $e^v\ge1+v$。此时才换到 $\sigma$。由于 $\mathcal J(tx)$ 在正半轴非降，$t=1$ 的对数导数为 $E_\nu U\ge0$。固定有限族无并列，局部用线性因子乘高斯可积指数作包络。于是 $-f'(c)\int S\,d\sigma/c\ge0$，可从尾比下界丢去。这一项**只在积分后**保号。结合 $J_I\le\mathcal J(x)$，
$$
 e^{-L}(J-R)_+\le\mathbf1_{\{L\ge1\}} k^{-1} V^4+(2c^2)^{-1}\int S^2\,d\sigma . \tag{B}
$$
$L<1$ 时 $\int U^2 d\sigma\lesssim L^2,\ |X|\lesssim L,\ q\le e^\eta$，故第二项 $O(V^2)$。$L\ge1$ 取前述尺度不等式 $t=\pm1$，用 $Z=(|U|-w-|X|^2/2)_+$ 得 $\sigma(Z>s)\le2e^{\eta-s}$。两支分别来自 $e^{2w-L-w}$ 和 $e^{-L-w}$，均至多 $e^\eta$。故
$$
 \|S\|_{L^2(\sigma)}
 \le w\sqrt q+\tfrac32\sqrt{M_4}+2e^{\eta/2}
 \le (L+\eta)e^{\eta/2}+C L^{6/7}.
$$
代 (B)，除以 $V^2$，截断付出 $O(V^2)$，平方首项给 $1/2+O(\eta)$，交叉项 $O(L^{-1/7})$，其余不大于这个阶。整个证明不要求 $q$ 远离零。

## 5. 对余项的第二条核算法

为检验上面插值损失的来源，直接在 (B) 中保留 $q$ 的亏损。设 $\tau=1-e^{-\Delta},\ h=\log(2L)$。则 $M_1\le C\sqrt\tau$，因为 $e^{-\Delta}(\sqrt\Delta+\Delta)/\sqrt{1-e^{-\Delta}}$ 有界。取充分小的绝对 $\alpha>0$，对凸函数 $v\mapsto e^{\alpha|v|^2/L}$ 重做两独立赢家比较，有
$$
 \int e^{\alpha |X|^2/L}d\sigma
 \le q E e^{\alpha|x_i-x_j|^2/L}
 \le e^{-L}\sum_i\mu_i e^{4\alpha(1+\delta)^2|c(a_i-m)|^2/L}\le C .
$$
第二步用平方三角界和指数凸性，最后用 (A) 取 $4\alpha(1+\delta)^2<k/2$ 且与右端保留固定间距。阈值 $T=\sqrt{A_* L h}$ 取 $A_*$ 充分大。对 $p=2,4$，尾部矩至多 $C_p L^{p/2}e^{-\alpha T^2/(2L)}=O(1)$，中间部分至多 $T^{p-1}M_1$。故
$$
 M_2\lesssim 1+(L h)^{1/2}\sqrt\tau,\qquad
 M_4\lesssim 1+(L h)^{3/2}\sqrt\tau .
$$
展开 $|S|\le w+\tfrac32|X|^2+Z$ 的平方。含 $Z$ 的各项总计 $O(L)$，由 $\int Z^2d\sigma=O(1)$ 和粗界 $M_4=O(L^2)$ 即得。其余至多
$$
 w^2 q+3 w M_2+\tfrac94 M_4
 \le L^2(1-\tau)+C\eta L^2+C L+C(L h)^{3/2}\sqrt\tau.
$$
最后一项用 $L^2\tau+C'L h^3$ 控制。故原稿尖锐界的余项也可取
$$
 C\{V^2\log(1/V)+\log^3(2L)/L\}.
$$
这给系数 $1/2$ 的另一种核算，并说明原稿 $L^{-1/7}$ 足够但较宽。未求最小余项，也未把这个加强写入原稿。

## 6. 保留两点但质量消失

以下是 A 对稿后给出的压力例，主持人按原半径复核。令 $t\to\infty,\ c=te^t,\ b=\sqrt{\pi/2}\,e^{-t}$，取 $a_\pm=(\sqrt{1-b^2},\pm b)$。则 $V=e^{-t},\ L=t,\ m=(\sqrt{1-b^2},0)$。两个点均距 $m$ 为 $b$，小于 $r_0=\sqrt{8/k}\,e^{-t}$，故全部保留。对称轴满足不动点，切向向量是 $\pm u,\ u=cb/\sqrt{1-b^2}\asymp t$。而
$$
 q=2e^{-t}\Phi(u)\longrightarrow0,\qquad E_\nu|X|^8=u^8\asymp t^8 .
$$
因此把式 (10) 误写成归一化八阶矩 $O(L^4)$ 会直接失败。原稿的 $M_8=q u^8$ 符合该界。这也说明保留全部索引与倾斜质量接近一没有等价关系。

同一结构还能检验式 (13) 中的一阶项。若 $x_i=\pm u$，则切向赢家给 $S=u|Y|-c^2d_i$。当 $u>0$，$d_i>0$，接近零的一段 $Y$ 上 $S<0$，故 $-f'(c)S/c<0$。原稿用积分后非负，未作逐点断言。

## 7. 下界达到和最坏预算

[第 584–637 行](https://github.com/fat-dinosaur/lunar-gs/blob/91deb3436059a5f51fc2d8d0db3ee4961216aef6/06_实验与结果/reviews/R197/main.tex#L584-L637) 固定 $c,L>0$，令 $N_n$ 为独立标准正态的最大值，$m_n=EN_n$。$N_n$ 在共同概率空间上几乎处处趋无穷，减第一项后非负递增，故 $m_n\to\infty$。取 $r_n=L/(c m_n)$，对充分大 $n$ 有 $r_n<1$。令
$$
 a_i=\sqrt{1-r_n^2}\,e_0+r_n e_i,\quad
 M_n=\sqrt{1-r_n^2}\,G_0+r_n N_n .
$$
$G_0$ 与 $N_n$ 独立。每个这样的有限族都满足 $c EM_n=L$。由最大值方差至多一，$M_n\to G_0+L/c$ 在二阶均值成立。极限分布在 $c$ 无原子，故尾比趋 $Q(c-L/c)/Q(c)$。另一方面
$$
 e^{L-c^2 r_n^2/2}\le J_n
 = e^{L-c^2 r_n^2/2} E e^{c r_n(N_n-m_n)}
 \le e^L .
$$
于是 $D_-(c,L)\ge[e^L-Q(c-L/c)/Q(c)]_+$。这一步是逐个 $c,L$ 对有限族取上确界。沿任何 $c\to\infty,\ L\to\infty,\ L=o(c)$ 都可逐项挑有限 $n$，使两个误差之和不超过 $e^L L^2/(c^2(1+L))$。既不需要固定 $n$，也没有证明上确界在某个有限族精确取得。

对 $0<L<c^2$，在 $[c-L/c,c]$ 积分正态风险率的两侧 Mills 界，得到
$$
 \log\frac{Q(c-L/c)}{Q(c)e^L}=-\frac{L^2}{2c^2}+\theta,\qquad
 0\le\theta\le-\log(1-L/c^2).
$$
沿上述增长窗，$\theta=O(L/c^2)=o(L^2/c^2)$ 且 $L^2/c^2\to0$。所以达到族的差为 $e^L L^2/(2c^2)$ 的 $1+o(1)$ 倍。若 $L$ 趋零，$\theta$ 不能这样舍弃，符号可反向，见 [SMALL](SMALL.md)。即便 $V\to0,L\to\infty$，也没有逐阵列等价。例如两向量距离 $\sqrt{2\pi/c}$ 时 $L=\sqrt c,\ J\le2$，负侧归一化比趋零。

取 $K\to\infty,\ K=o(c)$。$L\le K/2$ 用粗界贡献相对目标尺度 $O(e^{-K/2})$，$K/2<L\le K$ 用尖锐界，因 $K/c\to0$ 且 $L^{-1/7}\le(K/2)^{-1/7}$。正部相对目标尺度 $O(1/K)$。于是负部与绝对误差的上确界均等价于 $e^K K^2/(2c^2)$。代入 $K=2\log c-2\log\log c+s$，极限为 $2e^s$。若一般非负预算满足 $e^K K^2/c^2\to0$，则 $K=o(c)$，小于一的预算另用 $e^K K\le e$，两侧均趋零。反向沿有下界 $b>0$ 的子列择固定 $4e^s<b$，该窗口预算最终不大于原预算。由上确界随预算单调，原子列绝对误差下极限至少为 $2e^s$。无需 $K$ 本身单调。
