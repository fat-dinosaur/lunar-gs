# R102 · 统一轮廓与交替插值半径

记 $c_*=\sqrt{h/\pi}$，$p(x)=2hx e^{-hx^2}$，$f(x)=2e^{-hx^2}/x$，$x_n=n/\sqrt R$，$\pi_n=p(x_n)/\sqrt R$，$\psi_n=f(x_n)/\sqrt R$，$s_R=\sum_{n\le R}\pi_n=1+O_B(R^{-1})$。最后一式由半轴复合梯形公式和指数尾成立。采用 [工作证明](../../../01_基础知识/sampling_manuscript/transition.tex) 里的 $r_j,b_{j,n},c_j,a_{R,n},u_j$ 记法。下文 $O$ 常数可依赖固定带宽和指定整数阶数。

## 统一的端点展开

对任意正整数 $K,N$ 存在实奇多项式 $P_i$，$P_0(x)=2hc_* x$，使所有 $j,n\ge1$ 一致满足

$$
j q^j b_{j,n}
=e^{-hx^2}\sum_{i=0}^{K-1}j^{-i}P_i(x)
+O_{K,N}(j^{-K}(1+x)^{-N}),\qquad x=n/\sqrt j .
\tag{5}
$$

**证明。** 用工作证明的反射积分，振幅 $q^j\sin y\,\mathcal T_j((1-b^2+\cos y)/b^2)$ 在实轴是奇的 $2\pi$ 周期函数。除 $0$ 的小邻域外，振幅及任意固定阶导数指数小。具体地，在剩余紧弧上 $\left|\mathcal T_j\right|\le C e^{j(-\log q-c)}$ 对某 $c>0$ 成立，在稍宽弧仍成立。也可用复邻域证明导数界，因多项式的 Joukowski 公式 $\mathcal T_j(z)=(w^j+w^{-j})/2$、$w+w^{-1}=2z$ 给连续的增长率 $\log\max(|w|,|w^{-1}|)$，选固定小复邻域再用 Cauchy 估计即可。用偶光滑截断隔离 $0$ 后，余弧积分分部 $N$ 次，周期性消除端点，无需假定 $n=O(\sqrt j)$。

在主弧写
$\operatorname{arcosh}((1-b^2+\cos y)/b^2)+\log q=-y^2 H(y^2)$，$H(0)=1/(4h)$，缩小支撑使 $H\ge c>0$。衰减指数分支同上可略。令 $t=\sqrt j\,y$，$v=1/j$。去掉常数后的被积振幅为

$$
t\,\frac{\sin(\sqrt v\,t)}{\sqrt v\,t}\,\chi(vt^2)\exp[-t^2 H(vt^2)],
$$

其中 $\chi$ 在零附近为 1。将 $H$ 正值光滑延拓，外部可取常数。对 $v\in[0,1]$，任意固定 $v,t$ 混合导数均受某多项式乘 $e^{-ct^2}$ 控制，因 sinc 项为 $vt^2$ 的光滑函数且有截断。Taylor 积分余项在每个固定 Schwartz 半范数为 $O(v^K)$。各保留项是奇多项式乘 $e^{-t^2/(4h)}$，取正弦变换后给 (5)。首项由 $\pi^{-1}\int_0^\infty t e^{-t^2/(4h)}\sin(xt)dt=c_*p(x)$ 确定。

## 去奇性的权误差

延拓 $a_{R,n}=0$ 于 $n>R$。所有 $n\ge1$ 有

$$
|a_{R,n}-\psi_n|\le C R^{-3/2}(1+x_n)^{-3}.
\tag{6}
$$

虽然 $f$ 在零不可积，**误差**在全列绝对可和。先证明逐项恒等式 $\sum_{j\ge0}c_jb_{j,n}=2/n$。在 $0<\xi<\pi$，基准积分的几何级数仍有效，因为带外增长指数严格小于 $-\log q$，从而 $\sum c_jr_j(\xi)=\xi$。换序可由反射积分的绝对值界 $\|q^jr_j\|_{L^1[-\pi,\pi]}\le C/j$ 及 $q^{-j}c_j=O(j^{-1/2})$ 支持。锯齿函数的反射正弦系数恰为 $2/n$。

对尾部 $j\ge R$，用 (5) 的 $K=1,N=5$ 和 $c_j=q^j(c_*\sqrt j)^{-1}(1+O(j^{-1}))$，得

$$
c_jb_{j,n}=j^{-3/2}p(n/\sqrt j)+O(j^{-5/2}(1+n/\sqrt j)^{-5}).
$$

首项以 $j$ 为实变量的导数亦受同一余项控制。故从 $R$ 求和等于积分加不超过 $C(R+n^2)^{-3/2}$ 的误差，由 $j=n^2$ 处分段即见。首项积分为 $2(1-e^{-hn^2/R})/n$，从 $2/n$ 扣去给出 (6)。

## 商范数只有一个主方向

在实奇 $X_B$ 中按前 $R$ 个正样本的公共核取商，$S_R(d)$ 表示样本 $(-1)^{n-1}Rq^R d_n$ 对应的商元素，范数为所有插值者的最小实轴一致范数。由反射测试函数可任意指定样本，且有限范数闭球的样本像紧。令

$$
T_R=1/\|S_R(\mathbf1)\|,\qquad
t_R=\left(\sup_{\|d\|_\infty\le1}\|S_R(d)\|\right)^{-1}=\rho_R/(Rq^R).
$$

前者是纯交替数据的阈值，后者要求任意奇数据都可行。[指定样本定理](../../../01_基础知识/sampling_manuscript/transition.tex) 给两者均趋于 $T$。对坐标向量 $e_n$，任意固定 $N$ 都有

$$
\left\|S_R(e_n)-\frac{\pi_n}{s_R} S_R(\mathbf1)\right\|
\le C_N R^{-3/2}(1+x_n)^{-N}.
\tag{7}
$$

因此 $\|S_R(d)\|=|\sum\pi_n d_n|/(s_R T_R)+O(\|d\|_\infty/R)$。比这个结论更强的是

$$
0\le T_R-t_R=O_M(R^{-M})\qquad\text{对每个固定 }M>0.
\tag{8}
$$

**证明。** 以 $z_j(d)=(-1)^Ru_{R-j}/\sqrt R$ 表示最后到最初的已定动量，$1\le j\le R$。由 [反射修正函数](../../../01_基础知识/sampling_manuscript/precision.tex) 和 transition 的 $J_R$ 构造，任意实向量 $z$ 均对应一个商元素 $Q_R z$，满足

$$
S_R(d)=Q_R z(d),\qquad
\|Q_R z\|\le C\sum_{j=1}^R (1+j)^2 |z_j|.
\tag{9}
$$

对 $j\le R/2$，$k=R-j$，有
$z_j(e_n)=(-q)^j\sqrt R\,q^k b_{k,n}$。用 (5) 的首项，比较
$(R/k)p(\sqrt{R/k}\,x_n)$ 与 $p(x_n)$，其差为 $O_N((j/R)(1+x_n)^{-N})$。故写 $V_R=Q_R((c_*(-q)^j)_{j=1}^R)$ 时，

$$
\|S_R(e_n)-\pi_n V_R\|\le C_N R^{-3/2}(1+x_n)^{-N}.
\tag{10}
$$

这里 $j>R/2$ 的部分由 $\|r_k\|_{\mathcal A}\le C q^{-k}/\sqrt{k+1}$ 指数压低，足以覆盖 $n\le R$ 上的任意指定幂。求和得到 $\|S_R(\mathbf1)-s_R V_R\|\le C/R$，给出 (7)。

为证 (8)，取对偶单位泛函 $\varphi_R$ 使 $\sum_{n\le R}|\varphi_R S_R(e_n)|=1/t_R$，变号使 $\varphi_R V_R\ge0$。由 (10) 有 $\varphi_R V_R\to1/T>0$。给定任意 $M$，先取 $A$ 足够大使 $h A^2>M+3$。在 $x_n\le A\sqrt{\log R}$ 上，

$$
\|S_R(e_n)-\pi_n V_R\|=o(\pi_n)
\tag{11}
$$

一致成立。事实上 (5) 中取 $K>h A^2+2$，$j\le R/2$ 时 $x'=x_n\sqrt{R/k}$ 介于 $x_n$ 和 $\sqrt2 x_n$ 间，指数不增，每个 $P_i(x')/x_n$ 仅有至多固定对数幂增长。主项相对差至多 $C(1+x_n^2)j/R$，保留项中 $i\ge1$ 者至多 $C_K(1+\log R)^{C_K}/R$。余项相对误差用 $x_n\ge R^{-1/2}$ 可界为 $C R^{-K+1/2+hA^2}$。乘 $(1+j)^2 q^j$ 求和即得 (11)。故此范围 $\varphi_R S_R(e_n)\ge0$。剩余列的范数和是 $O_M(R^{-M})$，因为 (5) 的所有保留项受高斯尾控制，余项可用上述 $K$，超过 $R/2$ 的动量仍然指数小。因此

$$
1/t_R\le \varphi_R S_R(\mathbf1)+O_M(R^{-M})
\le 1/T_R+O_M(R^{-M}).
$$

结合 $t_R\le T_R$ 完成证明。此处并未证明两个有限窗半径严格相等。
