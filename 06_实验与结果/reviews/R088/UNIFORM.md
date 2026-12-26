# R088 · 单列交替噪声的稳定范围至少到 $Rq^R$

[登记](PLAN.md) 38206f0。取 [英文标量稿](../../../01_基础知识/sampling_manuscript/scalar.tex) 的模型。$0<B<\pi$ 固定，$q=\tan^2(B/4)$，$h=\cos(B/2)$，$R\ge1$。$X_B$ 为实轴有界实函数、分布谱支撑在 $[-B,B]$ 的空间，范数为全域上确界。$D_R(\epsilon)$ 是 $X_B$ 单位球中心导数恢复的全局最小最大误差，整数窗 $[-R,R]$，每样本误差模至多 $\epsilon$。对数用自然底。

**定理。** 存在仅依赖 B 的正常数 $c_B,C_B$，使
$$
\left|\frac{D_R(\epsilon)-D_R(0)}{\epsilon}
       -\log R-\kappa_B\right|\le C_B/R,\qquad
0<\epsilon\le c_B Rq^R,\qquad
\kappa_B=\gamma_E-\log h .
\tag{1}
$$
这里的零噪值按原值扣除，无须知道它的极限。特别地，任意固定 $\tau>0$ 的 $\tau\sqrt R q^R$ 都处在此精度的稳定区。对单列问题，旧的充分范围不能解读为加法常数开始下降的阈值。此处没有断言同一有限 R 的最优权在整个区间完全不变。

## 一　无需测度假设的系数估计

若 $p=\sum_{n=1}^R b_n\sin(nx)$，记
$$
\|p\|_{\mathcal A}=\sum|b_n|,\qquad
S_p(g)=\sum_{n=1}^R b_n[g(n)-g(-n)]/2.
$$
则
$$
\boxed{\quad
\sup_{p\ne0}\frac{\|p\|_{\mathcal A}}{\|S_p\|_{X_B^*}}
\asymp_B q^{-R}/R .
\quad}
\tag{2}
$$
分母为样本泛函在限幅函数球上的范数。若只对单频测试取带内一致范数，不能得到同样的幂次。

取任意 $|v_n|\le1$，欲使奇函数 $J(n)=v_n$，$1\le n\le R$。写
$$
b=\sin(B/2),\quad s=(\cos x-1+b^2)/b^2=\cos\theta,\quad
d(\theta)=\sqrt{1-b^2\sin^2(\theta/2)},\quad
\omega(\theta)=2\arcsin(b\sin(\theta/2)).
$$
定义 $W_j(s)=1+2\sum_{l=1}^j T_l(s)$，$T_l$ 为第一类切比雪夫多项式。令 $\mathcal V(\sin(nx))=v_n$，$\beta_j=\mathcal V(\sin x\,W_j(s))$，$0\le j<R$。有
$$
|\beta_j|\le C_B q^{-j}/\sqrt{j+1}.
\tag{3}
$$
这是 [R076 第 1 节](../R076/INCREMENT.md) 的同一系数界。再给一个独立的范数证明。令 $r_j(x)=\sin x\,T_j(-s)$。在 $y=\pi-x$ 的固定小段内，$g(y)=\operatorname{arcosh}((1-b^2+\cos y)/b^2)$ 满足 $g(0)=-\log q$，$g(0)-g(y)\ge c_B y^2$，$|g'|\le C_B y$。所以
$$
|r_j|\le C_B y q^{-j}e^{-c_B jy^2},\qquad
|r'_j|\le C_B(1+jy^2)q^{-j}e^{-c_B jy^2}.
$$
其他区域除对称端点外，可将固定多项式因子乘以严格较小的指数率，因带内 $|T_j'|\le j^2$，带外 $|T_j'(\cosh g)|\le j^2 e^{jg}$。所以 $j\ge1$ 时二范数至多 $C_Bq^{-j}j^{-3/4}$，导数二范数至多 $C_Bq^{-j}j^{-1/4}$。Parseval 配合权 $1+k^2/j$ 得 $\|r_j\|_{\mathcal A}\le C_B q^{-j}j^{-1/2}$。前缀求和只损常数，得 (3)。

取 $N=R+1$，
$$
\begin{aligned}
 Z_j(\theta)&=\sin((j+1/2)\theta)-\sin((2R+3/2-j)\theta)\\
 &=2\cos(N\theta)\sin((j-R-1/2)\theta),\\
 J(z)&=\frac1{\pi b}\int_0^\pi
 \sin(z\omega(\theta))
 \frac{\sum_{j<R}\beta_j Z_j(\theta)}{d(\theta)}\,d\theta .
\end{aligned}
\tag{4}
$$
$\sin x\,W_k(s)=2b\,d(\theta)\sin((k+1/2)\theta)$ 在 $x=\omega(\theta)$ 成立。与 (4) 的密度配对，用半整数正交性得 $\beta_k$。反射指标 $2R+1-j$ 全超出给定范围。由于这些函数按次数三角可逆，$J(n)=v_n$ 精确成立。其正弦谱测度变差至多 $C_B q^{-R}/\sqrt R$。

**关键是进一步控制 J 的全域模。** 若 $a(0)=0$，则
$$
\sup_{z\in\mathbb R}
\left|\int_0^\pi a(\theta)\cos(N\theta)e^{iz\omega(\theta)}\,d\theta\right|
\le C_B N^{-1/2}\|a'\|_\infty .
\tag{5}
$$
展开成两个相位。$|z|<N/2$ 时一阶导单调且模至少 $N/2$，分部积分足够。其余情形在二进片 $[u,2u]\subset(0,\pi]$ 上，
$$
-\omega''(\theta)=\frac{b h^2\sin(\theta/2)}{2d(\theta)^3}\ge c_B u .
$$
一阶相位导模小于 $\sqrt{Nu}$ 的区间长至多 $C_B/\sqrt{Nu}$，其余部分按单调一阶导分部积分。振幅上确界及片内变差均至多 $2u\|a'\|_\infty$，故该片贡献至多 $C_B\sqrt{u/N}\|a'\|_\infty$，求和得 (5)。

对 (4) 的每项取 $a=\sin((j-R-1/2)\theta)/d(\theta)$，导数至多 $C_B(R+1-j)$。因此
$$
\|J\|_\infty\le\frac{C_B}{\sqrt R}\sum_{j<R}(R+1-j)|\beta_j|
\le C_B q^{-R}/R .
\tag{6}
$$
[R076](../R076/INCREMENT.md) 中的同型相位增益用来处理双帧反演的偶密度。这里单列没有 $1/\sin(tx)$ 的奇点，故可对奇密度使用它。取 $v_n=\operatorname{sgn}b_n$，由 $S_p(J)=\|p\|_{\mathcal A}$ 得 (2) 上侧。

**量级不能再降。** 取 $j=R-1\ge2$，
$$
p(x)=\sin x\,[T_j(-s)-T_{j-2}(-s)] .
$$
在 $x=\pi-1/\sqrt j$ 处，双曲余弦表示给 $|p(x)|\ge c_B q^{-j}/\sqrt j$ 对充分大 j 成立，故 $\|p\|_{\mathcal A}$ 至少同阶。带内差分基在端点消失，其全带模至多 2，按 s 求导模至多 $4j$，由 $T_j(\cos\phi)-T_{j-2}(\cos\phi)=-2\sin((j-1)\phi)\sin\phi$ 可验。将 $ip$ 带外续零，Plancherel 及权 $1+(x/j)^2$ 给逆变换一范数 $O_B(\sqrt j)$。对闭谱先用 $g(\lambda x)$，再令 $\lambda\uparrow1$，因此 $\|S_p\|\le C_B\sqrt j$。有限小 R 调整常数。由此任意奇样本的统一插值代价阶数已经精确。

## 二　转成恢复半径

取普通临界微分器 $P_R=\sin x\sum_{j<R}c_j T_j(-s)$，由 [E023-N 定理稿](../../../01_基础知识/bandlimited_noise/THEOREM.md) 及 [R073](../R073/README.md) 得
$$
 A_R=\|P_R\|_{\mathcal A}=\log R+\kappa_B+O_B(1/R),\qquad
 \sup_{[-B,B]}|x-P_R(x)|\le C_B q^R/\sqrt R .
$$
将上节 J 乘 $\epsilon$，则物面范数至多 $\eta=C_B\epsilon q^{-R}/R$。由于其正弦谱测度变差至多 $C_B\epsilon q^{-R}/\sqrt R$，
$$
 J_\epsilon'(0)=S_{P_R}(J_\epsilon)+O_B(\epsilon/R).
$$
对全部目标取上确界，第一项恰为 $\epsilon A_R$。当 $\eta\le1$，从任一可行奇函数减去对应插值再除以 $1+\eta$，或将任一无噪可行奇函数乘 $1-\eta$ 后加插值，得到
$$
|D_R(\epsilon)-D_R(0)-\epsilon A_R|\le
\eta D_R(0)+C_B\epsilon/R .
$$
标量稿的 $D_R(0)\le C_B q^R$ 完成 (1)。证明不需要 d057fde 的无噪极限。

等价地，对无噪最优微分器 $p_0$，有 $\|p_0-P_R\|_{\mathcal A}\le C_B/R$。这是因为 $P_R$ 的有界函数算子残差为 $O_B(q^R)$，见 [R073 的端点分片](../R073/README.md)，故 $\|S_{p_0-P_R}\|\le C_B q^R$，用 (2) 即可。对 $\epsilon$ 下的任一最优微分器 $p_\epsilon$，记其无噪残差为 $e_\epsilon$，则
$$
 e_\epsilon\le D_R(0)+\epsilon \|p_\epsilon-p_0\|_{\mathcal A}
 \le D_R(0)+C_B\epsilon q^{-R}R^{-1}(e_\epsilon+D_R(0)).
$$
取 $\epsilon\le c_B Rq^R$ 且 $c_B$ 足够小，即得 $e_\epsilon=O_B(q^R)$，再用 (2) 得最优权本身至多改变 $O_B(1/R)$。
