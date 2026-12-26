# 两种不同的最坏系数成本

固定 $0<B<\pi$，沿用 `3457b93` 的 $X_B$。给定实正弦多项式 $r(x)=\sum_{j=1}^R b_j\sin(jx)$，令
$$
A(r)=\sum_j|b_j|,\quad E(r)=\sup_{|x|\le B}|r(x)|,\quad
S_r(g)=\sum_j b_j\frac{g(j)-g(-j)}2,\quad H(r)=\|S_r\|_{X_B^*}.
$$
单频测试给 $E\le H$。在非零 r 上有
$$
\boxed{\displaystyle\sup_r\frac{A(r)}{E(r)}\asymp_B\frac{q^{-R}}{\sqrt R},\qquad
\sup_r\frac{A(r)}{H(r)}\asymp_B\frac{q^{-R}}{R}.}
$$
第一项是对此次标量稿 `sc:bandcost` 的加强。第二项的反射增益由 R088 提出，见 `001e9a1` 的 `UNIFORM.md`。下文用各个基坐标的有界测试函数合并两项证明，不需先解任意数据的插值。两种方法的平方根差异来自保留振荡积分的相消。

## 一　基的全周期成本

写 $b=\sin(B/2)$，$s=(\cos x-1+b^2)/b^2$，$W_k(s)=1+2\sum_{j=1}^kT_j(s)$。令 $r_j(x)=\sin x T_j(-s)$。在 $x=\pi-y$ 的固定小邻域，
$$
\psi(y)=\operatorname{arcosh}((1-b^2+\cos y)/b^2),\quad
\psi(0)=-\log q,\quad
\psi(0)-\psi(y)\asymp_B y^2,\quad |\psi'(y)|\le C_B y .
$$
故 $|r_j|\le C_B y q^{-j} e^{-c_B j y^2}$、$|r_j'|\le C_B(1+jy^2) q^{-j}e^{-c_B j y^2}$。另一端对称。剩余区间上 $|T_j'|$ 至多为 $j^2$ 乘严格小于 $1/q$ 的固定底数的 j 次幂，带外可用 $\sinh(jz)/\sinh z\le j e^{jz}$。所以二范数分别至多 $C_Bq^{-j}j^{-3/4}$ 和 $C_Bq^{-j}j^{-1/4}$（$j\ge1$）。Parseval 后用权 $1+n^2/j$ 得
$$
A(r_j)\le C j^{1/4}(\|r_j\|_2+j^{-1/2}\|r_j'\|_2)\le C_Bq^{-j}j^{-1/2}.
$$
含 $j=0$ 作前缀求和，故 $A(\sin x W_k(s))\le C_B q^{-k}/\sqrt{k+1}$。

## 二　两类坐标泛函

按次数展开 $r(x)=\sin x\sum_{k<R}d_k W_k(s)$。取
$$
\omega(\theta)=2\arcsin(b\sin(\theta/2)),\qquad d(\theta)=\sqrt{1-b^2\sin^2(\theta/2)}.
$$
由半整数正弦正交得
$$
d_k=\frac1{\pi b}\int_0^\pi r(\omega(\theta))
\frac{\sin((k+1/2)\theta)}{d(\theta)}\,d\theta.
$$
此式直接给 $|d_k|\le C_BE(r)$，结合第一节得到第一条上界。

现在把正弦换成
$$
Z_k(\theta)=\sin((k+1/2)\theta)-\sin((2R+3/2-k)\theta)
=2\cos((R+1)\theta)\sin((k-R-1/2)\theta).
$$
反射指标 $2R+1-k$ 超过 $R-1$，故积分不变。将 $r(\omega(\theta))$ 换为 $\sin(z\omega(\theta))$ 后记此积分为 $g_k(z)$，则 $d_k=S_r(g_k)$。有
$$
\|g_k\|_\infty\le C_B(R+1-k)/\sqrt R .
$$
直接核对相位即可。取 $N=R+1$，振幅 $\sin((k-R-1/2)\theta)/d(\theta)$ 在零端消失，导数模至多 $C_B(R+1-k)$。将振幅归一至导数模至多 1。$|z|<N/2$ 时相位 $z\omega\pm N\theta$ 的一阶导单调且模至少 $N/2$，分部积分给 $O_B(1/N)$。其余情况，$-\omega''=b(1-b^2)\sin(\theta/2)/(2d(\theta)^3)\ge c_B\theta$。每个二进片 $[u,2u]$ 的相位二阶导模至少 $c_B Nu$，一阶导模低于 $\sqrt{Nu}$ 的区间长至多 $C_B/\sqrt{Nu}$。其余段按单调一阶导分部积分。振幅模和片内变差各至多 $2u$，故片上总贡献 $O_B(\sqrt{u/N})$，求和即证。$g_k$ 本身由实频率正弦积分给出，属于 $X_B$。于是
$$
A(r)\le \frac{C_B H(r)}{\sqrt R}
\sum_{k<R}\frac{(R+1-k)q^{-k}}{\sqrt{k+1}}
\le C'_B H(r)q^{-R}/R .
$$

## 三　同一个检验多项式

设 $j=R-1\ge2$，取 $r(x)=\sin x[T_j(-s)-T_{j-2}(-s)]$。带内 $E(r)\le2$。在 $x=\pi-j^{-1/2}$ 处，两项之差由 $2\sinh((j-1)\psi)\sinh\psi$ 给出，故 $A(r)\ge|r(x)|\ge c_B q^{-j}j^{-1/2}$ 对充分大 j 成立。带内 $T_j-T_{j-2}$ 两端均零，导数至多 $4j$，由 $-2\sin((j-1)\theta)\sin\theta$ 对 $\cos\theta$ 求导可得。将 $ir$ 带外续零，逆变换一范数由 Plancherel 与权 $1+(x/j)^2$ 控制为 $O_B(\sqrt j)$。先缩带后让缩放因子趋于 1，与 `sc:filter` 作法相同，故 $H(r)\le C_B\sqrt j$。这完成两条匹配下界。有限个小 R 以 $r=\sin x$ 调整常数。

## 四　将规则误差吸收进目标值

令 $p_\epsilon$ 为 `sc:dual` 的任一最优规则，$p_0$ 为任一零噪声最优规则，$p_*$ 为 `sc:filter` 的零噪声比较多项式。$K_R=C_Bq^{-R}/R$ 取到第二条界成立。记 $\Delta=A(p_\epsilon-p_0)$、$D_0=D_R(0)$。有
$$
\Delta\le K_R(\mathcal R_B(p_\epsilon)+D_0)
\le K_R(2D_0+\epsilon\Delta).
$$
后一式由用 $p_0$ 与 $p_\epsilon$ 比较目标值得出。若 $0<\epsilon\le c_B Rq^R$，可使 $K_R\epsilon\le1/2$，故 $\Delta\le4K_R D_0=O_B(1/R)$。同理 $A(p_0-p_*)\le C_B/R$。最后
$$
 A(p_\epsilon)\le [D_R(\epsilon)-D_R(0)]/\epsilon\le A(p_0).
$$
因此整个区间内归一增量为 $A(p_*)+O_B(1/R)$，且任一最优规则都与 $p_*$ 相差至多 $O_B(1/R)$ 的绝对权和。此论证给充分范围，未断言 $Rq^R$ 是准确转折点，也未证明最优规则完全不变。
