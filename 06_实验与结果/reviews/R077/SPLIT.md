# R077　临界数据的双向提升与加法分离

[预登记](PLAN.md) · [所审定理](../../../01_基础知识/bandlimited_noise/THEOREM.md) · [R066](../R066/README.md)

沿用所审定理记号。$0<B<\pi$，$0<t\le1/2$，$q=\tan^2(B/4)$，$L=\sin^2(B/2)$，$h=\cos(B/2)$，$\epsilon=q^R$。一切带内乘子按 $e^{ix\xi}$ 合成。以下先独立证明
$$
\boxed{\quad M_R(\epsilon)=M_R(0)+\epsilon\bigl(\log R+\kappa_B+C(t)+O_{B,t}(R^{-1/2})\bigr),\quad
C(t)=\frac{\pi}{\sin(\pi t)}+\frac1\pi\int_0^\pi x\cot(tx)\,dx .\quad} \tag{1}
$$
其中 $\kappa_B$ 是所审定理第 3 节的微分器常数。等式保留**原始双世界无噪极值**，未把它并入误差。单凭 R066 的正下界就能排除 $\kappa_B+C(t)$ 是全部常数的可能。

## 1　任意临界观测差可由小物面产生

给定两条实数据 $d_n,e_n$，$|n|\le R$，模均不超过 $2\epsilon$。构造实的带限物面**增量** $u_1,u_2$（允许有符号），卷积后为 $F,G$，恰有
$$
 (F-G)(n)=d_n,\quad F(n+t)-G(n-t)=e_n,\qquad
 \max_i\|u_i\|_\infty\le C_B/(t\sqrt R).
$$
此为右逆，构造本身无需预先知道两条数据可行。设 $b=\sqrt L$，
$$
 \omega(\theta)=2\arcsin(b\sin(\theta/2)),\quad
 s=(\cos\omega-1+L)/L=\cos\theta,\quad 0\le\theta\le\pi.
$$
对任一条数据 $a$ 定义实线性泛函 $\ell_a$，令 $\cos(n\omega)$ 对应 $(a_n+a_{-n})/2$，$\sin(n\omega)$ 对应 $(a_n-a_{-n})/2$。取
$$
 A_k=\ell_a(T_k(s))\quad (0\le k\le R),\qquad
 B_k=\ell_a(\sin\omega\,T_k(s))\quad (0\le k<R).
$$
每项绝对值至多 $C_B\epsilon q^{-k}$。具体地，把 $\omega$ 换为 $\pi-y$ 后，$-s=(\cos y+1-L)/L$，按 $\cos y$ 作有限 Taylor 展开，各次导数均是非负余弦组合，故 $T_k(-s)$ 的余弦绝对权和为 $T_k(2/L-1)\le q^{-k}$。乘正弦不增加正弦绝对权和。这里刻意不需要更精细的 $k^{-1/2}$。

令 $m=R+1$，$p=m-k\ge1$，取
$$
 V_k(\theta)=\cos(k\theta)-\sum_{j=0}^2 l_j(-p)\cos((m+j)\theta),
$$
$l_j$ 是节点 $0,1,2$ 的二次 Lagrange 基。减项只含窗外模态。复形式 $V_k=\Re[e^{im\theta}v_p(\theta)]$ 中
$v_p=e^{-ip\theta}-\sum l_j(-p)e^{ij\theta}$ 在零处连同前两阶导数为零，由 Taylor 余项 $v_p/\theta^3$ 在闭段的 $C^1$ 范数至多 $C(1+p)^4$。

以 $r_k=(2-\mathbf1_{k=0})/\pi$ 记余弦归一化。定义
$$
 Z_a(\theta)=\sum_{k=0}^R r_k A_k V_k(\theta)
 -i\sum_{k=0}^{R-1} r_k B_k V_k(\theta)/\sin\omega,\qquad
 X_a(x)=\Re\int_0^\pi Z_a(\theta)e^{ix\omega}d\theta .
$$
由余弦正交、$\sin(n\omega)/\sin\omega$ 为 $s$ 的 $n-1$ 次多项式可知 $X_a(n)=a_n$。$Z_a$ 为 $e^{\pm im\theta}$ 乘 $\theta^2$ 和一致有界 $C^1$ 振幅的两项之和，因为 $\sum_{p\ge1}(1+p)^4 q^{p-1}<\infty$。因此各自谱总变差为 $O_B(1)$，它们并不需要趋零。

令 $H(\omega)=e^{-9\omega^2/32}\operatorname{sinc}(\omega/2)$。将
$$
 Z_1=\frac{Z_e-e^{-it\omega}Z_d}{2i\sin(t\omega)H(\omega)},\qquad
 Z_2= Z_1-Z_d/H(\omega)
$$
按同一实部积分合成 $u_1,u_2$。其差场恰为 $X_d,X_e$。零端的除法只损失一阶，$tZ_i$ 的复振幅均为 $\theta$ 乘一致有界的 $C^1$ 函数。

最后，任意这类振幅 $a(\theta)$ 对相位 $x\omega\pm m\theta$ 的积分均为 $O_B(m^{-1/2})$，对全实轴 $x$ 一致。若 $|x|\le m/2$，单调相位导数模至少 $m/2$，分部积分即可。否则相位二阶导数模至少 $c_Bm\theta$。在一阶导数模 $\le\sqrt m$ 处用 $|a|\le C\theta$ 换元到一阶导数，余段按单调一阶导数分部积分。得所需全局物面小量。这里用到的是物面振荡抵消，单看其频谱总变差无法得到结论。

## 2　提升所产生的导数

对上述提升有
$$
 \widehat{F'}=(i\omega/2+d(\omega))\widehat X_d+
 e(\omega)\widehat X_e,\qquad
 d(x)=-x\cot(tx)/2,\quad e(x)=x/(2\sin(tx)).
$$
下文用 $d(x),e(x)$ 表示乘子，$d_n,e_n$ 表示观测差数据。令 $P_R$ 为所审定理第 2 节的正弦多项式。$d,e$ 的偶 Chebyshev 展开按 $T_k(s)$ 保留 $k\le R$，记为 $d_R,e_R$。得到实数据泛函
$$
 \mathcal L_R(d_n,e_n)=
 \left[(iP_R/2+d_R)X_d+e_R X_e\right]\!(0),
$$
方括号内按乘子作用于场。右边只用窗内数据。

两个偶乘子扣掉常数 $\mp1/(2t)$ 后，Chebyshev 系数是 $O_B(tq^k/(k+1)^{3/2})$。简证如下。扣常数除 $t$ 后在复带 $|\Re x|\le\pi+\eta$ 及固定有界虚部内一致解析。以 $s=(z+z^{-1})/2$ 回代，外分支点 $z=-1/q$。在 $\cos x=1$ 处偶性消除分支，在 $\cos x=-1$ 处割线两侧的差为 $O_B(\sqrt{|1+qz|})$。把 Laurent 系数积分移至略大的外圈，割线两侧贡献至多常数乘 $q^k\int_0^\delta y^{1/2}(1+y)^{-k-1}dy$，给出所述界。可与 [R066 的轮廓论证](../R066/UPPER.md) 对照。于是带内一致误差 $O_B(t q^R/R^{3/2})$，全周期离散系数的 $\ell^1$ 误差 $O_B(t/\sqrt R)$，后一项用 $T_k(s)$ 的绝对权和界及解析延拓至 $|x|<\pi$，端点由绝对收敛补齐。

$P_R$ 的带内误差为 $O_B(q^R/\sqrt R)$。两提升差场的谱总变差有界，故
$$
 F'(0)=\mathcal L_R(d_n,e_n)+O_B(\epsilon/\sqrt R). \tag{2}
$$
这里把频率上一致误差用于**自行构造的提升**，没有用于未知有界场。

## 3　完整两帧权和

写 $P_R(x)=\sum_{n=1}^R a_n\sin(nx)$。令 $\widehat d[n],\widehat e[n]$ 为 $d,e$ 在 $[-\pi,\pi]$ 上的复 Fourier 系数。由上节可以把 $d_R,e_R$ 的全部权和按 $O_B(t/\sqrt R)$ 代价换成原周期函数的权和。对应第二帧的总权为
$$
 \sum_n|\widehat e[n]|=e(\pi)=\pi/(2\sin\pi t).
$$
理由是 $e$ 对 $x^2$ 的幂级数系数非负（例如由 $\sin$ 的乘积展开），而 $x^2$ 的周期系数平移 $\pi$ 后全非负，各次幂由卷积保正。收敛由 $t\pi\le\pi/2$ 保证。第一帧中心权为 $\widehat d[0]<0$，中心外正负 n 的绝对权之和为
$$
 |\widehat d[n]+a_n/4|+|\widehat d[n]-a_n/4|
 =2\max\{|\widehat d[n]|, |a_n|/4\}.
$$
$d$ 在 $[0,\pi]$ 上递增且总变化 $1/(2t)-(\pi/2)\cot(\pi t)\le1$。最后一个界由 $1/y-\cot y$ 递增得到。分部积分给出 $|\widehat d[n]|\le1/(\pi n)$，两次分部给出 $O(t/n^2)$。

对所有 $n\ge1$，补零后 $|a_n-2(-1)^{n-1}/n|\le C_B/\sqrt R$。事实上 $x$ 的锯齿周期延拓正弦系数为 $2(-1)^{n-1}/n$。在 $[0,\pi]$ 上，$P_R$ 的 $L^1$ 误差由所审定理第 2 节的系数界与
$$
 \int_0^\pi\sin x\,|T_k(-s)|\,dx
 =L\int_{-1}^{2/L-1}|T_k(z)|\,dz\le C_B q^{-k}/(k+1)
$$
求和得出。区间外延部分令 $z=\cosh u$ 即见此界。级数在 $x<\pi$ 恢复 $x$，由解析延拓和上述可和界得 $L^1$ 结论。因此对于 $1\le n\le c_B\sqrt R$，$|a_n|/4\ge|\widehat d[n]|$。剩余各 n 的额外贡献总和至多 $O_B(t/\sqrt R)$。

令 $\|\mathcal L_R\|_1$ 表示两帧全部冲激权绝对值之和。用所审定理第 3 节的 $A_R=\sum |a_n|$ 得
$$
 2\|\mathcal L_R\|_1=A_R-2\widehat d[0]+2 e(\pi)+O_B(t/\sqrt R)
 =\log R+\kappa_B+C(t)+O_B(R^{-1/2}).
$$
一个达到相同精度的显式数据为
$$
 d_0=-2\epsilon,\qquad d_n=2\epsilon\,\operatorname{sign}(n)(-1)^{|n|-1}\ (n\ne0),
 \qquad e_n=2\epsilon(-1)^n .
$$
第一帧的非中心偶项完全抵消，第二帧在 $\pi$ 取值。只实现 $E=D$ 的噪声例漏掉了两个独立的中心及偶权贡献。例如 $C(1/2)=\pi+2\log 2$。

## 4　同时可达和反向消噪

取 $\rho_R=C_B/(t\sqrt R)$ 为第 1 节的物面增量上界。先假设 $2\rho_R\le1$。取一对使第一世界原点导数为正的无噪极值场（或任意逼近序列），各自围绕半亮收缩 $1-2\rho_R$，再加上上述数据的提升。两物面始终在 $[0,1]$，两组差精确等于预定数据，逐点取两世界读数中点即构成同一双帧观测。由 (2)
$$
 M_R(\epsilon)\ge (1-2\rho_R)M_R(0)
 +2\epsilon\|\mathcal L_R\|_1-O_B(\epsilon/\sqrt R).
$$
反过来，任一带噪世界对减去其真实差数据的提升后，全部采样差归零，物面落在 $[-\rho_R,1+\rho_R]$。围绕半亮除以 $1+2\rho_R$ 即无噪合规。故
$$
 M_R(\epsilon)\le (1+2\rho_R)M_R(0)
 +2\epsilon\|\mathcal L_R\|_1+O_B(\epsilon/\sqrt R).
$$
[R066](../R066/README.md) 给出 $M_R(0)\asymp_B q^R$，遂得 (1)。在 $B$ 远离 0 和 $\pi$、$t$ 远离零的紧参数区间上一致。若保留参数依赖，这一分离公式的归一化误差为 $O_B(1/(t\sqrt R))$，下界叠加需 $2\rho_R\le1$。更小步长时，改选差数据可推到 $\log(1/t)=o(R)$，其必要性与充分性见 [STEP](STEP.md)。
