# R102 · 临界切线、等号与插值半径的锐阶

固定 [PLAN](PLAN.md) 的 $0<B<\pi$，用 [SIDES](SIDES.md)、[PROFILES](PROFILES.md) 的记号。取
\[
 d_n=\frac{(-1)^{n-1}g(n)}{Rq^R},\quad
 m=\sum_{n=1}^R\pi_n d_n,\quad \sigma=m/T,\quad
 E_R(g)=q^{-R}(g'(0)-\mathcal L_{P_R}(g)).
\]
令 $g$ 为实奇带限单位球函数，$\|d\|_\infty\le M$，以下上界常数仅依赖 $B,M$。本页第一部分独立于下界构造，第二部分用 R103 在提交 8207355 的 [GLOBAL](../R103/GLOBAL.md) 与 [RADIUS](../R103/RADIUS.md)。

## 有限载波的两个圆周测试

**定理。** 对以上全部输入有
\[
 |\sigma|\le1+O(R^{-1/3}),\qquad
 E_R(g)\le C(2-2q\sigma)+O(R^{-2/3}).
 \tag{17}
\]
特别地，交替半径 $T_R\le T+O_B(R^{-1/3})$，并且在 $0\le x\le M$ 上
\[
 G_R(x)\le G(T)+G'(T)(x-T)+O(R^{-2/3}).
 \tag{18}
\]

**证明。** 用 [HARMONICS 的分布、均值及外函数记号](HARMONICS.md)，$z=e^{i\theta}, w=B_q(z)=(z+q)/(1+qz)$，
$P=d\arg w/d\theta=(1-q^2)/|1+qz|^2$。先把有限载波的负阶系数理想化，记
\[
 A(z)=\sum_{j\ge0}\frac{(-1)^Ru_{R+j}}{\sqrt R}z^j
       -\frac{q c_*m}{z+q},\qquad L(w)=\frac{w A(z)}{O(z)} .
\]
$L$ 在开盘解析。由 [transition 的极点恒等式](../../../01_基础知识/sampling_manuscript/transition.tex) 和 $c_j$ 的定量展开，
\[
 L(0)=-\sigma,\qquad
 E_R(g)=C\{L'(0)+2(1-q)\sigma\}+O(R^{-1}).
 \tag{19}
\]
确实，将 $q^{-R}c_{R+j}\sqrt R$ 换成 $q^j/c_*$ 的误差至多 $C_B q^j(1+j)/R$，可对矩绝对求和。这里不假设 $L$ 是 Schur 函数。

用
\[
 J_e(z)=\left((1-e/2)\frac{1-z}{1-(1-e)z}\right)^6,\quad
 \delta=R^{-1/3},\quad \eta=R^{-2/3}
\]
正则化，$|J_e|\le1$ 于闭盘，$J_e=1+O(e)$ 在固定内紧集连同任意固定阶导数成立。取
\[
 \Phi_0=P\frac{w}{O(z)}J_\delta(z)J_\eta(-z),\qquad
 \Phi_1=P\frac{w}{O(z)}(w+w^{-1}-2)J_\eta(z)J_\eta(-z).
\]
用 $D_0=J_\delta(z)J_\eta(-z)$、$D_1=J_\eta(z)J_\eta(-z)$ 表示两个解析修正，在 $w$ 坐标求导。于是
\[
 [\Phi_0 A]=(D_0L)(0),\qquad
 [\Phi_1 A]=(D_1L)'(0)-2(D_1L)(0).
 \tag{20}
\]
严格解释是先在 $A$ 的非负幂加径向因子 $r^j$，$r<1$。换圆周变量后用 Cauchy 公式，因 $D_i/O$ 在闭盘连续。再令 $r\uparrow1$，内点值与导数收敛，左侧按 Fourier 系数配对收敛。

现将 $A$ 换为 $A_R$。对 $1\le j\le R$ 的负阶系数，总绝对误差为 $O(1/R)$。这直接由 [PROFILES (5)、(10) 的证明](PROFILES.md) 给出，即对 $j\le R/2$ 单项误差 $\le C(1+j)q^j/R$，后半指数小。测试系数以积分界控制，$\|\Phi_0\|_1=O(\delta^{-1/2})$、$\|\Phi_1\|_1=O(1)$。对 $j>R$ 的反射项不能照用低阶矩界。这里
\[
 \|\Phi_i^{(4)}\|_1
 \le C(\delta^{-9/2}+\eta^{-5/2}),\qquad i=0,1.
\]
零端两种振幅在 $\theta\asymp u$ 上分别至多 $C u^{-3/2}\min(1,(u/\delta)^6)$、$C u^{1/2}\min(1,(u/\eta)^6)$，末端均至多 $C u^{1/2}\min(1,(u/\eta)^6)$。每阶导数只多 $C_j u^{-1}$ 的因子，逐片求和即得上述界。故反射余项总计
\[
 \le C(\delta^{-9/2}+\eta^{-5/2})
       \sum_{j>R}j^{-4}\sqrt{1+j/R}=O(R^{-4/3}).
\]
这也确保在 (20) 及分片求和中可以用经典积分或分布配对取极限。

按非负光滑单位分解逐片应用 [HARMONICS (13)](HARMONICS.md)。振幅由上段给出，缩放后的相位各正阶导数一致有界，因为 $1-z,1-(1-e)z$ 在零端片的模分别与 $u,e+u$ 同阶，末端同理。主项累加至多 $[P]=1$ 和 $[P(2-w-w^{-1})]=2$。在零端，$\lambda=Ru^3$，$D$ 分别至多
\[
 C u\min(1,(u/\delta)^6),\qquad C u^3\min(1,(u/\eta)^6).
\]
$\lambda\ge K$ 片的 $D/\lambda$ 总和分别为 $O(R^{-1/3})$、$O(\log R/R)$。$\lambda<K$ 片以 $D/\sqrt\lambda$ 求和，分别为 $O(R^{-1/3})$、$O(1/R)$。末端 $D\le C u,\lambda=Ru$，同理总余项为 $O(\log R/R)$。内段为 $O(1/R)$。结合 (20) 和替换误差，$L(0),L'(0)$ 由 (19) 及残差界一致有界，故
\[
 |L(0)|\le1+O(R^{-1/3}),\qquad
 L'(0)-2L(0)\le2+O(R^{-2/3}).
\]
代回即得 (17)。这里 $w+w^{-1}-2$ 在转折端二次消失，使切线误差比插值半径的误差更小。

取 $d=T_R\mathbf1$ 得半径上界，因 $T_R\to T$、$s_R=\sum\pi_n=1+O(1/R)$。为证 (18)，设 $|d_n|\le x$，记 $l_n=x-d_n\ge0$，$a_n=a_{R,n}$，$k=2Cq/T$。由 (17) 得
\[
 q^{-R}g'(0)-RxA_R
 \le C(2-2qx/T)+\sum_n(k\pi_n-Ra_n)l_n+O(R^{-2/3}).
\]
在 $h n^2/R\le2\log R$，$k\pi_n\le 2k\log R\,\psi_n$，所以正部的和至多 $2k\log R\sum|a_n-\psi_n|=O(\log R/R)$，用 [PROFILES (6)](PROFILES.md)。其余部分只用 $k\pi_n$ 的高斯尾即得 $O(R^{-2})$。取上确界给 (18)。

## 正向见证与等号最优斜率

设
\[
 a=\frac{h^{1/3}}{25},\quad c_0=Ta,\quad
 \Lambda(x)=G(T)+G'(T)(x-T)=C(2-2qx/T).
\]
结合 R103 的构造有
\[
 T+c_0R^{-1/3}-O_B(R^{-1/2})\le t_R\le T_R
 \le T+O_B(R^{-1/3}).
 \tag{21}
\]
因此两种半径超过极限的量均为 $\Theta_B(R^{-1/3})$。尚未确定最优常数或其极限存在性。

完整利用见证还得到一个右侧点
\[
 x_*=T+c_0R^{-1/3}-K_B R^{-1/2},\qquad
 G_R(x_*)\ge\Lambda(x_*)-O_B(R^{-1/2})
 \tag{22}
\]
其中 $K_B$ 是充分大的固定常数。为核对斜率，R103 [GLOBAL 式 (1)](../R103/GLOBAL.md) 的 $M_R^{\rm fil}$ 在 $w=0$ 的固定小复邻域内有
\[
 M_R^{\rm fil}(z(w))
 =1+a R^{-1/3}\frac{1+w}{1-w}+O_B(R^{-1/2}).
\]
确实 $(1-z)/(1+z)=h^{-1}(1-w)/(1+w)$，$H(s)=1+1/(25s)+O(s^{-2})$，末端正则化仅有 $O_B(R^{-1/2})$ 效应。Cauchy 估计给同阶导数误差。取 $d=x_*\mathbf1$，按 [RADIUS 式 (4)–(5)](../R103/RADIUS.md) 缩放见证，倍数为 $s_R x_*/(T M_R^{\rm fil}(-q))=1+O_B(R^{-1/2})$，再加范数 $O_B(1/R)$ 的补矩项，取 $K_B$ 足够大即满足实轴单位界。未缩放见证的 $L=-M_R^{\rm fil}$（按构造的 Laurent 级数），有 $L'(0)=-2aR^{-1/3}+O_B(R^{-1/2})$。式 (19) 的残差计算仍成立，因构造的非负系数一致有界，多出的反射矩为 $O_B(q^{2R+j})$。补矩项的 $E_R$ 为 $O_B(1/R)$。故最终残差为 $C(2-2qx_*/T)+O_B(R^{-1/2})$。样本正好全饱和，证明 (22)。

**结论。** 对任意 $x_R\to T$，若
\[
 \sqrt R\bigl(T+c_0R^{-1/3}-x_R\bigr)\longrightarrow+\infty,
 \tag{23}
\]
则对每种最优规则都有
\[
 \begin{split}
 G_R(x_R)&\to 2C(1-q),\\
 I_R(x_R)&=\log R+\kappa_B+\frac{1}{2R}+o(R^{-1}),\\
 R(N_R(x_R Rq^R)-A_R)&\to G'(T)=-\frac{2q^2}{1-q^2}.
 \end{split}
 \tag{24}
\]
这包括恒取 $T$、任意左趋近，以及 $\limsup R^{1/3}(x_R-T)<c_0$。在等号处把 $A_R$ 也展开，最优权和的 $1/R$ 系数为 $(1-2h+3h^2)/(4h)-2q^2/(1-q^2)=(-1+2h+h^2)/(4h)$。

事实上 (21) 保证全部样本可行，故由 [SIDES (4)、(2)](SIDES.md) 得前两式。第三式的上侧由同页 (1) 给出，下侧对每个最优超梯度取右割线，由 (18)、(22) 得
\[
 W_R(x_R)\ge \frac{G_R(x_*)-G_R(x_R)}{x_*-x_R}
 \ge G'(T)-\frac{O_B(R^{-1/2})}{x_*-x_R}.
\]
这里需要带残差的见证。单有 (21) 只能推出 (24) 的前两行，不能据此交换极限和求导。

## 最优规则的整列形式

令 $\beta_n=(-1)^{n-1}[p_{\epsilon}]_n$，$a_n=a_{R,n}$，$v=R(\beta-a)$，$K_R$ 为该规则残差范数除以 $q^R$。对任意最优规则有
\[
 G_R(x)=K_R+xW_R(x),\quad
 \left\|v-\frac{v\cdot\mathbf1}{s_R}\pi\right\|_1
 \le C_B(K_R+1)/R,\qquad |v\cdot\mathbf1|\le C_B(K_R+1).
 \tag{25}
\]
最后两式对任意规则都成立。对任意 $d$，取最小范数插值，两个残差之差给 $|v\cdot d|\le(K_R+C_B)\|S_R(d)\|$。先令 $d=\mathbf1$，再令 $d=w-(\pi\cdot w)\mathbf1/s_R$，$\|w\|_\infty\le1$，由 [PROFILES (7)](PROFILES.md) 得 (25)。

在 (23) 下 $K_R\to G(T)-TG'(T)=2C$，故 $v$ 距离某个有界倍数 $\alpha_R\pi$ 为 $O_B(1/R)$。用 (18) 证明中的正部估计，把 $k$ 换成 $|\alpha_R|$，得 $\sum(-Ra_n-v_n)_+=O_B(\log R/R)$。由 $W_R=v\cdot\mathbf1+2\sum(-Ra_n-v_n)_+$ 可知
\[
 \left\|R(\beta-a)+\frac{2q^2}{1-q^2}\pi\right\|_1\to0 .
\]
这给出全列的符号化误差，未假设最优规则唯一。
