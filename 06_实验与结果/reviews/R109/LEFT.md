# R109　补一个左侧见证以控制最优权和的双侧速度

这里用 [TANGENT 第 7 节](TANGENT.md) 的精化上界及 R103 GLOBAL 的**分段证明**，后者和 [RANGE 第 4 节](RANGE.md) 一样需要固定转折紧段上的严格余量。不是单由已知范数的一次推论。

令 $w=R^{-1/3}$，$\sigma=h^{1/3}/25$，
$$
 r=1-R^{-1/4},\qquad I(z)=(z+q)/(1+qz),\qquad
 H_r(z)=\frac{I(z)-r}{1-r I(z)}.
$$
记 R103 的盘函数为 $M(z)$。把 GLOBAL (1) 的 $-OM/I$ 乘 $-H_r$，取
$$
 A_r(z)=O(z) M(z)H_r(z)/I(z),\qquad m_0=T r M(-q).
$$

## 全轴估计的统一性

圆周上 $|H_r|=1$。虽有极点随 R 靠近 1，但对 $\theta\in[0,\pi]$，
$$
 |1-rI(e^{i\theta})|^2=(1-r)^2+r|1-I(e^{i\theta})|^2
 \asymp_B(1-r+\theta)^2.
$$
由 $H_r=-1+(1-r)(1+I)/(1-rI)$ 可知 $k\ge1$ 时
$$
 |\partial_\theta^k H_r(e^{i\theta})|\le
 C_{B,k}(1-r)(1-r+\theta)^{-k-1}.
$$
因而在零端任意二进片的缩放变量下，各固定阶导数一致有界。高端及内紧段同样成立。GLOBAL 的非驻项、驻点余项和驻点主项模估计原样成立，常数可变，转折层外的固定 K 可增大。紧转折层 $\theta=t/k_R$，其中 $k_R=(Rh^2/8)^{1/3}$。由
$$
 H_r-1=(1+r)(I-1)/(1-rI)
$$
可见对固定 $0\le t\le L$，$H_r(e^{it/k_R})=1+O_{B,L}(R^{-1/12})$。因此该层极限只换总符号。GLOBAL 对 $t>L$ 的尾估计只需片内变差界，仍一致。TRANSFER 的严格余量给定 K 后可吸收 $o(1)$，无需把 $R^{-1/12}$ 当成全轴的范数损失。由此新场的全轴范数至多 $1+K_B R^{-1/2}$。

## 配平、切线与两侧割线

$H_r(-q)=-r$，$(1-q^2)H_r'(-q)=1-r^2$。故极点留数为 $-q c_* m_0$，圆周系数一致有界。取 $d=x_-\mathbf1$，
$$
 \lambda=1-K_B R^{-1/2},\qquad
 x_-=\lambda m_0/s_R=T-T R^{-1/4}+O_B(R^{-1/3}).
$$
K 足够大时，先乘 $\lambda$ 再按 [BALANCE](BALANCE.md) 补矩，得到全轴限幅内的精确样本场 $g_-$。补项和其归一导数余量均为 $O_B(1/R)$。以下 M 及导数都在 $-q$ 处取值。正则项公式给
$$
 \begin{aligned}
 E(g_-)/C
 &=\lambda\left[2(1-q)rM+(1-r^2)M-r(1-q^2)M'\right]+O_B(1/R),\\
 (E(g_-)-P(x_-))/C
 &=2M-2-M(1-r)^2-r(1-q^2)M'+O_B(R^{-1/2})\\
 &=O_B(R^{-1/2}).
 \end{aligned}
$$
末行用 $M=1+\sigma w+O_B(R^{-1/2})$、$(1-q^2)M'=2\sigma w+O_B(R^{-1/2})$，余项含 $w(1-r)=R^{-7/12}$。

所以 $G_R(x_-)\ge P(x_-)-O_B(R^{-1/2})$。右端取 [BALANCE (18)](BALANCE.md) 的 $x_+=T(1+\sigma w-K_B'R^{-1/2})$，有相同下界。两端之间由凹性和精化切线上界得到
$$
 \boxed{ G_R(x)=P(x)+O_B(R^{-1/2}) \quad (x_-\le x\le x_+). } \tag{44}
$$
每个内点的任意最优规则均满足
$$
 -\frac{K_B R^{-1/2}}{x_+-x}\le W_R(x)-G'(T)
 \le\frac{K_B R^{-1/2}}{x-x_-}.
$$
特别恒取 T，写 $N_*=\log R+\kappa_B+(h^2+2h-1)/(4hR)$，则
$$
 \boxed{-K_B R^{-7/6}\le N_R(TRq^R)-N_*\le K_B R^{-5/4}.} \tag{45}
$$
这两个速度是单边误差界，没有断言任一速度锋利。若不使用 GLOBAL 分段证明，仍保留 [TANGENT (31)](TANGENT.md)。

由 (44)，在恒等号处未扣基线的比值余项可从 [LIMITS (36)](LIMITS.md) 的 $o(R^{-4/3})$ 改为 $O_B(R^{-3/2})$。扣除基线后为
$$
 I_R(T)=\log R+\kappa_B+\frac1{2R}
 -\frac{G_R(0)-C}{TR}+O_B(R^{-3/2}),
$$
与 [RANGE (39)](RANGE.md) 的正超量结合，仍有严格负的 $R^{-4/3}$ 阶修正。
