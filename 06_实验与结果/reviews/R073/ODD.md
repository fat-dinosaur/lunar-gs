# 奇测度子模型的两项修正

[R073 主审查](README.md)　这是预案外加强，沿用原文固定光学奇函数测度预算 $\beta>0$，$\beta\le H(B)/4$。目标为
$$
M_R^{\rm odd}(\epsilon)=
\sup_{\|\mu\|_{\rm TV}\le\beta,\ |\int\sin(nx)d\mu|\le\epsilon,\ 1\le n\le R}
\int_0^B x\,d\mu(x).
$$
实符号测度的正负翻转可实现绝对值。记 $h=\cos(B/2),\ L=1-h^2,\ q=(1-h)/(1+h)$。使用原文记号 $c_k,P_R,W_k,\ell_k,B_k$。以下 $0\le\epsilon\le c_B\beta\sqrt R q^R$，其中 $c_B>0$ 足够小。

**结论**
$$
\left|M_R^{\rm odd}(\epsilon)-\epsilon A_R^*-\beta c_R\sqrt L\right|
\le C_B\beta q^R R^{-3/2}.
\tag{1}
$$
特别地，对 $\epsilon=q^R$，固定 $\beta$，有
$$
\boxed{
\frac{M_R^{\rm odd}(q^R)}{q^R}=
\log R+\gamma_E-\log h
+\beta\sqrt{\frac{\pi L}{hR}}
+\frac{1+h^2}{4hR}+O_{B,\beta}(R^{-3/2}).
}
$$
这里 $A_R^*$ 是[交替测度的归一目标](README.md)，并非原来截断的权和 $A_R$。

## 一　选用等幅交错的几何尾项

令 $z=-s=(1-L-\cos x)/L=\cos\theta,\ \zeta=e^{\mathrm i\theta}$，频率 $0\le x\le B$。则
$$
w(z)=\sin x=\frac L{2\sqrt q}|1+\zeta||1-q\zeta|.
$$
由 $c_k$ 的端点展开，$c_{R+j}/c_R=q^j[1+O_B((j+1)/R)]$。所以将 $x-P_R(x)$ 换成 $c_R w(z)\Re[\zeta^R/(1-q\zeta)]$ 产生的带内一致误差至多 $C_Bc_R/R$。再取
$$
Q_R=P_R+c_Rw(z)\Re\frac{\zeta^R}{1+\zeta}
=P_R+\frac{(-1)^{R-1}c_R}2 B_{R-1}.
$$
实部是次数 $R-1$ 的多项式，$z=-1$ 处取可去值。用部分分式求差，得到
$$
x-Q_R(x)=c_R\sqrt L\cos\phi(\theta)+O_B(c_R/R),\qquad
\phi(\theta)=(R+1/2)\theta-\arg(1-q\zeta).
\tag{2}
$$
相位连续且从 0 增到 $(R+1/2)\pi$，因为
$\phi'=R+1/2+\Re[q\zeta/(1-q\zeta)]\ge R+1/2-q/(1+q)>R$。
故有 $R+1$ 个节点 $\theta_j$，$0\le j\le R$，其上 $\phi=j\pi$，$\theta_j<\pi$。

**权和。** $Q_R/w$ 的第 k 个切比雪夫系数为 $c_k+(-1)^{R-1-k}c_R$（$1\le k<R$），常数系数另为 $c_0+(-1)^{R-1}c_R/2$。因 $c_k$ 单调递减且 $2c_0>c_k$（$k>0$），均为正。在原文的符号判据里，隔两个下标相减时校正恰好抵消，边界上的未配对项本身正。因此 $Q_R$ 正弦系数仍交替，$\|Q_R\|_{\ell^1}=\Lambda(Q_R)=A_R^*$。与任一可行测度配对，用 (2) 即得 (1) 的上侧。

## 二　同一批节点同时实现交替噪声和剩余变差

记 $z_j=\cos\theta_j,\ x_j=x(z_j),\ w_j=\sin x_j$，$z_j$ 递减，$w_j>0$。以
$$
p(z)=(z-1)[W_R(z)-q W_{R-1}(z)]
$$
为节点多项式。代入 $z=\cos\theta$ 得
$p(z)=-2\sin(\theta/2)|1-q\zeta|\sin\phi(\theta)$。
令
$$
v_j=\frac1{w_j p'(z_j)},\qquad H_0=\sum_j|v_j|.
$$
按 $j=0$ 的端点另取极限，得到
$$
v_j=\frac{(-1)^j\sqrt q}
{L|1-q e^{\mathrm i\theta_j}|^2\phi'(\theta_j)(1+\mathbf1_{j=0})}.
$$
所以 $H_0$ 有仅依赖 B 的正上下界。Lagrange 插值最高次系数表明 $\sum v_j w_j P(z_j)=0$ 对任意次数小于 R 的 P 成立。

将 $\mathscr L(P)=\Lambda(\sin x\,P((1-L-\cos x)/L))$ 定义在任意多项式上，特别是 R 次。由原文积分式，
$$
\mathscr L(P)=\frac1\pi\int_0^\pi(1+\cos y)
P\!\left(\frac{1-L+\cos y}L\right)dy .
$$
设
$$
d_j=\mathscr L\!\left(\frac{p(z)}{z-z_j}\right),\qquad
\bar d=\frac1{H_0}\sum |v_j|d_j,\qquad
m_j=v_j\left(\frac{\beta}{H_0}+\epsilon(d_j-\bar d)\right).
$$
Lagrange 公式及上面的消去给出
$\sum m_j w_j P(z_j)=\epsilon\mathscr L(P)$
对所有次数小于 R 的 P 成立。因此 $\sum m_j\sin(nx_j)=\epsilon(-1)^{n-1}$，$1\le n\le R$。

还需证明括号均严格正。记 $a=2/L-1>1$，积分中 z 的范围为 $[-1,a]$，取 $1<a_0<a$。在 $[a_0,a]$，分母离零有正距离，$|p(z)|\le C_B\exp(R\operatorname{arcosh}z)$，积分由 y 为零的二次端点给 $O_B(q^{-R}/\sqrt R)$。在 $[-1,a_0]$ 用中值定理，差商由 $p'$ 控制。$T_l'$ 在该段至多 $l^2\exp(l\operatorname{arcosh}a_0)$，故后段至多 $C_B(R+1)^3\exp(R\operatorname{arcosh}a_0)$，仍可纳入前一界。这样
$$
\max_j|d_j|\le C_B q^{-R}/\sqrt R .
$$
所给噪声范围遂保证 $\operatorname{sgn}m_j=(-1)^j$，$\sum |m_j|=\beta$。在这些点用 (2) 配对，得
$$
\sum m_j x_j=\epsilon A_R^*+\beta c_R\sqrt L+O_B(\beta c_R/R).
$$
上下相合。直接把原噪声测度再加一个无噪测度会损失 $1/R$ 级别的精度，这里共用交错节点避免了该损失。

## 三　额外结论与核账

当 $\epsilon=0$，归一的 $v_j$ 本身给带内正弦逼近问题的下界。因此
$$
\min_{\deg Q\le R,\ Q\text{ 为正弦多项式}}\|x-Q(x)\|_{\infty,[0,B]}
=\sqrt{\frac{\pi L}{hR}}q^R[1+O_B(R^{-1})].
$$
对比原文 $P_R$，校正微分器保持交替权，同时把几何尾项变成带权等幅交错。

[audit.py](audit.py) 对每个例子归一 $\beta=1$ 计算线性问题，要恢复原光学条件必须把测度和误差一起乘回合法预算。[记录](audit.json)中 critical_budget_sufficient 是
$q^R H_0\max|d_j-\bar d|$。若直接取 $\epsilon=q^R$，预算严格大于此值即足够保号。某些有限窗该值可能超过物理允许的固定预算，不能把渐近式误作这些窗已经激活的断言。数值测试实际取 $\epsilon/\beta=\min(q^R,1/(2H_0\max|d_j-\bar d|))$。node_excess_scaled 是扣除 $\epsilon A_R^*$ 后除以 $\beta c_R\sqrt L$ 的交错构造值。
