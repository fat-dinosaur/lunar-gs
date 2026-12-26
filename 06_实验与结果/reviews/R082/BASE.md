# 扣除一维无噪基线

[上界构造](FILTER.md) 与 [加权下界](TAIL.md) 直接给一维 $D_R(\epsilon)=\epsilon V+O_B(q^R+\epsilon)$。当 $\epsilon\ll q^R$，除以噪声后这个误差界会失效。以下精确扣去 $D_R(0)$。记 $D_R$ 为实轴有界带限单位球的中心导数恢复半径，
$$
D_R(\epsilon)=\sup_{\|g\|_\infty\le1,\;\operatorname{supp}\widehat g\subset[-B,B],
\;|g(j)|\le\epsilon,\;|j|\le R}
|g'(0)|.
$$
使用连续代表，极值可只取实奇函数。事实上任一实函数取奇部不增范数及窗内界，中心导数不变。

## 一　有限镜像插值

沿用 [R073](../R073/FULL.md) 和 [R076](../R076/INCREMENT.md) 的正弦矩思路。一维仅需构造单列奇插值，不必反演平移。取目标 $v_j$，$1\le j\le R$，$|v_j|\le\epsilon$。令
$$
l=\sin^2(B/2),\quad s=\frac{\cos x-1+l}{l}=\cos\phi,\quad
x=2\arcsin(\sqrt l\sin(\phi/2)),\quad
W_k(s)=1+2\sum_{j=1}^kT_j(s).
$$
令 $\mathcal V(\sin(jx))=v_j$，$\beta_k=\mathcal V(\sin x\,W_k(s))$，$0\le k<R$。使用
$$
J(z)=\int_0^B \sin(zx)\,d\mu(x),\qquad
d\mu = x_\#\left[
\frac{\sum_{k<R}\beta_k\sin((k+1/2)\phi)}
{\pi\sqrt l\sqrt{1-l\sin^2(\phi/2)}}\,d\phi\right].
$$
$x_\#$ 表示推前。因为 $W_j(\cos\phi)=\sin((j+1/2)\phi)/\sin(\phi/2)$，与 $\sin x\, W_j(s)$ 配对刚好消去分母，半整数正交性给 $\beta_j$。这些函数按次数三角可逆，故 $J(j)=v_j$。

由 [R076 第 1 节](../R076/INCREMENT.md) 的 $\beta_k$ 估计，
$$
|\beta_k|\le C_B\epsilon q^{-k}/\sqrt{k+1},\qquad
\|J\|_\infty\le\|\mu\|_{\rm TV}\le
C_B\epsilon q^{-R}/\sqrt R=:\eta .
\tag{1}
$$
此处不需要 R076 反演所用的反射项。为检查平方根，取 $y=\pi-x$，$-s=\cos y+(l^{-1}-1)(1+\cos y)$。展开 $\sin y\,T_j(-s)$，除零阶 $\sin y\cos(jy)$ 外的项均为非负正弦组合，因 $T'_j(\cos y)=j\sin(jy)/\sin y$ 且乘 $1+\cos y$ 保持非负正弦系数。高次导数也可先展开为非负切比雪夫组合后再求最后一次导数。因此绝对权和不超过 2 加交替权和的模。后者由 [R073 的端点估计](../R073/README.md) 至多 $C_B q^{-j}/\sqrt{j+1}$。几何前缀和只损常数，得 (1)。只求加法常数时也可用 $|\beta_k|\le C_B\epsilon q^{-k}$ 的粗界。

## 二　导数和无噪值分离

令 $P_R(x)=\sum_{j=1}^R a_j\sin(jx)$ 为 [E023-N](../../../01_基础知识/bandlimited_noise/THEOREM.md) 的普通临界截断。该式和 [R073 的闭式](../R073/README.md) 给
$$
\|x-P_R\|_{[0,B]}\le C_B q^R/\sqrt R,\qquad
\sum|a_j|=\log R+\kappa_B+O_B(R^{-1}),\qquad
\kappa_B=\gamma_E-\log\cos(B/2).
$$
由 (1) 得 $J'(0)=\sum a_j v_j+O_B(\epsilon/R)$。取所有 $v_j$ 的上确界，
$$
\sup_v J'(0)=\epsilon[\log R+\kappa_B+O_B(1/R)].
$$
上界把任一可行奇函数减去相同观测的 J，再除以 $1+\eta$。下界先把任一可行无噪奇函数乘以 $1-\eta$，再加上述 J。因此当 $\eta\le1$ 时，
$$
(1-\eta)D_R(0)+\sup_v J'(0)
\le D_R(\epsilon)\le
(1+\eta)D_R(0)+\sup_v J'(0).
$$
由 [FILTER](FILTER.md) 在 $\epsilon=0$ 时给出的 $D_R(0)\le C_B q^R$，有
$$
\boxed{
\frac{D_R(\epsilon)-D_R(0)}{\epsilon}
=\log R+\kappa_B+O_B(R^{-1/2}),
\qquad 0<\epsilon\le c_B\sqrt R\,q^R.}
\tag{2}
$$
本式处理的是有界函数的整个单位球。只有插入与抽走的 J 采用测度表示。

## 三　拼接

对 $\epsilon\ge q^R$，[FILTER](FILTER.md) 得 $D_R(\epsilon)/\epsilon\le V+C_B$，[TAIL](TAIL.md) 取一维、$\tau=0,\delta=1$ 得相反界 $V-C_B$，且 $D_R(0)/\epsilon=O_B(1)$。对 $0<\epsilon<q^R$，V 恰为 $\log(1+R)$，充分大 R 时 (2) 可用。有限多个小 R 的 $\epsilon\le c_B\sqrt R q^R$ 仍用 (2)，超过该值时 $q^R/\epsilon$ 有固定上界，也可归入前一论证。故
$$
\frac{D_R(\epsilon)-D_R(0)}{\epsilon}=V+O_B(1)
$$
对全部 $\epsilon>0$ 同时成立。未把 $D_R(0)$ 替换成一个未经确定的极限常数。
