# R097　最优权的整列极限

沿用 [WINDOW](../R088/WINDOW.md) 符号。以下加强不要求有限 R 的极小元唯一。令
\[
 \pi_n=\pi_{R,n}=R^{-1/2}p(n/\sqrt R),\quad
 a_n=a_{R,n}=(-1)^{n-1}[P_R]_n,\quad
 \beta_n=(-1)^{n-1}[p_{\epsilon_R}]_n,\quad 1\le n\le R .
\]
这里 $p_{\epsilon_R}$ 是任意最优实奇微分器。$\pi,a$ 非负，$\pi\cdot{\bf1}\to1$，$\|a\|_1=A_R$，$\|\beta\|_1=N_R$。写 $t_R=\epsilon_R/(Rq^R)\to x<\infty$，允许零噪。

**命题。** 记 $G(x)=C_*[1-(x/T)^2+2(1-q)x/T]$。在整列绝对和意义下有
\[
\begin{aligned}
 R(\beta-a)&=G'(x)\pi+o_{\ell^1}(1),&& 0\le x<T,\\
 \beta-a&=o_{\ell^1}(1),&& x=T,\\
 \beta-a&=-\pi/y(x)+o_{\ell^1}(1),&& x>T,\qquad
 y(x)=\log\frac{2}{1-T/x}.
\end{aligned}
\tag{1}
\]
这是对原始正弦系数先乘交替符号后的结论，误差是整个向量的总绝对值。允许最优解随 R 任意选择。不给极小权的逐项相对误差，也不预测有限窗首个变号位置。

## 公共支撑平面

固定最优微分器，记 $K_R$ 为它在单位球上的残差范数除以 $q^R$。精确对偶和样本截面定义给
\[
 \frac{D_R(\epsilon_R)}{q^R}=K_R+t_R R N_R,\qquad
 H_R(d)\le K_R+R(\beta-a)\cdot d . \tag{2}
\]
后式对任意实数组成立，未要求 $|d_n|\le t_R$。其理由是先在某一指定样本截面上评价残差，再用整个单位球上的残差范数控制。只要数组一致有界且 $\pi\cdot d\to m\in(-T,T)$，截面定理就给 $H_R(d)\to G(m)$。

## 低端与内点

先直接证明
\[
 G_R(t_R):=D_R(\epsilon_R)/q^R-t_R R A_R\to G(x)
 \qquad(0\le x<T). \tag{3}
\]
下界取 $d=t_R{\bf1}$。上界选中心导数距最优 $o(q^R)$ 的奇场，写 $d=t_R\sigma$，$|\sigma|\le1$，零噪时任取 $\sigma={\bf1}$。每个单位球场的 $P_R$ 残差一致为 $O_B(q^R)$，故 $t_R R a\cdot({\bf1}-\sigma)=O(1)$。若 $x>0$，在 $0<u\le n/\sqrt R\le M$ 上由 $p/f$ 有界及 PROFILE (3) 得 $\pi\cdot({\bf1}-\sigma)\to0$，两端遗漏质量先用 $2\pi$ 控制再令 $u\downarrow0,M\uparrow\infty$。若 $x=0$，直接有 $|\pi\cdot d|\le t_R\sum\pi_n\to0$。故 $\pi\cdot d\to x$，样本截面上界与 $a\cdot({\bf1}-\sigma)\ge0$ 给 (3)。

令 $\delta=R(\beta-a)$。任取 $|w_n|\le1$，沿子列令 $\pi\cdot w\to z$，$|z|\le1$。固定 $0<\eta<T-x$。由 (2) 及 $\beta\cdot{\bf1}\le N_R$，
\[
 H_R(t_R{\bf1}\pm\eta w)\le G_R(t_R)\pm\eta\delta\cdot w .
\]
两侧截面均严格在内部。结合 (3)，
\[
 G'(x)z-C_*\eta z^2/T^2
 \le\liminf\delta\cdot w
 \le\limsup\delta\cdot w
 \le G'(x)z+C_*\eta z^2/T^2 .
\]
先取 R 极限后令 $\eta\downarrow0$。取 $w_n=\operatorname{sgn}(\delta_n-G'(x)\pi_n)$，每个子列都有上述收敛的子列，得到 (1) 首行。此论证在零噪也同时可用正负两侧样本截面。

由此还有 $R(N_R-A_R)\to G'(x)$。确实，先用一范数的 Lipschitz 性把 $\beta$ 换成 $a+G'(x)\pi/R$，所付代价为 $o(1/R)$。若 $G'(x)\ge0$ 即得。否则置 $c=-G'(x)$，只需证 $\sum(c\pi_n-Ra_n)_+\to0$。靠两端用 $c\pi_n$ 控制。在前述任一紧段上记 $f_n=R^{-1/2}f(n/\sqrt R)$，取固定 $C$ 使 $c\pi_n\le C f_n$。对 $R\ge C$，正部至多 $C|f_n-a_n|$，求和即得。

此法可直接替代 WINDOW 的零端证明，不依赖旧版最优权稳定估计。对 $t_R\to0$ 且 $t_R>0$，用零预算与 $t_R$ 预算的最优权和分别夹住增量割线。对 $0<x<T$ 用 (3) 与 $G_R(0)\to G(0)$ 即可。这也得原 (6)、(7)。

## 临界和超阈

令 $x\ge T$，$\delta=\beta-a$。由 WINDOW (2)、(5) 与 $D_R(0)=O(q^R)$，
\[
 K_R/R\to K,\qquad
 K=0\quad(x=T),\qquad K=T/y(x)\quad(x>T).
\]
这里只用常数级的结论。对上一节允许的任意指定截面，由 (2) 可知 $\liminf\delta\cdot d\ge-K$。令 $\alpha_R=(\delta\cdot{\bf1})/(\pi\cdot{\bf1})$，取 $d=\pm s{\bf1}$ 再令 $s\uparrow T$，得 $\limsup|\alpha_R|\le K/T$。取
\[
 w_n=\operatorname{sgn}(\delta_n-\alpha_R\pi_n),\qquad
 d=-C\left(w-\frac{\pi\cdot w}{\pi\cdot{\bf1}}{\bf1}\right)
\]
对任一固定 $C>0$ 都有 $\pi\cdot d=0$，$\|d\|_\infty\le2C$。故 $\limsup\|\delta-\alpha_R\pi\|_1\le K/C$。令 $C\uparrow\infty$ 得趋零，并已证 $x=T$。

设 $x>T$。取 $\sigma_n^*=1-2{\bf1}_{n>\sqrt{Ry(x)/h}}$。由两个密度的尾积分，
\[
 N_R-A_R\ \ge\ \beta\cdot\sigma^*-A_R
 =-2E_1(y(x))+\alpha_R T/x+o(1).
\]
用 WINDOW (5) 得 $\limsup\alpha_R\le-1/y(x)$，与绝对值界合得第三行。

特别地，任意 $0<u<M<\infty$ 上，
\[
 \sum_{u\le n/\sqrt R\le M}
 \left|\beta_n-\frac{f(n/\sqrt R)-p(n/\sqrt R)/y(x)}{\sqrt R}\right|\to0 .
\]
右侧密度在 $\sqrt{y(x)/h}$ 处换号。任何避开此点和零的紧段上反号指标数为 $o(\sqrt R)$，因为每个反号至少付出 $c/\sqrt R$ 的误差。无需假设最优权本身先验具有单一变号点。
