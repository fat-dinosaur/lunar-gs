# 正密度区的匹配常数

[总览](README.md) · [乘积估计](PRODUCT.md) · [闭带修复](EXTEND.md)

设 $0<c<\kappa=2/\pi$，$t/\ell\to c$。以下对任意固定的正间隙参数先令 R 趋于无穷。两侧使用同一个实轴零点分布，不假定 $\alpha u-d\tanh u$ 在整条带保持虚部符号。

## 1. 上界

令 $A=(1+\epsilon)R,\ d=\delta A/\ell$。取 $(1+\epsilon)c<\alpha<\kappa$，用 [公式 (4)、(8)](PRODUCT.md) 的正密度乘积，$D=\pi\alpha/2<1$。对每个样点 n 令 $v=\operatorname{artanh}(n/A)$，相位原点 $r=\phi(v)$。去掉 v 处的零因子再归一化，令
$$
H_n(z)=\frac{J(u)}{2J'(v)\tanh((u-v)/2)},\qquad
u=\operatorname{artanh}(z/A).
$$
可去处值为一，$|J'(v)|=2\ell\phi'(v)e^{-D\ell-E(r)}$。其余乘积因子的模至多一，于是 (9) 可取 $K=O(e^{D\ell}/\ell)$。

在 (10) 的内段写 $s=\phi(u)$，得到
$$
H_n(x)=\operatorname{sinc}(\ell(s-r))
  \frac{s-r}{2\phi'(v)\tanh((u-v)/2)}
  \exp(E(r)-E(s)).
$$
后两因子之积为 $1+O_\epsilon(|x-n|/R)$，在整段一致有界。相位 $\Phi(x)=\ell\phi(\operatorname{artanh}(x/A))$ 满足
$$
\Phi'(x)=\frac{\ell}{A}\left(\frac{\alpha}{1-(x/A)^2}-d\right)
\asymp_\epsilon\ell/R,\qquad
|\Phi''(x)|=O_\epsilon(\ell/R^2).
$$
在 $|x-n|\le M R/\ell,\ M=\ell^{1/4}$，去掉后两因子对绝对行和影响为 $O(M/\ell)$。将相位差换成 $\pi(x-n)/N_x$，$N_x=\lceil\pi/\Phi'(x)\rceil$，由 sinc 在实轴的 Lipschitz 界及第一因子 $\operatorname{sinc}(\pi(x-n))$ 的倒距离界，总误差为
$O(M^2/\ell+M\ell/R)$。远处 $|H_n|\le C R/(\ell|x-n|)$，尾和 $O(1/M)$。把替换核的绝对和补至全格，用 [R136 双 sinc 恒等式](../R136/cardinal.tex)，得到
$$
\|E\|\le\kappa\left\{\log(R/\ell)+\gamma+\log8
-\log\left(\frac{\alpha}{1+\epsilon}-\frac t\ell\right)\right\}+o(1).
\tag{11}
$$
这里取最小导数 $\Phi'(0)$，$N_x$ 只作行和比较。内段以外的 $o(\log R)$ 上界严格较小。先令 $\alpha\uparrow\kappa$ 再令 $\epsilon\downarrow0$，即得所需上极限。

## 2. 下界的积分

这次令 $A=R+1/2$，固定 $\alpha>\kappa$，从而 $D>1$。用 (4) 取 $r=0$，实节点 $\ell\phi(v_j)=j\pi$，$x_j=A\tanh v_j$。令
$$
a_n=\operatorname{sgn}\sin\Phi(n),\qquad f_n=(-1)^n a_n\qquad (1\le n\le R)
$$
在零点用右侧符号，取奇延拓并置 $a_0=f_0=0$。记
$b_j=\lceil x_j\rceil-1/2$ 对 $j>0$，$b_{-j}=-b_j$，$b_0=1/2$。负半轴的翻号按奇反射处理。

任取实插值 g，只需考察 $\|g\|\le2\log R$。令
$$
V(z)=\frac{g(z)-G(z)}{\sin\pi z},\qquad
C(z)=\frac{G(z)}{\sin\pi z}=\frac1\pi\sum_n\frac{a_n}{z-n}.
$$
V 在整个割域解析。在 $|\Im z|\ge1$ 有
$$
|g(z)/\sin\pi z|\le C_1 e^{\ell-\delta|\Im z|},\qquad
|C(z)|\le C_2\log(1+R/|\Im z|)+C_2 .
\tag{12}
$$
第一式由[全轴增长估计](../R136/cardinal.tex)得到，第二式按倒距离求和。且在 $|\Re z|\le A$ 有 $|V|\le C_3\log R$，对低高度只需在两条半整数竖边用正弦的模再取矩形最大值。

取 $\beta=\ell^{1/3}$，$U\in[\ell-1,\ell]$ 使 $\ell\phi(U)$ 为半整数倍 $\pi$ 且非整数倍。令 $v_*=L-1/\ell$，沿 $|\Re u|\le U,|\Im u|\le v_*$ 的矩形积分
$$
\frac{e^{-\beta u^2}V(A\tanh u)}{J(u)}.
$$
竖边距任一节点至少常数乘 $1/\ell$，故由 (6) 及窄带估计，$1/|J|=e^{O(\ell)}$。当 $|y|\le\pi/4$ 竖边满足 $|\Re z|\le A$，更高处 $|\Im z|\gtrsim A e^{-2\ell}/\ell>1$，所以高斯因子使两侧积分可忽略。

水平边按 $g/\sin$ 和 C 拆开，分别处理。

- 前者用 (1)、(6)、(12)，$|\Im z|\gtrsim A e^{-2\ell}/\ell$。指数衰减与 $1/J$ 中的增长相消到 $O(1)$，积分为 $O(\ell e^{\ell+O(\beta)})$。
- 后者移至同侧固定小高度 $\pm y_0$，只移动这一项。移动区域内无极点。由 $\alpha>d$ 和 $|\Im\tanh(x+iy_0)|\le\tan y_0$，可使 $\Im\phi(x+iy_0)\ge\eta>0$。由 (5)、(6) 及 (12)，积分为 $O(\ell^2e^{(D-\eta)\ell+O(\beta)})$，短竖边仍可忽略。

因此总积分为 $o(e^{D\ell}/\sqrt\beta)$。以 (8) 求留数，设
$$
p_j=\frac{\exp(-\beta v_j^2+E(j\pi/\ell))}{2\ell\phi'(v_j)},\qquad
P=\sum_{|v_j|<U}p_j\asymp\beta^{-1/2}.
$$
最后一个比较来自实节点间距 $\asymp1/\ell$。正权满足
$$
\frac1P\sum_{|v_j|<U}(-1)^jp_j V(b_j)=o(1).
\tag{13}
$$
留数先给出 $V(x_j)$。到半格的移动量至多一，在相连线段上用半径常数乘 $R e^{-2\ell}$ 的圆和上述 V 界，误差为 $O(e^{3\ell}/R)=o(1)$。这里移动的是解析商，直接移动插值函数不具备这个误差界。

## 3. 带符号块的峰值

为说明负余量没有改变局部常数，重核 [R136 的分块估计](../R136/lower.tex)。把下标延拓为实数，$\ell\phi(v(s))=\pi s$，$X(s)=A\tanh v(s)$。设
$$
D_j=X'(j)=\frac{\pi A}{\ell(\alpha\cosh^2v_j-d)},\qquad
B_0=\kappa(\log D_0+\gamma+\log(8/\pi)).
$$
$X'$ 正、偶、在正半轴递减，$\log X'$ 对 v 的导数一致有界。对 $m=\lfloor\ell^{1/3}\rfloor$、$1\le r\le m$，
$$
|b_{j\pm r}-b_j|=rD_j(1+O(r/\ell))+O(1).
$$
这些相邻块均在记录内，因 $|v_{j\pm r}|\le\ell+O(m/\ell)$，最短长度仍 $\gtrsim R e^{-2\ell}/\ell$。

暂令 $a_0=-1$，使零点对应的翻号恰在 $1/2$。记 $H_j=(-1)^{j+1}C(b_j)$。在 $|v_j|\le\ell^{-1/12}$，$D_j/D_0=1+o(1)$。$\pi H_j$ 的每一侧从正块开始，前 m 块按半整数调和和求得
$$
\log D_j+\gamma+2\log2+
\sum_{r=1}^{m-1}(-1)^r\log\frac{r+1}{r}
+O(m^2/\ell+m/D_j).
$$
Wallis 乘积使这项趋近 $\log D_0+\gamma+\log(8/\pi)$。剩余项按分部求和为 $O(1/m)$。确实任一段上 $a_n$ 的部分和为 $O(D_0)$，对应积分在换元 $x=X(s)$ 后由方波有界原函数与 $X'$ 的总变差控制。整数与积分的误差按块为 $O(1)$，总块数 $O(1+\ell\log R)=o(D_0)$。恢复 $a_0=0$ 只在 $j=0$ 有 $O(1)$ 损失，其余为 $O(1/D_0)$。

非中心项不可以直接乘上 $O(\log R)$ 丢弃。只保留每侧最先的正块并减去余下全部绝对和，得 $H_j\ge B_0-O(1+\log\ell+|v_j|)$，这里 $\log(D_0/D_j)\le 2|v_j|+O(1)$。其归一化权重尾为 $O(e^{-\ell^{1/6}/2})$，且 $p_0/P=O(\sqrt\beta/\ell)$。故由 (13) 得
$$
\|g\|\ge\frac1P\sum_{|v_j|<U}(-1)^{j+1}p_j
\frac{g(b_j)}{\sin\pi b_j}
\ge B_0-o(1).
$$
最后 $D_0=\pi A/(\ell(\alpha-d))$，令 $\alpha\downarrow\kappa$ 即与 (11) 匹配。这里用到的是 (8) 在实轴的正权和交替性，复平面上始终以只有实零点的 J 作为分母。
