# R080　独立对偶证书与严格性

沿用 [R077 的固定极值问题](../R077/LIMIT.md)。令 $b=\sin(B/2)$，$h=\cos(B/2)$，$q=(1-h)/(1+h)$，$z_0=-q$，$0<B<\pi$，$0<t\le1/2$。在 $0<\theta<\pi$ 写
$$
 \omega=2\arcsin(b\sin(\theta/2)),\quad \tau=t\omega,\quad
 k=\sqrt{-\pi\omega''/(8\omega')},\quad
 W=H(\omega)\sin\omega\sin\tau\,k,\quad
 H(\omega)=e^{-9\omega^2/32}\frac{\sin(\omega/2)}{\omega/2}.
$$
这些权按偶性延拓。$\langle\cdot\rangle$ 代表 $z_0$ 的 Poisson 概率平均，在偶函数上为
$\pi^{-1}\int_0^\pi h(1-b^2\sin^2(\theta/2))^{-1}(\cdot)d\theta$。
可行对 $A,C\in H^1$ 的 Taylor 系数均实，圆周几乎处处满足
$$
 |e^{\pm i\tau}A-C|\le W .
$$
求 $\mathcal J=\sup |A(z_0)|$。本稿独立使用割线正测度构造乘子，直接处理全 $H^1$，并加强为极值对唯一（差整体符号）、标量倒数严格凸。原公式见 [VALUE](../R077/VALUE.md)。

## 1　候选族

设 $0\le\lambda\le1$，$w_\lambda=W/|e^{i\tau}-\lambda|$。由
$$
 k^2=\frac{\pi h^2\tan(\theta/2)}{16(1-b^2\sin^2(\theta/2))}
$$
可见 $w_\lambda=|1-e^{i\theta}|^\beta|1+e^{i\theta}|^{-1/2}e^{f(\theta)}$，其中 $\beta=5/2$ 对 $\lambda<1$，$\beta=3/2$ 对 $\lambda=1$，$f$ 为光滑实偶函数。端点剩余因子是局部角差的偶解析正函数。取
$$
 O_\lambda(z)=(1-z)^\beta(1+z)^{-1/2}
      \exp\left(\widehat f(0)+2\sum_{n>0}\widehat f(n)z^n\right)
$$
在零点取正的分支。光滑部分与其倒数有界，唯一增长 $(1+z)^{-1/2}$ 有可积边界且径向 $L^1$ 收敛。于是 $(O_\lambda,\lambda O_\lambda)$ 可行，达到
$$
 J_\lambda=O_\lambda(z_0)=\exp\langle\log w_\lambda\rangle .
$$
这里 $\log|1\pm z|$ 的 Poisson 等式可按半径趋 1 取极限，由端点对数的可积上界保证。上述平滑界逐个 $\lambda$ 使用，在 $\lambda\uparrow1$ 时不假设一致。

## 2　内部乘子是盘自同构的正平均

当 $0\le\lambda<1$，写
$$
 u_\pm=(e^{\pm i\tau}-\lambda)^{-1}=p\mp i d,\qquad
 p=\frac{\cos\tau-\lambda}{1-2\lambda\cos\tau+\lambda^2},\qquad
 d=\frac{\sin\tau}{1-2\lambda\cos\tau+\lambda^2}>0 .
$$
变换 $u\mapsto(1-\lambda^2)u-\lambda$ 送两端点到单位圆。其实部为 $g=2L(X)-1$，其中
$$
 X=\tan^2(\theta/2),\qquad
 \eta=\frac{1+\lambda}{1-\lambda},\qquad
 v=\frac{b^2 X}{1+X},\qquad
 L(X)=\frac{1}{1+\eta^2\tan^2(t\arcsin\sqrt v)}.
$$

**正测度分解。** 存在非负有限测度 $\mu$ 使
$$
 L(X)=L_\infty+\int_{s>0}\frac{s}{s+X}\,d\mu(s),\qquad
 L_\infty=(1+\eta^2\tan^2(tB/2))^{-1},\qquad
 L_\infty+\mu((0,\infty))=1 . \tag{1}
$$
测度由支撑在 $[1,h^{-2}]$ 上的密度以及 $\lambda>0$ 时一个位于 $(0,1)$ 的原子组成。证明如下。

* 对上半面 $X$，$v$ 也在上半面。$w=\arcsin\sqrt v$ 取 $0<\Re w<\pi/2,\ \Im w>0$ 的支。这由 $\sin^2 w=(1-\cos(2w))/2$ 对半条带的映射直接得到。$\tan(tw)$ 实部虚部皆正，故 $\Im L<0$。下半面取反射。$\tan^2(t\arcsin\sqrt v)$ 在 $v=0$ 解析，并在实 $v<1$ 光滑延拓。
* 实 $X$ 上仅须避开 $v\ge1$ 的割线 $[-h^{-2},-1]$、$X=-1$ 及可能的分母零。在 $-1<X<0$ 写 $v=-\sinh^2 y$，分母为 $1-\eta^2\tanh^2(ty)$。随 $X$ 增大，$y$ 严格递减，导数非零。因此仅当 $\lambda>0$ 存在简单零 $X=-s_*$，其中 $y_*=\operatorname{arctanh}(1/\eta)/t$，$s_*=\sinh^2 y_*/(b^2+\sinh^2 y_*)$。留数 $r_*=\operatorname{Res}_{-s_*}L$ 为正。其他实区间分母为正或在割线上有非零虚部。
* 当 $X\to\infty$，$L-L_\infty=O(1/X)$。$X\to-h^{-2}$ 时有界。$X\to-1$ 时 $\Im w=\frac12\log|v|+O(1)$ 在上半面成立，因为 $|v|=\sin^2(\Re w)+\sinh^2(\Im w)$。若 $\eta>1$ 则分母趋 $1-\eta^2\ne0$。若 $\eta=1$ 则 $L=\cos^2(tw)=O(|1+X|^{-t})$。故两端小圆积分皆消失。
* 对 $L-L_\infty$ 用 Cauchy 公式绕割线与极点，得密度 $-\Im L(-s+i0)/(\pi s)$，其符号由上半面性质保证。原子质量为 $r_*/s_*$。取 $X=0$ 得总质量。至此 (1) 不需要预设任何表示定理。

现在令
$$
 \alpha_s=\frac{\sqrt s-1}{\sqrt s+1},\quad
 V_s(z)=\frac{z+\alpha_s}{1+\alpha_s z},\qquad
 V=L_\infty+\int V_s\,d\mu,\qquad
 U=\frac{V+\lambda}{1-\lambda^2}.
$$
在圆周上 $\Re V_s=(s-X)/(s+X)$，故 $\Re V=g$。每个 $V_s$ 是单位盘自同构。对本次固定参数，测度支撑远离 0 和无穷远，$V$ 光滑到圆周。由于 $0<L_\infty<1$ 且对 $z\ne1$ 有 $V_s(z)\ne1$，边界 $|V|<1$（除 $z=1$）。于是 $U$ 的边界严格位于 $u_\pm$ 的线段内部，$\Re U=p$ 且 $|\Im U|<d$ 几乎处处。由实系数
$$
 U(z_0)=\langle p\rangle=:F(\lambda).
$$
这给出 [VALUE 第 3 节](../R077/VALUE.md) 单点比较以外的乘子。即使 $\lambda$ 不是根，也得到严格夹逼。

## 3　严格凸及分界

实参求导给 $J_\lambda'/J_\lambda=F(\lambda)$，$F'=\langle p^2-d^2\rangle$。另一方面，取 $U^2$ 实部的 Poisson 平均得 $F^2=\langle p^2-(\Im U)^2\rangle$。所以
$$
 \boxed{\frac{(J_\lambda^{-1})''}{J_\lambda^{-1}}
 = F^2-F'=\langle d^2-(\Im U)^2\rangle>0.} \tag{2}
$$
这是倒数严格凸，未假定 $F$ 在全区间单调。$F(0)=\langle\cos\tau\rangle>0$。$\lambda\uparrow1$ 时 $J_\lambda\to J_1$，由 $\log(\sin(\tau/2))$ 的可积性直接控制。又
$$
 2\lambda F(\lambda)+1
  =\left\langle\frac{1-\lambda^2}{1-2\lambda\cos\tau+\lambda^2}\right\rangle
  \longrightarrow \frac h{tb}.
$$
右式为正角 Poisson 核，换至 $\tau$ 后零端 Jacobian 权为 $h/(tb)$，离开零的原测度有限而核一致趋零。分界处不能先代入 $\lambda=1$ 再积分，后者会漏掉集中质量。

因此若 $tb>h$，存在唯一内根，且 $F'(\lambda)<0$ 在根处成立。若 $tb\le h$，全区间无内根，唯一最优标量为 $\lambda=1$。后一情形改用
$$
 U(z)=\frac12\left(\frac{1+z}{h(1-z)}-1\right),\qquad U(z_0)=0 .
$$
在 $0<\theta<\pi$，其实部为 $-1/2$，虚部为 $\cot(\theta/2)/(2h)$。线段半长 $\cot(\tau/2)/2$ 严格较大，因为
$\tan(t\omega/2)\le t\tan(\omega/2)<tb\tan(\theta/2)\le h\tan(\theta/2)$。
负角由反射。此处严格性在临界 $tb=h$ 仍成立。

## 4　直接在全可行集上取等号

取上节的最优 $\lambda$，令
$$
 X_1=A/O_\lambda,\quad Y_1=(C-\lambda A)/O_\lambda,\qquad
 Z=X_1-UY_1 .
$$
可行性给两端 $|X_1-u_\pm Y_1|\le1$。乘子为线段内点，故 $|Z|\le1$ 在边界几乎处处。不能只凭这一句断言盘内有界。取
$$
 B_r(z)=\left(\frac{1+r}2\frac{1-z}{1-rz}\right)^4,\qquad 0<r<1.
$$
$|B_r|\le1$，且 $B_r/O_\lambda,\ B_rU/O_\lambda$ 对固定 $r$ 有界解析，由第 1 节的幂次和至多简单极点可见。因而 $B_rZ\in H^1$，由边界的 Poisson 延拓得盘内模不超过 1。令 $r\uparrow1$ 得 $|Z|\le1$ 在盘内成立。$U(z_0)=0$ 给 $|A(z_0)|\le J_\lambda$，候选达到，证明了 $\mathcal J=J_\lambda$。

若达到极值，$Z$ 在内部取单位模，必恒为 $\pm1$。几乎处处 $Z$ 是单位圆盘内两点的严格凸组合，达到单位模迫使两点重合，因 $d>0$ 得 $Y_1=0$。故全可行集中所有极值对恰为
$$
 (A,C)=\pm(O_\lambda,\lambda O_\lambda).
$$
原文的多项式逼近也能给上界，但对极值刚性需另作这一步或等价论证。进一步，定向使 $A(z_0)\ge0$，令 $\xi(\theta)\in(0,1)$ 为 $U=\xi u_++(1-\xi)u_-$ 中的系数（几乎处处）。平方凸性恒等式给出定量缺口
$$
 \left\langle |Z-1|^2+4\xi(1-\xi)d^2|Y_1|^2\right\rangle
 \le 2(1-A(z_0)/J_\lambda). \tag{3}
$$
于是对固定参数，近优对在任一避开两端点的闭子弧上趋于正定向极值对，收敛在 $L^2$ 中。全圆 $L^1$ 收敛由共同可积界 $|A|,|C|\le W/\sin\tau$ 得到。这个缺口针对固定圆周问题，不给有限 $R$ 的速率。
