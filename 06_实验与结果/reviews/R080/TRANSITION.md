# R080　分界处的斜率与二阶折点

这是对 [R077 分段公式](../R077/VALUE.md) 的补充推论。[对偶证书](DUAL.md)已给出唯一性。以下把 $q^R$ 归一化后无噪极值的极限记作 $N(B,t)$。参数仍在 $0<B<\pi$，$0<t\le1/2$。定义
$$
 r=\tan(B/2),\qquad c=tr,\qquad
 x=r\sin\psi,\qquad u=\arctan x,\qquad
 E=\frac2\pi\int_0^{\pi/2}(\cdot)\,d\psi .
$$

## 1　把 Poisson 平均化成均匀平均

在 $\omega=2\arcsin(b\sin(\theta/2))$ 下令 $x=\tan(\omega/2)$。则
$\tan(\theta/2)=x/\sqrt{b^2-h^2x^2}=\tan\psi/h$，且
$$
 \frac{h\,d\theta}{\pi(1-b^2\sin^2(\theta/2))}
 =\frac{2\,dx}{\pi\sqrt{r^2-x^2}}=\frac{2\,d\psi}\pi,\qquad
 k^2=\frac{\pi h}{16}(1+x^2)\tan\psi .
$$
故
$$
 H(\omega)\sin\omega\, k
   =\frac{\sqrt{\pi h}}2\,G(u)\sqrt{\tan\psi},\qquad
 G(u)=\frac{\sin^2 u}{u}\,e^{-9u^2/8} .
$$
这里保留单位盒的 sinc 因子。$E\log\tan\psi=0$。换标量坐标 $a=(1-\lambda)/(1+\lambda)$，$0\le a\le1$，记
$$
 N_a=\sqrt{\pi/h}\,J_{(1-a)/(1+a)}
     =\frac\pi2\exp E\log\left(G(u)
       \frac{(1+a)\sin(tu)}{\sqrt{a^2+\tan^2(tu)}}\right).
 \tag{1}
$$
$N=\max_a N_a$。边界候选为 $N_0=(\pi/2)\exp E\log(G(u)\cos(tu))$。当 $c\le1$，有 $N=N_0$。从 $\log G$ 中单独减 $\log\sin\psi$，剩余在零端光滑，$E\log\sin\psi=-\log 2$。

## 2　移除根方程的集中质量

记 $T=\tan(tu)$，$S=tx=c\sin\psi$，$D=1/T^2-1/S^2$。
由 $0<t<1$ 的严格凸性比较 $\tan(tu)<t\tan u$，得 $D>0$。$\psi=0$ 处补
$D(0)=2(1-t^2)/(3t^2)$，这是 $\tan(t\arctan x)=tx-t(1-t^2)x^3/3+O(x^5)$ 的直接结果。$D$ 与参数导数在任意参数紧集上一致有界。

对 $a>0$ 用 $\tan\psi$ 换元，
$E(a^2+S^2)^{-1}=1/(a\sqrt{a^2+c^2})$，故
$\frac12 E\log(1+a^2/S^2)=\operatorname{asinh}(a/c)$。于是有无奇异差消的表达式
$$
 \begin{aligned}
 L(a)&=\log(N_a/N_0)
       =\log(1+a)-\operatorname{asinh}(a/c)-R(a),\\
 R(a)&=\frac12 E\log\left(1+\frac{a^2 D S^2}{a^2+S^2}\right),\\
 R'(a)&=a E\left[
 \frac{D S^4}{(a^2+S^2)^2}
 \frac{1}{1+a^2 D S^2/(a^2+S^2)}\right].
 \end{aligned} \tag{2}
$$
这也给出 $c\le1$ 时 $a=0$ 唯一最优的直接证明，因为 $a>0$ 时 $\operatorname{asinh}(a/c)\ge\operatorname{asinh}a>\log(1+a)$。$c>1$ 时内根满足
$$
 0<a_*<\min\{1,(c^2-1)/2\},\qquad
 \frac{1}{1+a_*}-\frac{1}{\sqrt{a_*^2+c^2}}=R'(a_*) .
$$
上界来自 $R'(a)>0$。可用此式作近分界的标量求根。

## 3　分界极值为 $C^1$，二阶导数有跳跃

令 $K=1+ED$，$d=1-1/c$，$d_+=\max(d,0)$。当 $a\downarrow0$ 时，(2) 中最后一行除去 $a$ 后与 $ED$ 的差为 $O(a)$。确实，最后一个因子可用 $1+O(a^2)$ 代替，前一因子的相对误差至多 $2a^2/(a^2+S^2)$，平均后为 $O(a)$。故在紧参数集上一致有
$$
 L'(a)=d-Ka+O(a^2),\qquad
 L(a)=da-\tfrac12 Ka^2+O(a^3).
$$
$c\downarrow1$ 从上方接近时，上述根界已给 $a_*=O(d)$。合并两侧得
$$
 \boxed{\quad
 a_*=\frac{d_+}{K}+O(d_+^2),\qquad
 \log(N/N_0)=\frac{d_+^2}{2K}+O(d_+^3).\quad} \tag{3}
$$

为明确正则性，(2) 中参数偏导在 $a=0$ 连续，因为被积项中 $D$ 与各一阶参数导数有界，$\partial S/S$ 有界，$\partial R=O(a^2)$。$\partial L/\partial a$ 在零端也连续。$N_0$ 是参数光滑函数。极大点在 $[0,1]$ 唯一，由紧性连续。用新旧极大点分别夹住极值差商，得极值偏导为相应固定 $a_*$ 的偏导，因而连续。又有
$\partial\log(N/N_0)=a_*\,\partial d+O(a_*^2)$。沿任一光滑横截路径，在临界点记导数 $d'\ne0$，从 $c>1$ 一侧趋近时 $\log(N/N_0)$ 的一阶导在该点的单侧导数为 $(d')^2/K$，从 $c<1$ 一侧为零。故此处一般无二阶导数。固定 $t$、变 $B$ 即横截，此时 $d'=(t+1/t)/2$。对 $t=1/2$ 的参数域边界也可作此检验。这个结论描述极限函数，未对有限 $R$ 的极值求导。
