# R066　镜像双世界、显式下界与次阶项

[结论与记号](README.md) · [上界](UPPER.md) · [首轮骨架](SKELETON.md)

这是首轮证明之后的加强版。把共用移位图改成互为镜像的两场，分母从 $\sin(h\omega)$ 变成 $\cos(h\omega/2)$，消除了小 $t$ 损失。

## 1　一个满足全部等式的场族

沿用
$$
 b=\sin^2(B/2),\quad s=\sqrt b,\quad c=\cos(B/2),\quad a=1-b,\quad
 r=(1-c)/(1+c).
$$
令 $j$ 使 $\alpha=|v_j|=\|v\|_\infty\ge1/\sqrt d$。取有向坐标 $x=\operatorname{sign}(v_j)X_j$，其中 $X$ 为物方位置。相应移位为 $h=t\alpha$。沿该轴光学传递率
$$
 H(u)=\exp(-9u^2/32)\operatorname{sinc}(u/2),\qquad \operatorname{sinc}(z)=\sin(z)/z .
$$
令 $N=R+1$，$0\le\theta\le\pi$，
$$
 \omega=2\arcsin(s\sin(\theta/2)),\qquad \cos\omega=a+b\cos\theta ,
$$
$$
 w_h(\theta)=\frac{1-\cos\theta}{\sin\omega\,\cos(h\omega/2)H(\omega)}
 =\frac{\sin(\theta/2)}
 {s\sqrt{1-b\sin^2(\theta/2)}\,\cos(h\omega/2)H(\omega)} .
$$
取物面函数 $I$ 和光学函数 $F$
$$
 I(x)=\int_0^\pi w_h(\theta)\cos(N\theta)\sin(x\omega)\,d\theta,\qquad
 F(x)=\int_0^\pi H(\omega)w_h(\theta)\cos(N\theta)\sin(x\omega)\,d\theta .
$$
$w_h$ 光滑非负。二者都是实值奇函数，由 $[-B,B]$ 上有限谱测度合成，嵌入二维后支撑在闭圆盘直径上。二维卷积沿这条轴的作用与一维完全相同。固定正倍率 $\lambda$，令
$$
 f_1(X)=1/2+\lambda I(x-h/2),\qquad
 f_2(X)=1/2-\lambda I(x+h/2).
$$
光学图 $A_i$ 用 $F$ 代 $I$。对任一整数 $|n|\le R$，首帧差除以 $2\lambda$ 为
$$
 \int_0^\pi \cos(N\theta)(1-\cos\theta)
                 \frac{\sin(n\omega)}{\sin\omega}\,d\theta =0 .
$$
$n=0$ 直接为零，其他情形中比值是 $\cos\omega$ 的次数 $|n|-1$ 多项式乘一个符号，故乘 $1-\cos\theta$ 后的次数小于 $N$。第二帧差与首帧差在全轴上是同一个函数。两帧的值在窗内关于 $1/2$ 对称。无需假设两帧不同或指定纹理张量。

第一世界原点的方向导数为
$$
 \lambda\alpha J_N,\qquad
 J_N=\int_0^\pi \cos(N\theta)(1-\cos\theta)\frac{\omega}{\sin\omega}\,d\theta.
$$
这里 $h$ **完全消去**，但两幅物面仍依赖 $h$。同一物面承载同一世界的两帧。

## 2　辐射范围的显式统一定标

设
$$
 W=\frac{1}{s c\cos(B/4)H(B)},\qquad
 L_B=(1+4\sqrt{2/c})W.
$$
$w_h$ 单调不减且 $w_h\le W$，因为 $\sin(\theta/2)$ 递增，分母中的各变因子均正且不增。直接求导得
$$
 \omega'=\frac{s\cos(\theta/2)}{\sqrt{1-b\sin^2(\theta/2)}},\quad
 -\omega''=\frac{s c^2\sin(\theta/2)}
 {2(1-b\sin^2(\theta/2))^{3/2}} .
$$

只需 $x\ge0$。将正弦余弦之积拆成两相位 $x\omega\pm N\theta$ 各半。若相位导数单调且绝对值至少 $k>0$，区间上不带权积分的模至多 $2/k$。这是对 $1/(i\phi')$ 分部积分后用同号单调性得到的。非负递增权可分解成后缀区间指示函数的非负组合，界乘以权的最大值即可。

加号相位由此至多 $2W/N$。当 $x\le N/(2s)$，减号相位至多 $4W/N$。否则设 $p=x\omega'-N$，由导数式有
$$
 w_h\le \frac{4W}{cN}|p'|.
$$
在 $|p|\le\beta$ 上积分绝对值至多 $8W\beta/(cN)$。余下至多两段，共至多 $4W/\beta$。取 $\beta=\sqrt{cN/2}$，减号相位至多 $8\sqrt2\,W/\sqrt{cN}$。计入拆分的 $1/2$，
$$
 \|I\|_\infty\le L_B/\sqrt N,\qquad
 \lambda=\frac{\sqrt N}{2L_B}
$$
使 $0\le f_1,f_2\le1$ 在整个实平面成立。使用的是全轴估计，不能用有限网格最大值替代。平方根放大来自振荡抵消，单用谱总变差核算会损失这个因子。

## 3　精确正积分

代 $z=\tanh(u/2)$ 可直接积分得
$$
 \frac{\omega}{\sin\omega}=\int_0^\infty\frac{du}{\cosh u+\cos\omega}.
$$
分母以 $\cosh u+\cos B>0$ 控制，可交换积分。令 $\cosh\gamma=(\cosh u+a)/b$，$\gamma_0=\gamma(0)=\log(1/r)$。在内层用
$$
 \frac{1-y}{\cosh\gamma+y}=\frac{1+\cosh\gamma}{\cosh\gamma+y}-1 .
$$
常数项因 $N\ge1$ 消失。将 $(\cosh\gamma+\cos\theta)^{-1}$ 展开为公比 $-e^{-\gamma}$ 的两侧几何级数，得
$$
 (-1)^N J_N=\frac\pi b\int_0^\infty
  \frac{1+\cosh\gamma}{\sinh\gamma}e^{-N\gamma}\,du>0.
$$
再用 $\sinh u\,du=b\sinh\gamma\,d\gamma$、$\cosh u+1=b(1+\cosh\gamma)$，换元 $y=e^{-(\gamma-\gamma_0)}$，得到
$$
 \boxed{\displaystyle
 |J_N|=\frac\pi b r^N \int_0^1
       y^{N-1}(1-y)^{-1/2}\,
       \frac{1+r y}{\sqrt{1-r^2 y}}\,dy .} \tag{1}
$$

记 $g(y)=(1+r y)/\sqrt{1-r^2 y}$，则 $1\le g(y)\le1/\sqrt c$。标准 Beta 积分 $\mathcal B_N=\int_0^1 y^{N-1}(1-y)^{-1/2}dy$ 可直接递推，$\mathcal B_1=2,\ \mathcal B_{N+1}/\mathcal B_N=N/(N+1/2)$。且 $\mathcal B_N\ge\sqrt{\pi/N}$，由 $\Gamma(N+1/2)^2\le\Gamma(N)\Gamma(N+1)$（积分 Cauchy–Schwarz）即得。于是对所有 $R\ge1$
$$
 \boxed{\displaystyle
 M_R\ge\frac{\pi^{3/2}\alpha r}{2b L_B}\,r^R .}
$$
这比首轮只对固定 $t$ 的下界强。它甚至不要求 $t$ 远离零，也不要求 $v$ 不随 $R$ 改变。

## 4　见证本身的次阶，不冒充最优常数

(1) 中归一化后的权为 $\mathrm{Beta}(N,1/2)$。其 $1-y$ 的前两矩为 $1/(2N+1),3/((2N+1)(2N+3))$。用 $g''$ 的最大值（在 1 处）得显式余项
$$
 0\le \frac{b|J_N|}{\pi r^N\mathcal B_N}-g(1)+\frac{g'(1)}{2N+1}
 \le \frac{3g''(1)}{2(2N+1)(2N+3)} .
$$
又 $\mathcal B_N=\sqrt{\pi/N}(1+1/(8N)+O(N^{-2}))$。例如上式的递推给 $\sqrt N\mathcal B_N$ 的相邻对数差为 $-1/(8N^2)+O(N^{-3})$，从无穷处求和即可。其极限为 $\sqrt\pi$，可在积分中代 $y=1-z/N$ 后用 $e^{-z/2}z^{-1/2}$ 控制。

故本页给定定标的可行导数绝对值为
$$
 \frac{\pi^{3/2}\alpha r}{2b L_B\sqrt c}\,r^R
 \left[1+\frac{3c^2-1}{16c\,N}+O_B(N^{-2})\right].
$$
在 $c=1/\sqrt3$ 时这一构造的一次修正恰好消失。非渐近界和首项都对全方向、全正步长一致。**没有证明**此首项是 $M_R$ 的最优常数，亦未从该式推出 $M_R/r^R$ 收敛。
