# R066　附加问题：两方向强制使用同一场

本项为预登记后探索，不参与[双场主命题](README.md)的证明。保留闭圆盘、方窗和 $0<t<1/2$。改为 $f_1=f_2$，仅要求 $A(n+tv)=A(n-tv)$。记新极值为 $S_R$，一维时令 $\delta=0$，二维时 $\delta=|v_1v_2|$。结论为
$$
 S_R\asymp_B t^2 r^R\left(\frac1R+\frac{\delta}{\sqrt R}\right)
 \qquad (R\ge1),\qquad r=\tan^2(B/4).
$$
常数在上述位移和方向内一致。轴向与固定非轴向的幂次不同，过渡尺度为 $\delta\asymp R^{-1/2}$。这里只对同一个 $t$ 要求两方向共场，允许随着 $R,t,v$ 换场。

## 一、同场的特殊乘子

用 [UPPER](UPPER.md) 的合成约定。令 $W=[A(\cdot+tv)-A(\cdot-tv)]/t$，则 $W$ 在窗内为零且一致有界。记
$$
 G_t(z)=\frac{tz/(2\sin(tz))-1/2}{t^2},\qquad G_0(z)=z^2/12 .
$$
这是偶函数族，在需要的复矩形上，包括 $t=0$，一致解析有界。因常数倍 $W$ 在原点为零，只需逼近 $G_t(v\cdot\xi)$ 再乘 $t^2$。二维分为双偶部分与双奇部分，后者在除去 $\sin\xi_1\sin\xi_2$ 之前带有因子 $v_1v_2$。事实上独立变号取差等价于对两个缩放变量分别积分一次混合导数，除以 $v_1v_2$ 后仍有统一解析界。下文估双奇部分时先取出此因子，轴向时双奇部分恒零。

## 二、轴向下界

令 $u=\|v\|_\infty$，有向主坐标为 $x$，$h=tu$。取 [LOWER](LOWER.md) 中的 $\omega,b,c,H,L_B$，改用 $N=R+2$ 和一张物面
$$
 I(x)=\int_0^\pi\cos(N\theta)(1-\cos\theta)
 \frac{h\sin(x\omega)}{2\sin(h\omega)H(\omega)}\,d\theta .
$$
它的权等于主构造的 $w_h$ 乘 $h\sin\omega/[4\sin(h\omega/2)]$。后一个因子从 $1/2$ 起单调不增，由 $x\cot x$ 在 $(0,\pi)$ 上严格递减可知。原振荡估计对任意子区间同样成立，乘有界单调权后仍成立。故用 $\sqrt N/(2L_B)$ 定标加半亮合规。在正反移位之差中，剩下 $\cos(n\omega)(1-\cos\theta)$，次数至多 $R+1$，所以全部为零。

定标前原点导数除以 $u h^2$ 为
$$
 \int_0^\pi \cos(N\theta)(1-\cos\theta)G_h(\omega)\,d\theta .
$$
这是 $z=e^{i\theta}$ 下第 $N$ 个 Laurent 系数的 $\pi$ 倍。按 [UPPER](UPPER.md) 记 $\rho=1/r$，在 $z=-\rho$ 处记 $\zeta=1+z/\rho$。有
$$
 1+\cos\omega=2c\zeta+O_B(\zeta^2),\qquad
 \omega=\pi-2\sqrt c\,\zeta^{1/2}+O_B(\zeta^{3/2}).
$$
于是第一项非解析部分为 $-4\sqrt c\,G'_h(\pi)\zeta^{1/2}/b$。$G'_h$ 在 $[\,\pi/\sqrt2,\pi\,]$ 一致正，用 $\sin y-y\cos y>0$ 于 $0<y<\pi$ 及 $h=0$ 的极限即可。扣除此项后割线两侧差为 $O_B(|\zeta|^{3/2})$，由同一割线积分得系数 $O_B(r^N N^{-5/2})$。用
$$
 [z^N]\zeta^{1/2}=(-1)^{N-1}r^N{2N\choose N}/(4^N(2N-1))
$$
可知积分为
$$
 (-1)^N \frac{2\sqrt{\pi c}}{b}G'_h(\pi) r^N N^{-3/2}(1+O_B(N^{-1})).
$$
所以同场下界至少为常数乘 $t^2 r^R/R$，方向可任取。

## 三、斜向下界

用置换与反射令 $v=(u,w)$，$u\ge w>0$。取 $N=R+2$，
$$
 \ell=B/(4\sqrt N),\quad p=\sqrt{B^2-\ell^2},\quad d_0=w\ell .
$$
本节把 $\omega,b,c,r$ 按 $p$ 计算，率记为 $r_p$。取
$$
 k_\pm=(\pm\omega,\ell),\quad z_\pm=\pm u\omega+d_0,\quad
 C(\omega)=\cos(d_0/u)-\cos\omega.
$$
谱全在闭圆盘内。记 $H_2(k)$ 为二维光学乘子。物面取下式再统一放大一个依 $B$ 而定的常数乘 $\sqrt N$，加上半亮，
$$
 I(X)=\int_0^\pi\cos(N\theta)
 \frac{(1-\cos\theta)C(\omega)}{\sin\omega}
 \left[
 \frac{t\sin(k_+\cdot X)}{2\sin(t z_+)H_2(k_+)}
 -\frac{t\sin(k_-\cdot X)}{2\sin(t z_-)H_2(k_-)}
 \right]d\theta .
$$
所有可去奇点取连续值。确实 $C(\omega)$ 含 $\omega^2-(d_0/u)^2$ 的解析因子，分别消去两个线性零点。除去共同的 $(1-\cos\theta)/\sin\omega$ 后，每个附加权及其一阶导数在全部参数上一致有界，包括 $t,w\downarrow0$，因为 $u\ge1/\sqrt2$ 且 $|tz_\pm|\le B/2$。共同因子为 $O_B(\theta)$，导数有界。按 [LOWER](LOWER.md) 的相位估计，外段可用有界总变差权分部积分，内段仍可用 $O_B(\theta)\le C_B|p_{\rm phase}'|/N$。故 $\|I\|_\infty=O_B(N^{-1/2})$。

两帧相减后正弦分母约去，余下 $\cos(k_+\cdot n)-\cos(k_-\cdot n)=-2\sin(n_1\omega)\sin(n_2\ell)$。$C$ 是 $\cos\theta$ 的一次式，故消去 $\sin\omega$ 后次数至多 $R+1$，全部正交。

定标前原点方向导数除以 $t^2 d_0$ 为
$$
 \int_0^\pi\cos(N\theta)\frac{(1-\cos\theta)C(\omega)}{\sin\omega}
 \frac{G_t(u\omega+d_0)-G_t(u\omega-d_0)}{d_0}\,d\theta .
$$
最后的差商是奇解析函数，在零处消去正弦零点，在 $\omega=\pi$ 一致正且远离零（$d_0\to0$ 时为 $2G'_t(u\pi)$）。$C(\pi)$ 一致正。按前节分支展开，此时首项是 $K\zeta^{-1/2}$，其中
$$
 K=\frac{C(\pi)}{b\sqrt c}
 \frac{G_t(u\pi+d_0)-G_t(u\pi-d_0)}{d_0}\asymp_B1 .
$$
余项的跳跃为 $O_B(|\zeta|^{1/2})$，故积分为 $(-1)^N\sqrt{\pi}K r_p^N N^{-1/2}(1+O_B(N^{-1}))$。曲线 $p$ 与 $B$ 仅差 $O_B(1/N)$，所以 $r_p^N\asymp_B r^R$。定标后得第二项下界 $c_B t^2 w r^R/\sqrt R$，与第一项取大就控制两项之和。大 $R$ 界可由窗口嵌套扩至 $R\ge1$，因为所需起点对 $t,v$ 一致。

## 四、同场上界的思路

双偶部分在任一坐标割线端点的跳跃从平方根起，给出每轴 $r^n/(n+1)^{3/2}$。用 [UPPER](UPPER.md) 的差分基底和尾项估计，得到 $O_B(r^R/R)$，一维到此结束。双奇部分若只用包围方形会损失 $R^{-1/2}$。下文证明可在圆盘上省回这个因子。关键是给横向逼近区间一个随纵频变化的小收缩，再把收缩带来的修正截到合法纵向次数。

以下写频率为 $(x,y)$，暂以 $B'>B$ 略扩频带，记 $b'=\sin^2(B'/2),r'=\tan^2(B'/4)$。所有常数对 $B'\downarrow B$ 局部一致。先把双奇项写为 $\sin x\sin y\,F(\cos x,\cos y)$，已取出 $v_1v_2$。对偶坐标，割线两侧 $F$ 分支由取 $\pi\pm i\lambda$ 给出，差为 $O(\lambda)$，$\lambda=O(\sqrt{|\zeta|})$。两偶坐标同时取跳跃时用混合导数得到两因子乘积。对奇坐标，除以正弦后最坏为 $O(|\zeta|^{-1/2})$。这说明前述双偶估计，并适用于下文双奇估计。

### 4.1　自适应的一轴尾项

取
$$
 b_y=b'-\epsilon(1-\cos y),\quad
 s_x=1+\frac{\cos x-1}{b_y},\quad
 r_y=\frac{1-\sqrt{1-b_y}}{1+\sqrt{1-b_y}} .
$$
$\epsilon>0$ 充分小且与 $R,B'$ 无关。由于 $z\mapsto\sin^2(\sqrt z/2)$ 在 $[0,B'^2]$ 的导数有正下界，$|x|^2+|y|^2\le B^2$ 时 $\sin^2(x/2)< b_y$，$|s_x|\le1$，且在闭谱球的开邻域也成立。固定一个光滑截断 $\chi(y)$，在 $[-B',B']$ 邻域为 1，支撑于 $(-\pi,\pi)$ 的固定紧集。该集上
$$
 0<b_y<1,\qquad r_y\le r'\exp(-\kappa y^2),\qquad
 |b_y'|+|r_y'|\le C|y|
$$
其中 $\kappa>0$。令
$$
 E_n(s)=\sum_{j=0}^4(-1)^j{4\choose j}T_{n-2j}(s),
$$
负下标取零。$n\ge8$ 时 $E_n(\cos\theta)=16\sin^4\theta\cos((n-4)\theta)$。两端函数及一阶导数为零，向外续零后对 $j=0,1,2$ 有 $\|E_n^{(j)}\|_\infty\le C(n+1)^j$，由 $\partial_s=-(\sin\theta)^{-1}\partial_\theta$ 直接得到。导数按弱导数理解。

以 $s_x$ 为自变量，对 $F(1-b_y+b_y s_x,\cos y)$ 展开 $E_n$ 级数，系数为
$$
 a_n(y)=\sum_{j\ge0}{j+3\choose3}\alpha_{n+2j}(y)
$$
其中 $\alpha$ 是普通 Chebyshev 系数。由割线积分及参数求导得
$$
 |a_n(y)|\le C r_y^n/\sqrt{n+1},\qquad
 |a_n'(y)|\le C(1+n|y|)r_y^n/\sqrt{n+1} . \tag{1}
$$
具体地，把单轴轮廓的外半径改为 $2/r_y$，在割线两侧和外圈代 $z=Z/r_y$，先提取 $r_y^n$。割线固定为 $[-2,-1]$。在 $Z=-1$ 附近，$1+\cos x$ 为 $(1+Z)$ 乘一个光滑非零因子，其参数导数仍含 $(1+Z)$。故取一次实参数导数后，割线两侧仍至多逆平方根，其余紧段及外圈的值和导数一致有界。积分得归一化普通系数及其参数导数均为 $O((n+1)^{-1/2})$。乘回 $r_y^n$ 再作几何加权后缀和即得 (1)。

取 $n\ge R\ge8$。第 $n$ 个延拓尾项为
$$
 g_n(x,y)=\chi(y)\sin y\, a_n(y)\,\sin x\, E_n(s_x).
$$
横轴只在 $|x|\le 2\arcsin\sqrt{b_y}$ 内使用，之外置零，故没有周期复制。由端点双零，弱混合导数无边界项。$|\partial_y s_x|+|\partial_x\partial_y s_x|\le C|y|$，从 (1) 和高斯型衰减得
$$
 \|\partial_x^i\partial_y^j g_n\|_2\le C(r')^n n^{-5/4+i+j/2},\qquad i,j\in\{0,1\}.
$$
例如不求导时，$n^{-1/2}$ 来自系数，$|y|$ 再给 $n^{-1/2}$，纵轴积分的平方根给 $n^{-1/4}$。纵向导数至多多付 $\sqrt n$，因为 $n|y|e^{-\kappa n y^2/2}=O(\sqrt n)$。使用 Plancherel 及权 $(1+X_1^2/n^2)(1+X_2^2/n)$ 的 Cauchy–Schwarz，逆变换 $L^1$ 范数至多 $C n^{3/4}(r')^n n^{-5/4}$。因此整条横向尾项可在谱球邻域用总变差 $O((r')^R/\sqrt R)$ 的测度表示。纵向对称。

### 4.2　为何两条尾项能同时采用

本步只讨论去掉 $\sin x\sin y$ 的 $F$，最后再乘回。记 $P_x,P_y$ 为固定 $b'$ 的两轴 $E_n$ 截断，保留 $n<R$，$P_x^\epsilon$ 为按 $b_y$ 截断，$P_y^\epsilon$ 相应定义。固定两轴截断交换。由恒等式
$$
 F=P_xP_y F+(I-P_x)F+(I-P_y)F-(I-P_x)(I-P_y)F ,
$$
只需对固定矩形多项式再加两项修正 $(P_x^\epsilon-P_x)F$ 和 $(P_y^\epsilon-P_y)F$，即可把两条单轴尾项都替成自适应尾项。固定双尾由乘积割线界为 $O((r')^{2R})$（按总变差估计）。唯一待证的是修正本身能截成双轴次数都小于 $R$ 的多项式，误差比 $(r')^R$ 指数更小。

处理横向修正 $D=(P_x^\epsilon-P_x)F$，它对 $\cos x$ 已是次数小于 $R$ 的多项式。对 $s_y^0=1+(\cos y-1)/b'$ 取一个固定的闭 Bernstein 椭圆，参数 $1<L<1/r$。在此椭圆内，$b_y=b'-\epsilon b'(1-s_y^0)$ 是小的复扰动。固定 $1<\lambda<1/r$ 和 $\mu>1$，使 $\mu/(\lambda L)<r$，例如先固定 $L$ 再使 $\lambda$ 充分接近 $1/r$、$\mu$ 充分接近 1。当 $\epsilon=0,B'=B$ 时，两个自变量分别在参数 $\lambda,L$ 的闭椭圆内，$F$ 在其乘积邻域解析且一致有界。取足够小的 $\epsilon$ 和 $B'-B$，在映射 $\cos x=1-b_y+b_y s_x$ 后仍成立。这只用紧集与割线的正距离。故普通及 $E_n$ 系数沿横轴均为 $O(\lambda^{-n})$。对所有实 $|x|\le B'$，变换后的 $s_x$ 落入参数 $\mu$ 的椭圆内，$|E_n|\le C\mu^n$。因此两种展开的尾和在该实横区间与复纵椭圆的乘积上都是 $O((\mu/\lambda)^R)$，两者之差 $D$ 亦然。这里使用了 $\mu<\lambda$，由 $\mu/(\lambda L)<r<1/L$ 保证。

对 $D$ 按普通纵向 Chebyshev 级数截断，舍去的 $m\ge R$ 项系数在实横区间上一致为 $O((\mu/\lambda)^R L^{-m})$。每个系数是横向次数 $<R$ 的多项式，再按固定横向普通基展开不会使单个系数界增大超过两倍。单轴普通 $T_k$ 可按 [UPPER](UPPER.md) 拆成至多 $k+1$ 个差分基元，延拓总变差 $O((k+1)^{3/2})$。故全部修正截断误差的延拓总变差至多
$$
 C(1+R)^4\left(\frac{\mu}{\lambda L}\right)^R=o_B(r^R/\sqrt R).
$$
纵向同理。取回正弦不会增加总变差，截断多项式仍只使用窗内样本。用 [UPPER](UPPER.md) 第 4 节的分布谱截断，再令 $B'\downarrow B$，即得双奇项的 $O_B(\delta r^R/\sqrt R)$ 界。合并两种奇偶项并乘回 $t^2$ 完成证明。有限个小 $R$ 可直接用乘子的固定光滑截断控制为 $O_B(t^2)$。

这里的角向差异依赖**闭圆盘**允许的横向频带随另一轴频率收缩。把同场问题换成独立矩形频带，不能直接沿用第 4 节的改善。
