# R150 · 乘积、局部核和闭谱修复

[总体判定](README.md) · [下界独立重建](TESTS.md)。以下给出两个区间共用的复核。行号对应 [PRODUCT](../R146/PRODUCT.md)、[EXTEND](../R146/EXTEND.md)、[POSITIVE](../R146/POSITIVE.md) 和 [GAP](../R146/GAP.md) 在基线 `1ad8241` 的版本。

## 1　连续势的实变量复算

记 $\ell=\log\log R,\ L=\pi/2,\ \kappa=1/L,\ \delta=t/R,\ d=\delta A/\ell$。设 $z=A\tanh u,\ u=x+iy,\ |y|<L$。取实轴正支 $S=\operatorname{sech}u$。从分母 $\cosh^2 x-\sin^2 y$ 消去 $\cosh x-|\sin y|$ 得

$$
 \Re S-|\Im\tanh u|=\frac{\cos y}{\cosh x+|\sin y|}\ge0.
$$

令 $g_y(x)=-\log|\tanh((x+iy)/2)|$，$P=g_y*p$，$C=d\Re S+P$。对 $0<y<L$ 有 $-\partial_y g_y(x)=\cosh x\sin y/(\sinh^2 x+\sin^2 y)$。令 $v=\sinh x$ 可得其积分为 $\pi$，故 $\int g_y=\pi(L-|y|)$。这一步同时给出非负核差 $g_0-g_y$ 的总质量 $\pi|y|$。

**检查 PRODUCT 38–59 的根式和支路。** 取 $b=\sqrt{1-a^2}$，密度

$$
 p_a(v)=\frac d\pi |\tanh v|\sqrt{(\tanh^2 v-a^2)_+}.
$$

实轴上配对 $\pm v$，以 $w=\operatorname{sech}x$、$r=\operatorname{sech}v$ 换元。因 $\tanh((x-v)/2)\tanh((x+v)/2)=(\cosh x-\cosh v)/(\cosh x+\cosh v)$，得

$$
 P(w)=\frac d\pi\int_0^b\sqrt{b^2-r^2}
                 \log\left|\frac{w+r}{w-r}\right|\frac{dr}{r}.
$$

无需在割线上延拓反余弦。对 $0<w\ne b$，在积分内部奇点附近先减去光滑权重在 $r=w$ 处的常数，常数部分直接积分求导，余项的奇性可积，给出

$$
 P'(w)=-\frac{2d}{\pi}\operatorname{PV}\int_0^b
                \frac{\sqrt{b^2-r^2}}{w^2-r^2}\,dr .
$$

代入 $r=b\sin\theta$，再取 $q=\tan\theta$，主值积分为

$$
 \frac{\pi}{2}+(b^2-w^2)\operatorname{PV}
       \int_0^\infty\frac{dq}{w^2+(w^2-b^2)q^2}.
$$

当 $w<b$，末项积分由对数原函数在两端作差为零。光滑换元将原来的对称截口变为两侧长度比趋于 1 的截口，不产生额外常数。当 $w>b$，积分为 $\pi/(2w\sqrt{w^2-b^2})$。故 $C(w)=dw+P(w)$ 的导数在 $w<b$ 为零，在 $w>b$ 为 $d\sqrt{w^2-b^2}/w$。用 $x\to+\infty$ 时平移后密度趋于 $db/\pi$ 和 $g_0\in L^1$ 得 $C(0+)=Ldb$。卷积连续，积分可跨 $w=b$。因此

$$
 D=Ldb,\qquad
 C(w)=D+d\int_b^{\max(w,b)}\frac{\sqrt{r^2-b^2}}r\,dr,\qquad
 F=C(1)=d(a+b\arccos a).
$$

实零点所在支撑上 $C=D$，中心增量 $\Lambda=F-D=d(a-b\arcsin a)$。固定 $a>0$ 时中心的一阶导数为零，$C(\operatorname{sech}x)=F+O(x^2)$。这给出缺口下界需要的二次损失。

**独立检查 PRODUCT 61–72。** 在正密度情形 $p=(\alpha-d\operatorname{sech}^2 v)/\pi$，$\alpha>d$。可完全绕开上面的根式计算。对 $I=g_y*\operatorname{sech}^2$，上边值为零，下边法向导数为 $-\pi\operatorname{sech}^2 x$，因为代换 $v=\sinh x$ 后的导数核是总质量 $\pi$ 的逼近恒等。函数

$$
 I_*(x,y)=\pi\Re(\operatorname{sech}u+i\tanh u)
         =\frac{\pi\cos y}{\cosh x+\sin y}
$$

有同样的混合边值。两者在上半条带调和有界，差沿实轴偶反射，在上下边界为零。以 $\varepsilon\cosh(\lambda x)\cos(\lambda y)$、$0<\lambda<1$ 作屏障可证差为零。因此 $D=L\alpha$，$\phi(u)=\alpha u-d\tanh u$，在 $0\le y<L$ 上有 $C=D-\Im\phi$，实轴上正好等于 D。这里未假设整条带内 $\Im\phi$ 同号。实际上 $\alpha y-d\tan y$ 在上半条带内还有零点，直接拿 $\sin(\ell\phi)$ 当全域分母会漏极点。

## 2　离散乘积与删点风险

按 PRODUCT 76–97 的累计质量取节点 $v_j$。记

$$
 J(u)=e^{-d\ell S}\prod_j \sigma_j\tanh((u-v_j)/2),
$$

各尾符号 $\sigma_j$ 使因子趋于 1。两类密度在无穷远均趋正，且有统一上界。实节点无有限聚点，最小间隔至少为 $1/(\ell\|p\|_\infty)$。在缺口内避开累计质量 0 的节点。因子偏离 1 的尾和在紧集上一致收敛，$\tanh$ 的非实极点都在所用条带之外。乘积无额外零点，在有限的条带边界处也有界连续。$e^{-d\ell S}$ 在 $u=\pm iL$ 有特殊行为，这两点对应 $z$ 的无穷远，不能当作有限连续边值。对有限外实轴点 $|z|>A$，对应边界实部非零，故无此问题。

任一区间的计数误差至多 2。对以 x 为中心对称递减的非负核，逐层积分超水平集，点和与质量积分的差至多为 2 倍峰值。删除任意一个因子后改成 3 倍即可。取 $g_y$，在 $|y|\ge1/\ell$ 上误差 $O(\log\ell)$，在 $|y|=L-1/\ell$ 上为 $O(1)$。在 $|y|\le1/\ell$ 由核单调性及 $\int(g_0-g_{1/\ell})=\pi/\ell$ 得

$$
 \log(1/|J(x+iy)|)\ge \ell C(x,0)-O(\log\ell).
$$

若距离所有实节点至少 $\eta/\ell$（指实部距离），截平 $g_0$ 的尖端可得反向界，因 $\ell\int_0^{\eta/\ell}\log((\eta/\ell)/s)\,ds=O(1)$。对删点乘积 $J_{-j}$，距离条件只须针对其余节点。特别地

$$
 |J'(v_j)|=\tfrac12 |J_{-j}(v_j)|
            =\exp(-\ell C(v_j,0)+O(\log\ell)).
$$

以上误差一致，不要求缺口边缘有密度下界。下界重建只需这些粗估计，见 [TESTS](TESTS.md)。

## 3　局部振幅的独立证明

正密度上界须保住加性 $o(1)$。只把逐项乘法误差界到 $O(1/\ell)$ 再乘上整个调和和，会留下 $O(\log R/\ell)$，不足以证明结论。以下独立证明 PRODUCT 101–120 的可微误差，绕过对数奇核的 Fourier 系数渐近。

固定 $\alpha-d$ 有正下界，取充分小的固定 $y_0>0$，使 $0<|y|\le y_0$ 时

$$
 |\Im\phi(x+iy)|\ge m|y|,\qquad
 \operatorname{sgn}\Im\phi(x+iy)=\operatorname{sgn}y
$$

对某个 $m>0$ 一致成立。这由 $|\Im\tanh(x+iy)|\le\tan |y|$ 得到。对于节点 $\phi(v_j)=r+j\pi/\ell$，在这个窄条带比较

$$
 Q_0(u)=\frac{J(u)}{2e^{-D\ell}\sin(\ell(\phi(u)-r))}.
$$

两函数在实轴零点简单且相同，条带内没有别的零点。故 $H=\log|Q_0|$ 调和。在 $y=y_0$ 令 $X=\phi^{-1}$ 为实轴逆映射，考虑 $G(w)=g_{y_0}(x-X(w))$。实轴上 $X',1/X',X''$ 一致有界，核的一、二阶导数绝对可积，所以 $\int|G''(w)|\,dw=O(1)$。在格距 $h=\pi/\ell$ 的每个小区间用中点求积并累加，有

$$
 \left|\sum_j G(r+jh)-h^{-1}\int G\right|
 \le O(h)\int|G''|=O(\ell^{-1}).
$$

换回 v 得 $\log|J|=-\ell(D-\Im\phi)+O(1/\ell)$。又 $\log|2\sin(\ell(\phi-r))|=\ell\Im\phi+O(e^{-2m\ell y_0})$，故上下两边均有 $|H|=O(1/\ell)$。

取实部趋于正负无穷、满足 $\ell(\phi(x)-r)\in\pi(\mathbb Z+1/2)$ 的竖边，距实节点至少常数乘 $1/\ell$。在 $|y|\le1/\ell$，实相位移动至多 $O(1/\ell)$，其余高度用 $|\sin z|\ge\sinh|\Im z|$。第 2 节估计给两竖边 $|H|=O(\ell)$，与竖边位置无关。固定 $\ell$，用第 1 节屏障送竖边至无穷，再取屏障系数趋零。得到整个窄带 $|H|=O(1/\ell)$，调和内梯度估计又给 $|H_x(x,0)|=O(1/\ell)$。实轴比值为实、无零且定号。这就是原稿的振幅公式，因 $\phi'$ 有正下界，换到 $s=\phi(x)$ 坐标仍保留导数界。

## 4　上界与闭频带的逐项核验

**正密度核。** 取 $A=(1+\epsilon)R$，$(1+\epsilon)c<\alpha<\kappa$。每个 n 单独取 $v=\operatorname{artanh}(n/A)$、$r=\phi(v)$。按 POSITIVE 9–21 取 $H_n$，等于将 $J$ 删除 v 处的实零因子，再除以该删点乘积在 v 的值。删掉的是整项 $\tanh((u-v)/2)$，导数的 $1/2$ 正好解释原式的 2。第 3 节给

$$
 |H_n(z)|\le K e^{-\delta|\Im z|},\qquad K=O(e^{D\ell}/\ell)=o(\log R).
$$

在 $|x|\le(1+\epsilon/2)R$，写 $u=\operatorname{artanh}(x/A)$，$\Phi(x)=\ell\phi(u)$。恰有

$$
 H_n(x)=\operatorname{sinc}(\Phi(x)-\Phi(n))
 \frac{\phi(u)-\phi(v)}{2\phi'(v)\tanh((u-v)/2)}
       \exp(H(u,0)-H(v,0)),\qquad \operatorname{sinc}(s)=\frac{\sin s}s .
$$

后两因子之积在对角为 1，偏差至多 $C_\epsilon|x-n|/R$。这里振幅虽因 n 改变，比较在同一 n 内完成，常数与相位平移无关。

令 $D_0=R/\ell,\ M=\ell^{1/4}$。内段有 $\Phi'\asymp 1/D_0,\ |\Phi''|=O(\ell/R^2)$。在距 x 不超过 $M D_0$ 时，先用外层基数核的倒距离界消掉 $|x-n|$，故两因子的总误差至多 $O(M/\ell)$。将相位差换成 $\pi(x-n)/N_x$，$N_x=\lceil\pi/\Phi'(x)\rceil$，按 Taylor 余项和斜率取整总损失 $O(M^2/\ell+M\ell/R)$。其余项的行和至多 $O(1/M)$。这与 POSITIVE 22–35 的尺度一致。补全绝对和只在比较时使用，实际函数不因估值点而换核。

[R136/cardinal.tex](../R136/cardinal.tex) 第 8–56 行和 [R143/main.tex](../R143/main.tex) 第 87–123 行的双 sinc 常数可直接重核。按模 N 分组得 $\sin(\pi x)N^{-1}\sum_{j=0}^{N-1}\csc(\pi(j+x)/N)$，$0<x<1$。以半格为中心展开，指数系数为 $1/(N\cos(k\pi/(2N)))>0$，$|k|\le N-1$ 且奇偶同 $N-1$，故最大值在半格。余割扣去 $1/(\pi v)+1/(\pi(1-v))$ 的积分为 $\kappa\log(2/\pi)$，两端调和和贡献 $\kappa(\log N+\gamma+2\log 2)+o(1)$。代入 $N_x$，用 $\Phi'(x)\ge\Phi'(0)$，得 $H_R-\kappa\log(\alpha/(1+\epsilon)-t/\ell)+o(1)$。此处 $H_R=\kappa(\log(R/\ell)+\gamma+\log8)$。

**中心缺口核。** GAP 23–37 取 $a>a_*$，$F((1+\epsilon)c,a)<1$。对每个 n 先选定相位使节点避开 v，$\theta$ 的选择仅依赖几何参数和 n，与样本值无关。取 $H_n(z)=J(u)/J(v)$，第 2 节给 $K=\exp(F\ell+O(\log\ell))=o(\log R)$。可用实轴删点估计独立验证核心局部导数界。把指数项和各因子分别求导，得

$$
 |J'(x)|\le d\ell |J(x)|+
 \tfrac12\sum_j \operatorname{sech}^2((x-v_j)/2)|J_{-j}(x)|
 \le \ell^{O(1)}e^{-D\ell}.
$$

末和的权重总量 $O(\ell)$，每个删点乘积均受同一上界。这避免了在退化边缘要求点距上界。换回物理坐标后 $|H_n'|\le R^{-1}\ell^{O(1)}e^{(F-D)\ell}$，于是逐项用 $H_n(n)=1$ 消去倒距离，整行相对于原基数和只增加 $\ell^{O(1)} e^{\Lambda\ell}$。固定 $\epsilon$ 时外区成本 $o(\log R)$。先选 a 再选 $\epsilon$，可让 $\Lambda<s$，对每个固定 $s>\lambda$ 都得到所需上界。

**为何上述局部核真能落回闭频带。** EXTEND 23–41 的高风险在正负号和端点。令 $G=\sum f_n\operatorname{sinc}(\pi(x-n))$，$a_n=(-1)^nf_n$，定义

$$
 Q(z)=\pi^{-1}\sum_n a_n(1-H_n(z))/(z-n).
$$

内侧实部 $|\Re z|\le(1+3\epsilon/4)R$，用半径 $\epsilon R/8$ 的圆和线段 Cauchy 估计得 $|Q|+R|Q'|=O_\epsilon(K)$。外侧所有分母均离零至少 $\epsilon R/2$，故全域 $|Q|=O_\epsilon(K)$。极点由归一化消去。以下只取下侧边界 $Q_-$。

在 $y<0$ 有 $(x+iy)^{-1}=i\int_{-\infty}^0 e^{ix\xi-y\xi}d\xi$。因此按 $e^{-ix\xi}$ 约定，$1/(\pi(x-i0))$ 的谱为 $2i\,{\bf1}_{\xi<0}$，包含主值与原点集中项共同给出的结果。另一方面，$\sum_n a_n H_n(z)/(\pi(z-n))$ 的下边界分布存在，因为它等于已知的有极点项减去有界 Q。对紧支于 $(-\delta,\infty)$ 的测试移线至 $-iY$，两次分部积分给测试变换的 $L^1$ 界 $O((1+Y)^2 e^{(\delta-\xi_0)Y})$，$\xi_0>0$。被测函数为 $O_R(e^{-\delta Y}/Y)$。固定负高度先去掉竖边，再取边界及远端极限。这一项的谱完全在 $(-\infty,-\delta]$。

取实偶 Schwartz 核 $\psi$，$\widehat\psi=1$ 在 $[-1/2,1/2]$，支撑在 $[-1,1]$。对 $W=\Im(e^{i\pi x}(\psi*Q_-)(x))$，在整个开集 $\xi>\pi-\delta$ 上有

$$
 \widehat W(\xi)={\bf1}_{\xi<\pi}\sum_n f_n e^{-in\xi}=\widehat G(\xi).
$$

这里 $\delta<1/2$，调制将 $(-1)^n$ 抵消，取虚部消掉 $2i$，反射谱不进入正端。等式是开集上的分布恒等式，包括 $\pi$ 的邻域，不能只检查几乎处处的函数值。实值性给负端。因此 $E_0 f=G-W$ 落在目标闭带。平顶核不可任意换成质量一的核。

内段 $\psi*Q_-=Q+O_\epsilon(K/R)$，来自一阶绝对矩与远尾。故 $E_0$ 与所需局部和一致到 $o(1)$。外段基数和 $O_\epsilon(1)$，加上 $O_\epsilon(K)=o(\log R)$。样点处局部卷积为实，调制因子为实，剩余 $|W(n)|=O_{\epsilon,j}(K R^{-j})$ 对任意固定 j 成立。设 $T$ 为取样，$\|TE_0-I\|=O_\epsilon(KR^{-2})$。使用同一闭带内的 $E=E_0(TE_0)^{-1}$ 后改动至多 $O_\epsilon((\log R) K/R^2)=o(1)$。这里不能直接加回带宽 $\pi$ 的基数和。

**退化参数的附加核对。** [R146 概述](../R146/README.md) 第 40 行仅对 $t=\kappa\ell$ 取 $\epsilon=1/\ell,\ a=\ell^{-1/3}$。由 $F=d(a+b\arccos a)$ 展开确有 $F=1-\tfrac12\ell^{-2/3}+O(\ell^{-1})$，$\Lambda=O(1/\ell)$。删点估计只需计数差与密度上界，故实导数多出的 $\ell$ 倍可吸收。Cauchy 内圆缩到 $R/(8\ell)$，核尾距至少 $R/(4\ell)$，全轴 Q 界至多 $O(\ell K)$，其内段导数至多 $O(\ell^2K/R)$。因 $\ell K=e^\ell\exp(-\tfrac12\ell^{1/3}+O(\log\ell))=o(\log R)$，该多项式上界可保留。这里没有得到对所有 $t/\ell\to\kappa$ 序列统一的多项式界。
