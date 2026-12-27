# 条带乘积及其可用估计

[目标与结论](README.md) · [正密度区](POSITIVE.md) · [中心缺口区](GAP.md)

记 $L=\pi/2,\ \kappa=1/L,\ \ell=\log\log R,\ \delta=t/R$。令 $A\asymp R$、
$d=\delta A/\ell$，本页 d 为标量。自变量和割口为
$$
u=\operatorname{artanh}(z/A),\quad z=A\tanh u,\quad
|\Im u|<L,\quad S=\operatorname{sech}u=\sqrt{1-(z/A)^2}.
$$
平方根在零点取正值。写 $u=x+iy$，直接计算得
$$
\Re S-|\Im\tanh u|=\frac{\cos y}{\cosh x+|\sin y|}\ge0.
\tag{1}
$$
因而 $\exp(-d\ell S)$ 在上下两半平面都具有所需的 $e^{-\delta|\Im z|}$ 衰减。

## 1. 连续势

记 $g_y(x)=-\log|\tanh((x+iy)/2)|$。它非负、关于 x 偶对称，随 $|x|$ 及 $|y|$ 递减，在 $|y|=L$ 为零。由
$$
g_y(x)=\tfrac12\log\frac{\cosh x+\cos y}{\cosh x-\cos y}
$$
可见 $g_0$ 在零点只有可积对数奇性，在无穷远指数衰减。对 $0<y<L$ 在积分号下求导，换元 $v=\sinh x$，给出
$$
\frac{d}{dy}\int_{\mathbb R}g_y(x)\,dx
=-\int_{\mathbb R}\frac{\sin y}{v^2+\sin^2 y}\,dv=-\pi .
$$
于是积分为 $\pi(L-|y|)$。给定非负有界密度 p，写
$$
P_p(x,y)=\int_{\mathbb R} g_y(x-v)p(v)\,dv,\qquad
C_p(x,y)=d\Re\operatorname{sech}(x+iy)+P_p(x,y).
$$
这给出 $0\le P_p(x,0)-P_p(x,y)\le \pi\|p\|_\infty |y|$，并且 $P_p(x,L-1/\ell)=O(1/\ell)$。

考察两种 p，参数在下文指定范围内固定或趋于内点。

**有中心缺口的密度。** 设 $0\le a<1,\ b=\sqrt{1-a^2}$，
$$
p_a(v)=\frac d\pi|\tanh v|\sqrt{(\tanh^2v-a^2)_+},\quad
D=Ldb,\quad \Lambda=d(a-b\arcsin a).
\tag{2}
$$
令 $w=\operatorname{sech}x$。则
$$
C_{p_a}(x,0)=D+
\begin{cases}
0,& w\le b,\\
d\{\sqrt{w^2-b^2}-b\arccos(b/w)\},&w>b .
\end{cases}
\tag{3}
$$
它在 $|\tanh x|\ge a$ 上等于 D，最大值为中心的 $D+\Lambda$。

为核算 (3)，将 v 和 $-v$ 配对。两项核之和为 $\log|(w+s)/(w-s)|$，$s=\operatorname{sech}v$。故势是
$$
\frac d\pi\int_0^b\sqrt{b^2-s^2}\log\left|\frac{w+s}{w-s}\right|\frac{ds}{s}.
$$
对 $w>b$ 求导得 $-d(1-\sqrt{w^2-b^2}/w)$。这里代入 $s=b\sin\theta$，再用 $\tan\theta$ 积分即可。势在 $w\to+\infty$ 时趋零，因此等于 $d(Lb-w+\sqrt{w^2-b^2}-b\arccos(b/w))$。先把对数取为从 $w>b$ 出发的解析支，在右半平面避开 $(0,b]$ 延拓，再取实部的单侧极限。内点的对数奇性可以局部积分，端点也连续。$0<w<b$ 时根式和反余弦均为纯虚，得 (3)。

**全实轴正密度。** 设 $\alpha>d$，令
$$
\phi(v)=\alpha v-d\tanh v,\quad
p(v)=\phi'(v)/\pi=(\alpha-d)/\pi+p_0(v),\quad D=L\alpha .
\tag{4}
$$
由 (3) 的 $a=0$ 情形与常数密度积分，实轴上 $C_p(x,0)=D$。在 $0<y<L$ 上还有
$$
C_p(x,y)=D-\Im\phi(x+iy).
\tag{5}
$$
事实上减去 $d\Re S$ 后，右侧为 $\alpha(L-y)-d\cos y/(\cosh x+\sin y)$，是有界调和函数，实边与 P 一致，上边均为零。此类解唯一。例如对有界差函数使用矩形最大值原理，取屏障 $\epsilon\cosh(\lambda x)\cos(\lambda y)$，$0<\lambda<1$，先让矩形扩张再令 $\epsilon$ 下降到零。

## 2. 离散化及边界上的控制

用实节点 $v_j$ 把累计质量 $\ell\int_0^{v_j}p(v)\,dv$ 依次取成 $j+\theta$，$j\in\mathbb Z$。在 (2) 的非空缺口情形禁止 $j+\theta=0$。任一区间的实际点数与积分质量之差至多 2。相邻点间距至少 $1/(\ell\|p\|_\infty)$。令
$$
B(u)=\prod_j \pm\tanh((u-v_j)/2),\qquad
J(u)=e^{-d\ell\operatorname{sech}u} B(u).
$$
每个尾因子取趋于一的实符号。两尾节点至少线性远离原点，乘积局部一致收敛，在有限边界点也可连续延拓。只有上述简单实零点，$|B|\le1$。下文 $\log(1/|J|)$ 在零点取正无穷。

- 当 $1/\ell\le |y|<L$，分部求和及核的总变差 $2g_y(0)$ 给出
  $$
  \log(1/|J(x+iy)|)=\ell C_p(x,y)+O(1+g_y(0)).
  \tag{6}
  $$
  在 $|y|=L-1/\ell$ 误差 $O(1)$，在 $|y|=1/\ell$ 为 $O(\log\ell)$。
- 当 $|y|\le1/\ell$，用核随 $|y|$ 递减及上面的积分差，上式左端至少为 $\ell C_p(x,0)-O(\log\ell)$。若实部距全部点至少 $\eta/\ell$（固定 $\eta>0$），反向也成立。确实，可将 $g_0$ 在 $|x|<\eta/\ell$ 截平，点和不变，积分乘 $\ell$ 后只变 $O(1)$，总变差 $O(\log\ell)$。此处 $\Re S$ 在窄带内的一阶导数一致有界。
- 在节点 $v_j$ 删掉自身的因子，完全相同的截平估计适用，删点引起的计数差仍有界。因此
  $$
  \log(1/|J'(v_j)|)=\ell C_p(v_j,0)+O(\log\ell).
  \tag{7}
  $$
  删掉的因子在零点的导数绝对值为 $1/2$。

这些界对平移参数一致。特别地 (2) 下可为每个实数 r 选 $\theta$，使节点距 r 至少 $\eta/\ell$。只需在模一圆周上避开零和 $\ell\int_0^r p$ 各自的半径 $1/8$ 邻域。

## 3. 正密度下的局部精度

对 (4) 取 $\phi(v_j)=r+jh$，$h=\pi/\ell$。在整条实轴上有实函数 E 满足
$$
J(x)=\pm 2e^{-D\ell-E(s)}\sin(\ell(s-r)),\qquad
s=\phi(x),\qquad \|E\|_\infty+\|E'\|_\infty=O(1/\ell).
\tag{8}
$$
符号是公共的。只要求 $\alpha-d$ 有固定正下界，常数不要求在退化时一致。

为证明，记 $X=\phi^{-1}$。在求和坐标中减去等距格上的对数奇性，
$$
H(s,w)=g_0(X(s)-X(w))-g_0(s-w).
$$
因 X 的一阶导数上下均有正常数界、各高阶导数有界，差商 $(X(s)-X(w))/(s-w)$ 正且光滑。故 H 在对角光滑，在离开对角后连同各固定阶导数指数衰减。对 H 和 $\partial_s H$ 分别在每个格点的中心小区间用带积分余项的泰勒式，求和与积分除以 h 的差均为 $O(h)$，界为常数乘 $h\int|\partial_w^2 H|dw$ 及其相应导数版本。

等距格部分满足
$$
\sum_j g_0(s-r-jh)
=\frac{\pi L}{h}-\log|2\sin(\pi(s-r)/h)|+O_{C^1}(h^2).
$$
这里的余项是去奇后的光滑差。确实，对 $\xi>0$ 分部积分得 $\xi\widehat g_0(\xi)=2\int_0^\infty\sin(\xi x)/\sinh x\,dx$。减去 $1/x$ 后的核在原点为光滑奇函数，正阶导数可积，反复分部积分任意多次。$1/x$ 那项乘二的积分为 $\pi$，可加 $e^{-\epsilon x}$ 后积分再取极限。故非零周期系数 $h^{-1}\widehat g_0(2\pi j/h)$ 与 $1/(2|j|)$ 之差为 $O(h^4/|j|^5)$。主系数对应负对数正弦，由 $-\log(1-z)$ 的幂级数取径向极限即得。常数项由第 1 节给出。合并两部分、用 $dw=\phi'(v)dv$ 及 $C_p(x,0)=D$，得到 (8) 的绝对值，简单零点两边同步换号。
