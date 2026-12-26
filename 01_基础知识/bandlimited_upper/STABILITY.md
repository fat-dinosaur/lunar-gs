# 稳定的有限窗预测与带噪方向证书

[模型与结论](README.md) · [可运行的排除检验](certificate.py) · [锐指数率](RATE.md)

这里优先控制噪声放大。常数只依赖带宽和维数，方向导数另有不可避免的 $1/t$。有限窗余量仍指数下降，本页不追求无噪的最优指数。

## 一　局部采样公式

记 $\operatorname{sinc}(u)=\sin(u)/u$，$\operatorname{sinc}(0)=1$，
$$
a_0=(\pi-B)/8,\quad \eta=3(\pi-B)/4,\quad r=R+1/2,
$$
$$
W_R(z)=\operatorname{sinc}^2(a_0 z)
\frac{\cos(\eta\sqrt{z^2-r^2})}{\cosh(\eta r)},
\qquad w_R(z)=\operatorname{sinc}(\pi z)W_R(z).
$$

余弦以偶次幂展开，根号不引入分支。在实轴内段 $|z|\le r$，商为双曲余弦之比，模至多 1。段外模至多 $1/\cosh(\eta r)$。$W_R(0)=1$。

对任意有界、带宽方盒 $[-B,B]^d$ 的连续场 H 和任意实数向量 x，有
$$
H(x)=\sum_{n\in\mathbb Z^d} H(n)\prod_{j=1}^d w_R(n_j-x_j).
\tag{1}
$$

说明如下。$W_R$ 的频谱支撑在 $[-(2a_0+\eta),2a_0+\eta]$。直接证明时，$z=s+\mathrm i y$ 满足
$|\Im\sqrt{z^2-r^2}|\le\sqrt{y^2+r^2}$，故余弦商模不超过 $e^{\eta|y|}$。sinc 平方模至多 $e^{2a_0|y|}\min(1,1/(a_0s)^2)$。将傅里叶积分路径上移或下移，再令高度趋于无穷即证支撑。将 H 乘 $\prod_j W_R(\cdot_j-x_j)$ 后，频域为紧支撑分布卷积，带宽方盒至多 $[-\pi,\pi]^d$。这个新函数属于 $L^1\cap L^2$。对其频谱作方盒上的正交傅里叶级数，再与指数函数配对，即得单位格 sinc 重建式。新函数在 x 的值恰为 H(x)，在 n 的值含有 W，因此得到 (1)。此处没有把 H 自身当作有限能量信号。

## 二　外部未知样本和内部噪声的代价

设 $\|x\|_\infty\le1/2$。令
$$
J_s=\max(s,\lceil 1/a_0\rceil),\qquad
P_s=\frac2\pi\left(\sum_{k=s+1}^{J_s}\frac1{k-1/2}+
\frac1{2a_0^2J_s^2}\right),
\qquad C=1+P_0,\quad T_R=\frac{P_R}{\cosh(\eta(R+1/2))}.
$$

在一维，第 k 对非中心样本的每个距离至少 $k-1/2$。先用 $1/(\pi|z|)$ 控制 sinc，再在远处多用 $1/(a_0z)^2$。由凸函数的中点不等式，$\sum_{k>J}(k-1/2)^{-3}\le1/(2J^2)$。全部权重的绝对值和至多 C，遗漏部分至多 $T_R$。多维用乘积及并集界，所有权重的和至多 $C^d$，窗外绝对值和至多

$$
V_R=dC^{d-1}T_R .
$$

于是若 H 全域模至多 1，已知样本模至多 $2\varepsilon$，便有
$|H(x)|\le2\varepsilon C^d+V_R$。
只要中心整数点周围有完整半窗 R，同样适用。固定 B 时 $V_R=O_B(e^{-\eta R}/(R+1)^2)$。当 B 接近 $\pi$ 时 C 和所需窗口都会增长。

## 三　用观测直接排除一个位移或一块区域

设 $Y_n,Z_0$ 是两帧观测，误差模逐点至多 $\varepsilon$。对于查询位置 $\|x\|_\infty\le1/2$，记
$$
p_n=\prod_jw_R(n_j-x_j),\qquad
\Phi_R(Y,x)=\tfrac12+\sum_{\|n\|_\infty\le R}p_n(Y_n-\tfrac12).
$$
将 (1) 用于光学场减半亮。若某可行位移 a 满足 $\|a-x\|_1\le\rho$，则
$$
\boxed{
|Z_0-\Phi_R(Y,x)|
\le \varepsilon(1+\sum_{\|n\|_\infty\le R}|p_n|)+V_R/2+\rho/2 .
}
\tag{2}
$$
最后一项用到各坐标偏导模至多 $K(0)<1/2$。前者由单峰偶核的总变差及减半亮得到。后者为 $2\Phi_{\rm normal}(2/3)-1<1/2$，对 $e^{-s^2/2}$ 从 0 到 $2/3$ 保留 $1-s^2/2+s^4/8$ 积分即足够。若严格违反，就排除整个 $\ell^1$ 球。一次满足必要条件不证明存在解。可在任意有边距的中心重复使用，也可对许多小区域取并。

**正例与噪声对手。** 取 $f=1/2+(1/2)\sin(\omega x_1),\ \omega=\pi/3$，真位移 $e_1/4$，要求 $B\ge\pi/3$。令 $A(x)=1/2+b\sin(\omega x_1)$，其中 $b=e^{-\pi^2/32}/(2\omega)$。首帧和次帧各受任意允许误差，竞争解释也可逐点使用同样预算。若 $\Delta=b\sin(\pi/12)$ 大于 $2\varepsilon(1+C^d)+V_R$，对任意可行 a 必有

$$
a_1 \ \ge\ \frac{\Delta-2\varepsilon(1+C^d)-V_R}{b\omega}>0 .
\tag{3}
$$

因为真实场和竞争场在首帧网格上差至多 $2\varepsilon$，所以查询点处场差至多 $2\varepsilon C^d+V_R$。次帧中心再加 $2\varepsilon$。由 $\sin(\omega a_1)$ 的符号及正半轴上界得到 (3)。该证明允许竞争场的频率、形状和方向任意变化。正弦只用来证明示例的观测有保证。实际检验器 (2) 不接收真实场。

## 四　窗宽无关的方向导数噪声系数

沿用[上界](RATE.md)的 D、E、u、t、v。写 $U(x)=E(x-u)-D(x-tv)=F(x+tv)-F(x-tv)$，有 $|U|\le1$。定义

$$
b_0=2/3,\qquad
\mathcal L H(x)=\frac{2H(x)-H(x+b_0v)-H(x-b_0v)}4,\qquad
\lambda=\sin^2(B/3)<3/4 .
$$

此处需要半径为 B 的**频谱球**，保证 $|\xi\cdot v|\le B$。下面说明 $\|\mathcal L H\|_\infty\le\lambda\|H\|_\infty$。对 $B<B'<\pi$ 令 $\alpha=B'b_0/2$，在 $x\in[-1,1]$ 上将 $\sin(\alpha x)$ 作半奇数正弦展开

$$
\sin(\alpha x)=\sum_{j\ge0}
\frac{2(-1)^j\alpha\cos\alpha}{[(j+1/2)\pi]^2-\alpha^2}
\sin((j+1/2)\pi x).
$$

奇延拓并绕 1 偶反射得周期 4 的连续函数，计算傅里叶系数即得上式。系数绝对值和由 $x=1$ 得 $\sin\alpha$。把 $x$ 换成 $\xi\cdot v/B'$，每个正弦乘子都是两个相反平移之差除以 $2\mathrm i$，上确界算子范数至多 1。为使这个展开也可用于分布，先将周期延拓在周期变量上和非负光滑近似恒等核卷积，傅里叶绝对值和不增。原函数在覆盖 $[-B/B',B/B']$ 的开邻域光滑，故平滑后在该闭子段逐阶一致收敛，配对可取极限。再令 $B'\downarrow B$，并将正弦乘子平方，即得所需界。

由 $\mathcal L$ 的符号 $\sin^2(b_0\xi\cdot v/2)$，有
$$
\partial_v F(x)=\sum_{k\ge0} c_k\mathcal L^k U(x),\qquad
\sum_{k\ge0} c_k z^k=\frac1{2t}
\frac{3t\arcsin\sqrt z}{\sin(3t\arcsin\sqrt z)} .
$$
$0<t<1/2$ 保证实频率上反正弦不折返。系数非负，和为
$C_t=3\pi/[4\sin(3\pi t/2)]$。在频谱球的邻域此展开按解析函数逐阶收敛，尾项上确界至多 $C_t\lambda^{k+1}$（截到 k 项次数）。有限部分的每个 $\mathcal L^j$ 绝对权重和至多 1。

对中心 $x=0$，截到次数 k 只需各坐标距离至多 $kb_0+1/2$ 的 D 与 E。每个点可选距原点不超过 $\lceil kb_0\rceil$ 的最近整数点，余下边距 $r_k=R-\lceil kb_0\rceil$。故

$$
\boxed{
|\partial_v F(0)|\le C_t
\min_{0\le k\le\lfloor3R/2\rfloor}
[\,4\varepsilon C^d+2V_{r_k}+\lambda^{k+1}\,] .
}
$$

对 G 也成立。取 $k=\lfloor3R/4\rfloor$ 即有 $O_B((\varepsilon+e^{-c_B R})/t)$，可取 $c_B=\min(\eta/2,-3\log(\lambda)/4)$。这条界的噪声项随 t 缩小而增大，[同场下界](LOWER.md)证明其量级无法普遍改善。
