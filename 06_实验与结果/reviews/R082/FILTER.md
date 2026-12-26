# 一维微分器，系数成本精确到加法常数

[预案](PLAN.md)。这里沿用[组内文献复核第 2–3 节](../../../03_参考文献/有噪局部恢复/独立复核.md) 的非负幂级数展宽多项式。改变展宽次数，并用归一化后的负部来确定系数和的首常数。构造及闭谱论证完整列出，以便单独核查。

固定 $0<B<\pi$，$q=\tan^2(B/4)$，$\gamma=-\log q>0$。$R\ge1$ 整数，$\epsilon\ge0$。记
$$
\ell=\log_+(\epsilon/q^R),\quad a=\min(R,\ell),\quad
d=1+\log_+\frac R{1+a},\quad L=1+a/d,\quad V=\log(1+R/L).
$$
约定 $\log_+0=0$。目标是构造实正弦多项式 $p(x)=\sum_{j=1}^R b_j\sin(jx)$，满足
$$
\sum |b_j|\le V+C_B,\qquad
\left|g'(0)-\sum_{j=1}^R b_j\frac{g(j)-g(-j)}2\right|
\le C_B(q^R+\epsilon)\|g\|_\infty
\tag{1}
$$
对全实轴有界、分布谱在闭区间 $[-B,B]$ 的 g 同时成立。实际上将给第二项更小的上界。下文假定 R 足够大，仅依赖 B 的有限多个小 R 可取零多项式，由固定光滑截断微分乘子估计导数。

## 一　选择次数

记 $c=\cos B$，$z=1+\cos x$，
$$
y(z)=\frac{3+c-2z}{1-c},\qquad
\eta(z)=\operatorname{arcosh} y(z),\qquad F(z)=\gamma-\eta(z)\quad(0\le z\le1+c).
$$
$\eta(0)=\gamma$，$F(0)=0$，$F'(z)=[(1+c-z)(2-z)]^{-1/2}$，故 F 的 Taylor 系数非负。取小常数 $0<\alpha<1/4$，记
$$
K=\lfloor\alpha a/d\rfloor,\quad n=R-K,\quad
P_K(z)=\sum_{j=0}^K [u^j]e^{nF(u)}\,z^j,\quad
h(x)=q^nT_n(y(z))P_K(z).
\tag{2}
$$
$h$ 为次数至多 R 的偶三角多项式。宽度参数 $\sigma=\sqrt{(K+1)/n}$ 满足
$$
\sigma^2\asymp_B L/R
$$
因为 $n\ge3R/4$、$K+1\asymp_\alpha 1+a/d$。

令 $U=q^n P_K(2)$。若 $K=0$，$U=q^R$。若 $K\ge1$，在 $u=b_B K/n$ 取足够小的固定 $b_B$，使 $u\le(1+c)/2$。由非负系数和 $F(u)\le C_Bu$，
$$
P_K(2)\le (2/u)^K e^{nF(u)}\le (C_B n/K)^K .
$$
将常数放大使右侧对数估计中的 $K\log(C'_B R/K)$ 在 $0<K\le R$ 递增。此处 $a\ge d/\alpha>1$，故 $\log(R/a)\le d-1+\log2$。于是
$$
\log(U/q^R)
\le K\log(C'_B R/K)
\le\alpha a\,\frac{\log(C'_B/\alpha)+\log d+\log(R/a)}d
\le\alpha a\,[2+\log(2C'_B/\alpha)].
$$
可选固定 $\alpha=\alpha(B)$ 使最后一项至多 $\delta a$，其中 $\delta=\min(1/2,\gamma/2)$。故
$$
U\le q^R e^{\delta a}\le\min(q^R+\epsilon,e^{-\gamma R/2}).
\tag{3}
$$
这里只需承受 $K\log(R/K)$ 的额外指数成本。旧构造取与 $(1+\ell)^2/R$ 同阶或更小的 K，不能在所有中间尺度上得到 (1) 的加法精度。

## 二　归一化与绝对权首项

在 $|x|\le B$ 上 $|h|\le U$。在带外 $0\le z\le1+c$，由双曲余弦表示，
$$
0\le \tfrac12 e^{-nF(z)}P_K(z)\le h(x)\le e^{-nF(z)}P_K(z)\le1.
$$
端点按连续极限理解。若 $z\le b'_B (K+1)/n$，取足够小的固定 $b'_B>0$，则 $nzF'(z)\le(K+1)/2$。将 $e^{nF(z)}$ 的各幂次非负项除以其和视为一个概率分布，其次数均值即前式左侧。次数超过 K 的质量至多 $1/2$，故 $h(x)\ge1/4$。这种带外区间在 $x=\pi$ 附近长至少 $c_B\sigma$。

设 $\mu=(2\pi)^{-1}\int_{-\pi}^\pi h(x)dx$。带内负部的归一积分至多 U，故 $\mu\ge c_B\sigma$。令 $H=h/\mu$，则
$$
\widehat H_0=1,\qquad
\sup_j|\widehat H_j|\le\frac1{2\pi}\int_{-\pi}^\pi|H|
\le 1+\frac{2U}{\mu},\qquad
\frac1{2\pi}\int_{-\pi}^\pi H^2\le C_B/\sigma.
\tag{4}
$$
最后一步用 $\|H\|_\infty\le C_B/\sigma$。第二式中 1 的系数很重要，只保留一致上界会丢失首常数。

取 $p(x)=\int_0^x(1-H(s))ds$。这是次数至多 R 的奇三角多项式，$b_j=-2\widehat H_j/j$。令 $J=\lceil1/\sigma\rceil$，高频用 Parseval，低频用 (4)，得
$$
\sum |b_j|\le
2(1+2U/\mu)\sum_{1\le j\le J}\frac1j
+2\left(\sum_j|\widehat H_j|^2\sum_{j>J}j^{-2}\right)^{1/2}
\le 2\log J+C_B\le V+C_B.
$$
用到 $U\log(J+1)/\mu=O_B(1)$，实际指数小。$\log(1+R/L)$ 与 $2\log J$ 至多差常数。

## 三　闭频带上的微分残差

带内有 $|1-p'(x)|\le C_BU/\sigma$。为控制原函数，设 $x=2\arcsin(\sin(B/2)\sin(\theta/2))$，$0\le\theta\le\pi$。则 $y=-\cos\theta$，$dx/d\theta$ 非负单调递减到零，$P_K(1+\cos x)$ 同样非负单调递减。对 $\cos(n\theta)$ 用有界原函数估计，任意前缀积分至多 $C_B P_K(2)/n$。因此
$$
\sup_{[-B,B]}|x-p(x)|\le C_B U/(n\sigma).
$$
把 $i(x-p(x))$ 在带外两侧各用长度 $1/n$ 线性接到零，记为 u。Plancherel 和权 $1+(s/n)^2$ 的 Cauchy–Schwarz 给
$$
\|\check u\|_1\le C\sqrt n(\|u\|_2+n^{-1}\|u'\|_2)
\le \frac{C_BU}{\sqrt n\,\sigma}
=\frac{C_BU}{\sqrt{K+1}}.
\tag{5}
$$
此处频率变量为 x，s 是物理平移。先对 $g_\lambda(s)=g(\lambda s)$，$0<\lambda<1$ 作用。其谱支撑在开带内，可先插入带内光滑截断，故卷积确为原微分残差。令 $\lambda\uparrow1$，卷积由支配收敛取极限，样本及导数由连续代表取极限。这样也覆盖闭谱端点分布。由 (3)、(5) 得 (1)。

该构造给所有估计器的最小最大上界，只需将读数代入奇差分线性式，噪声代价为 $\epsilon\sum|b_j|$。它没有使用频域总变差上界。
