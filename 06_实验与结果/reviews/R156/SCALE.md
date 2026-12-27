# 缺口、中心积分与两侧预算

[结论](README.md) · [实轴估计](MESH.md) · [上界](UPPER.md) · [下界](LOWER.md)

令 $L=\pi/2,\ \kappa=1/L,\ \ell=\log\log R,\ r=\ell^{-1/3}$。本目录的参数范围是
$$
t=\kappa\ell+s,\qquad sr\to\infty,\quad s/\ell\to0,\qquad
\delta=t/R .
$$
所有渐近均按此联合条件。$p=0$ 代表任意数据，$p=1$ 代表奇数据，并令 $\nu=(1+p)/2$。

## 一、三个连续量

取 $z=A\tanh u,\ |\Im u|<L,\ d=\delta A/\ell$。沿用 [R146 的势恒等式](../R146/PRODUCT.md)，以 $0<a<1,\ b=\sqrt{1-a^2},\ \beta=\operatorname{artanh}a$ 写
$$
D=Ldb,\qquad \Lambda=d(a-b\arcsin a),\qquad
F=D+\Lambda=d(a+b\arccos a).
$$
为免混淆，D、$\Lambda$、F 均未乘 $\ell$。在实轴上取
$$
m(v)=\frac{d\ell}{\pi}|\tanh v|\sqrt{(\tanh^2v-a^2)_+},\qquad
g_y(x)=-\log|\tanh((x+iy)/2)|.
$$
定义 $E(x)$ 满足
$$
d\ell\operatorname{sech}x+(g_0*m)(x)=D\ell+E(x).
\tag{1}
$$
则 $E=0$ 在 $|x|\ge\beta$，$E(0)=\ell\Lambda$，在 $|x|<\beta$ 有
$$
E'(x)=-d\ell\tanh x\sqrt{a^2-\tanh^2x}.
$$
这些等式也可在 R146 的积分中令 $w=\operatorname{sech}x$，对 $w>b$ 的显式表达式求导。记
$$
X=\ell a^3,\quad h=a/X,\quad w_c=a/\sqrt X,\quad h_e=a X^{-2/3}.
$$
以下 $a\to0$ 且 $X\to\infty$。由导数在 $0\le x\le\beta/2$ 上的两侧比较及此后单调性，整个缺口内
$$
\ell\Lambda-E(x)\asymp X(x/a)^2,\qquad |E'(x)|\lesssim1/h .
\tag{2}
$$
因此 $w_c$ 控制中心积分，$h$ 控制距零为 a 量级的局部谐和长度，$h_e$ 则控制紧接缺口的头一格。这三个长度不能互换。

## 二、名义参数与实际参数

取 $d_0=t/\ell$，由 $F(d_0,a_0)=1$ 唯一确定 $a_0\in(0,1)$。记
$$
X_0=\ell a_0^3,\qquad
G_0=\ell\Lambda(d_0,a_0),\qquad
\eta_0=\frac{\arcsin a_0}{\arccos a_0},\qquad
\mathcal E_p=\exp(G_0) X_0^{-\nu(1+\eta_0)}.
\tag{3}
$$
实际参数用下列规则，其中 $K=100$。

| 方向 | A | $\ell F(d,a)$ |
|---|---|---|
| 上界 | $(1+1/\ell)R$ | $\ell+\nu\log X_0-K/a_0$ |
| 下界 | R | $\ell+\nu\log X_0+K/a_0$ |

两侧都满足
$$
a/a_0\to1,\quad X/X_0\to1,\qquad
\ell\Lambda(d,a)=G_0-\eta_0\nu\log X_0+O(1).
\tag{4}
$$
特别地，$e^{\ell\Lambda}X^{-\nu}\asymp\mathcal E_p$，$\mathcal E_p/\log X_0\to\infty$。

**核对。** $F_a=-da\arccos(a)/b<0$，$\Lambda_a=da\arcsin(a)/b$。在零附近
$$
F=d(L-La^2/2+a^3/3+O(a^4)),\qquad
\Lambda=d(a^3/3+O(a^5)).
$$
故 $a_0^2\sim2s/(\kappa\ell)$，$X_0\to\infty$。表中的偏移及 $d-d_0=O(1/\ell)$ 引起的预算变化均为 $O(\log X_0+1/a_0)=o(\ell a_0^2)$，因 $a_0\log X_0/X_0\to0$。于是实际根存在，且
$$
|a-a_0|\lesssim\frac{\log X_0+1/a_0}{\ell a_0}.
$$
固定 d 时 $d\Lambda/dF=-\arcsin a/\arccos a$，在这段上导数比随 a 的变化率有界。将导数比换成 $-\eta_0$ 的总误差至多
$O((\log X_0+1/a_0)^2/(\ell a_0))=o(1)$。$\eta_0 K/a_0=O(1)$，改变 d 的直接代价也是 $O(1)$，由此得 (4)。最后 $G_0\sim\kappa X_0/3$。

**为何保留 $\eta_0$。** 若 $a_0=(\log\ell)^{-1/2}$ 并令 $d_0$ 反解 $F=1$，则 $s\asymp\ell/\log\ell$ 满足本题条件，$\eta_0\log X_0$ 却趋于无穷。故全区间内若只用 $G_0-\nu\log X_0$，对正增量取对数后也会有无界误差。靠近定号边界时这一项才可以略去。
