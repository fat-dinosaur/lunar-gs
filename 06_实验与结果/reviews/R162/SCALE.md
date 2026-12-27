# R162 · 连续势、参数误差和判号

行号对应 `ddeb1ee` 的 [SCALE.md](../R156/SCALE.md) 与 [README.md](../R156/README.md)。沿用 $L=\pi/2,\ \kappa=1/L,\ \ell=\log\log R,\ r=\ell^{-1/3}$，$t=\kappa\ell+s$，$sr\to\infty,\ s/\ell\to0$。用 $\nu=(1+p)/2$。本页只审这些假设下的结论，再给越界反例。

## 1. 式 (1)–(2) 可独立用实积分得到

对应 SCALE 第 14–42 行。置 $w=\operatorname{sech}x$，把积分中正负两翼相配，令 $z=\operatorname{sech}v$，$b=\sqrt{1-a^2}$。核和为 $\log|(w+z)/(w-z)|$，故卷积为
$$
 P(w)=\frac{d\ell}{\pi}\int_0^b
 \frac{\sqrt{b^2-z^2}}{z}\log\left|\frac{w+z}{w-z}\right|\,dz .
$$
在 $0<w<b$ 的导数按主值，在 $w>b$ 直接求导。主值可先局部减去光滑系数的点值，再对常系数对数项显式积分。以 $z=b\sin\theta$、$q=\tan\theta$ 代入，得
$$
 -\frac{\pi}{2d\ell}P'(w)
 =\operatorname{pv}\int_0^b\frac{\sqrt{b^2-z^2}}{w^2-z^2}\,dz
 =L+(b^2-w^2)\operatorname{pv}\int_0^\infty
 \frac{dq}{w^2+(w^2-b^2)q^2}.
$$
末积分在 $0<w<b$ 时由对数原函数得零，在 $w>b$ 时为 $L/(w\sqrt{w^2-b^2})$。因此 $d\ell w+P(w)$ 在翼上恒定，缺口内对 $w$ 的导数为 $d\ell\sqrt{w^2-b^2}/w$。$w=b$ 两边连续，导数均趋零，直接核积分在端点只有可积的平方根奇性。

$x\to\infty$ 时用 $m(+\infty)=d\ell b/\pi$ 与 $\int g_0=\pi L$ 得常数 $Ldb\ell$。后一等式由 $\partial_y g_y(x)=-\sin y\cosh x/(\sinh^2 x+\sin^2 y)$ 积分并取 $y\downarrow0$ 得到。由 $w$ 的导数和 $w=b$ 的初值，
$$
 E'(x)=-d\ell\tanh x\sqrt{a^2-\tanh^2x},\qquad
 E(0)=d\ell(a-b\arcsin a).
$$
中心半段 $|E'(x)|\asymp\ell a|x|$，其后用单调性及 $\beta=\operatorname{artanh}a\asymp a$，得整个缺口的 $\ell\Lambda-E(x)\asymp X(x/a)^2$。这里 $X=\ell a^3$，估计不要求 $a$ 与 0 有固定间距。

## 2. 式 (3)–(4) 中两个实际根及指数精度

对应 SCALE 第 44–81 行。记 $f(a)=a+b\arccos a,\ \lambda(a)=a-b\arcsin a$，故 $F=df,\ \Lambda=d\lambda$。$f(0)=L,\ f(1)=1,\ f'=-a\arccos(a)/b$。对充分大的 $R$，$\kappa<d_0=t/\ell<1$，名义根惟一。定义
$$
 q=\sqrt{2s/(\kappa\ell)}.
$$
由 $f(a)=L-La^2/2+a^3/3+O(a^4)$ 和 $\lambda(a)=a^3/3+O(a^5)$，先得 $a_0\sim q$，再用 $d_0=\kappa(1+q^2/2)$ 代回，得
$$
 a_0=q+\frac{\kappa}{3}q^2+O(q^3),\qquad
 G_0=\frac{2\sqrt\pi}{3}\frac{s^{3/2}}{\sqrt\ell}
      +\frac43\frac{s^2}{\ell}
      +O\!\left(\frac{s^{5/2}}{\ell^{3/2}}\right).
$$
例如 $s=\ell^{3/4}$ 时仅保留第一项，指数误差已约为 $4\sqrt\ell/3$。原稿只在定号区域用第一项达到加性小误差，符合这个限制。

设 $\Delta_\pm=\nu\log X_0\pm K/a_0$，$K=100$，正号用于下界。令 $H=1+\log X_0+K/a_0$。在 $a=a_0$ 固定时，$d-d_0=O(1/\ell)$ 对两预算只改变 $O(1)$。因
$$
 \frac H{\ell a_0^2}=O\!\left(\frac{1+a_0\log X_0}{X_0}\right)=o(1),
$$
在 $[a_0/2,2a_0]$ 上，目标落在两端 $F$ 值之间，且 $|F_a|\asymp a_0$。两根都内在、惟一，$|a-a_0|=O(H/(\ell a_0))$。固定 $d$ 的导数比为 $-\eta(a)=-\arcsin a/\arccos a$，在此区间 Lipschitz 常数有统一上界。因此积分时冻结导数比的误差为
$$
 O\left(\frac{H^2}{\ell a_0}\right)
 =O\left(\frac{(1+a_0\log X_0)^2}{X_0}\right)=o(1).
$$
直接保留 $K$ 的符号可见
$$
 \ell\Lambda=G_0-\nu\eta_0\log X_0\mp\kappa K+o(1).
$$
此处 $d$ 的直接贡献为 $\ell(d-d_0)\lambda(a_0)=O(a_0^3)$，经冻结导数比的间接贡献为 $O(a_0)$。这解释了为何预算中的 $K/a_0$ 很大但只造成固定乘数。$X/X_0\to1$，故所得正项与 $\mathcal E_p=e^{G_0}X_0^{-\nu(1+\eta_0)}$ 一致可比。给定充分小的固定 $a_0$ 上界及充分大的固定 $X_0$ 下界，上述余量均可用同一常数控制。

**慢过渡压力。** 取 $a_0=(\log\ell)^{-1/2}$ 反解 $d_0$，则 $s\sim\kappa\ell/(2\log\ell)$，$\eta_0\log X_0\sim\kappa\sqrt{\log\ell}$。若删掉 $\eta_0$，正项会被高估一个发散因子。相同序列的上界粗预算 $K_0/e^\ell=X_0^\nu e^{-K/a_0}$ 趋于无穷。故不能直接套用要求 $K_0=o(\log R)$ 的旧上界整条结论，必须保留 R156 单独核算的窗外行和。

## 3. 定号、分离与边界

对应 README 第 37–76 行。令 $U=\log\log\ell$，$Y=(2\sqrt\pi/3)s^{3/2}/\sqrt\ell$。在 $U/2\le Y\le2U$，上面的二次修正为 $O(\ell^{-1/3}U^{4/3})=o(1)$，$X_0\sim 3Y/\kappa$，$\eta_0\log X_0=o(1)$。结合双项比较得
$$
 \log\frac{\mathcal M_{R,p}-\kappa\log(Rr)}{\log\ell}
   =Y-U-\nu\log U+O(1)=Z_p+O(1).
$$
两外区间只需 $G_0/Y\to1$ 和 $\log X_0=o(Y)$。与负项系数 $\kappa/3$ 比较，存在固定判号裕量。取 $Y=U+\tfrac34\log U$，一般和奇版本的正项与 $\log\ell$ 之比分别为 $\Theta(U^{1/4})$ 和 $\Theta(U^{-1/4})$。这确证同带异号，不能判断 $Z_p=O(1)$ 时的全部符号。

对每个固定口径，在 $Y=U+\nu\log U\pm C$ 且 $C$ 充分大时两侧异号，均满足 $sr\to\infty$ 且 $s/\ell\to0$。单调性将整个首次越界下确界夹在两点之间。令 $c=(3/(2\sqrt\pi))^{2/3}$。对 $c\ell^{1/3}Y^{2/3}$ 用中值定理，两个下确界之差为
$$
 \frac23 c\ell^{1/3}U^{-1/3}(1+o(1))
 \left(\tfrac12\log U+O(1)\right).
$$
所以第 73–74 行系数正确。这里需要每条线的定位误差是 $O(1)$ 个 $Y$ 单位，单凭 $Y\sim U$ 不够。

## 4. 否决超出题面的两种延用

- 取 $s=\ell^{1/3}$。此时 $a_0\sim\sqrt\pi\,\ell^{-1/3}$，下界目标要求 $\ell F=\ell+\nu\log X_0+100/a_0$，但 $\max_a\ell F=\ell+Ls$。因 $100/\sqrt\pi>L$，下界根不存在。不能在整个有界临界窗照搬预算。
- 取 $s=\ell^{1/3}/\log\ell$，$X_0\sim\pi^{3/2}(\log\ell)^{-3/2}\to0$。若照搬式 (23)，则正项趋无穷，违反 R151 和 R152 在该区间给出的 $O(1)$。在 $s=0$ 处更有 $a_0=0$、$K/a_0$ 无定义。另一端若 $t=\ell$ 则 $a_0=1$，$\beta$ 与 $\eta_0$ 已发散。这些都不是登记域内的反例。
