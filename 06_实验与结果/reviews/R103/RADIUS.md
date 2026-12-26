# R103　统一插值半径严格超过极限阈值

采用 [GLOBAL](GLOBAL.md) 式 (1)–(4)，并记
\[
 c_*=\sqrt{h/\pi},\quad C_*=\pi\sqrt q,\quad
 T=\pi(1-q^2)/\sqrt q,\qquad
 p(x)=2hx e^{-hx^2},\quad \pi_n=p(n/\sqrt R)/\sqrt R .
\]
实奇 $X_B$ 取全实轴一致范数，使用标准光滑代表。令 $\rho_R$ 为任意实目标 $|g(n)|\le\rho_R$（$1\le n\le R$）都可由单位球精确插值的最大半径，令 $t_R=\rho_R/(Rq^R)$。

**定理。** 存在只依赖固定带宽的常数 $K_B$，对充分大的 R，
\[
 \boxed{\displaystyle
 t_R\ \ge\ T\left(1+\frac{h^{1/3}}{25}R^{-1/3}
                         - K_B R^{-1/2}\right).} \tag{1}
\]
因此在 $t=T$ 或 $t=T+cR^{-1/3}$ 且 $c<T h^{1/3}/25$ 时，所有目标均可行。该系数是构造下界，尚无最优性结论。

## 指定矩的定量近似

记 $s(\xi)=(\cos\xi-1+b^2)/b^2$，$T_i$ 为第一类切比雪夫多项式，
$r_i(\xi)=\sin\xi\,T_i(-s(\xi))$。取 $S_{\sin(n\xi)}(g)=g(n)$ 对奇场线性延拓，记 $b_{i,n}=(-1)^{n-1}[r_i]_n$，其中方括号表示正弦系数。写目标及其动量为
\[
 \begin{split}
 y_n&=(-1)^{n-1}Rq^R d_n,\qquad |d_n|\le 2T,\qquad
 m_R=\sum_{n=1}^R\pi_n d_n,\\
 u_i&=S_{\sin\xi\,T_i(s(\xi))}(y)=(-1)^i Rq^R\sum_{n=1}^R b_{i,n}d_n,
 \qquad 0\le i<R.
 \end{split}
\]
这些矩与正半窗的 R 个样本由三角可逆的变换联系。所需精度为
\[
 \sum_{j=1}^R(1+j)^2
 \left|\frac{(-1)^R u_{R-j}}{\sqrt R}-c_*m_R(-q)^j\right|
 \le C_B/R. \tag{2}
\]

以下只需 R102 在 `fad409c` 的 `PROFILES.md` 式 (5) 首阶。这里从 [R088 的反射积分](../R088/PROFILE.md) 重列短证，使本节不依赖该分支的高阶推论。对 $i\ge1,n\ge1$，
\[
 i q^i b_{i,n}=c_*p(n/\sqrt i)+O_B\left(i^{-1}(1+n/\sqrt i)^{-4}\right).
 \tag{3}
\]
确实，反射积分为
\[
 b_{i,n}=\frac2\pi\int_0^\pi
 \sin y\, T_i((1-b^2+\cos y)/b^2)\sin(n y)\,dy.
\]
在零附近用偶光滑截断，补集上的振幅乘 $q^i$ 后，连同前四阶导数一致指数小。可用 $T_i(v)=(w^i+w^{-i})/2,\ w+w^{-1}=2v$，在该紧集稍宽的固定复邻域上 $\max(|w|,|w^{-1}|)<q^{-1}$ 有严格间隔，再用 Cauchy 界。按奇周期延拓分部积分四次无端项，故补集满足 (3) 的余项界。

在零附近，$\operatorname{arcosh}((1-b^2+\cos y)/b^2)+\log q=-y^2 H_0(y^2)$，其中 $H_0(0)=1/(4h)$，可将 $H_0$ 光滑延拓为正且有正下界，远处取常数。去掉指数小的衰减支后，置 $t=\sqrt i\,y,\ v=1/i$，则 $i q^i b_{i,n}$ 为下式在频率 $n/\sqrt i$ 的半轴正弦积分，
\[
 \frac{t}{\pi}\frac{\sin(\sqrt v t)}{\sqrt v t}
 \chi(vt^2)\exp[-t^2H_0(vt^2)],
\]
$\chi$ 为光滑紧支撑截断，近零等于 1。对 v 求一次导及对 t 求零至四次导的混合导数，在 $0\le v\le1$ 由固定多项式乘高斯控制，因 sinc 项是 $vt^2$ 的光滑函数。因此把 v 置零的误差在这些 t 导数的一范数中为 $O_B(i^{-1})$。用奇延拓再分部四次给 (3) 余项，零阶正弦积分为 $c_*p(n/\sqrt i)$。

令 $i=R-j$。当 $j\le R/2$，有
\[
 \frac{(-1)^R u_{R-j}}{\sqrt R}
 =(-q)^j\sum_{n=1}^R \sqrt R\,q^i b_{i,n}d_n.
\]
由 (3) 及 $\lambda=R/i\in[1,2]$，
\[
 \left|\sqrt R q^i b_{i,n}-c_*\pi_n\right|
 \le C_B\frac{1+j}{R^{3/2}}(1+n/\sqrt R)^{-4}.
\]
首项只需比较 $\lambda p(\sqrt\lambda\,x)$ 和 $p(x)$，对 $\lambda$ 的导数有统一快速衰减。对 n 求和，再乘 $(1+j)^2q^j$ 求和即得所需量级。$j>R/2$ 部分由 [R088 式 (7)](../R088/PROFILE.md) 的 $O_B(\sqrt{1+j}\,q^j)$ 界指数压低。式 (2) 得证。

## 极点、反射项与补矩

记 $a_\ell$ 为 $\mathcal A_R(e^{i\theta})$ 的圆周 Fourier 系数，采用 $e^{i\ell\theta}$ 展开。它们是实数，且 $|a_\ell|\le C_B$，因 $|O|$ 可积及 $M_R$ 的圆周模一致有界。设 $m_0=T M_R(-q)$。由
\[
 (1-q^2)O(-q)=q c_*T
\]
知 $\mathcal A_R$ 的极点留数为 $-q c_*m_0$。去掉其主部的函数在闭盘连续、开盘解析，故负频仅来自主部，
\[
 a_{-j}=c_*m_0(-q)^j,\qquad j\ge1.
\]
这一步同时排除了在两个端点额外添加分布项的可能。对 [GLOBAL 式 (3)](GLOBAL.md) 的函数 $g_R^*$ 用余弦正交性，任意 $i\ge0$ 的矩为
\[
 u_i^*=(-1)^R\sqrt R\,(a_{i-R}+a_{-i-R}). \tag{4}
\]
这里 $i=0$ 两项相同，零阶矩仍按此式取值。对 $i=R-j$，反射项的加权和
$\sum_{j=1}^R(1+j)^2 q^{2R-j}=O_B(R^2q^R)$，不能在有限窗等式中删去。

取 $\lambda_R=m_R/m_0$，由 (2)、(4) 可知 $\Delta u_i=u_i-\lambda_R u_i^*$ 满足
\[
 R^{-1/2}\sum_{i=0}^{R-1}(1+R-i)^2|\Delta u_i|
 \le C_B/R.
\]
用 [R088 的精确反射补矩](../R088/UNIFORM.md) 式 (4) 取
$\beta_j=\Delta u_0+2\sum_{i=1}^j\Delta u_i$。该实奇带限场 $J_R$ 的前 R 个矩恰为 $\Delta u_i$，由同页式 (6) 的第一步估计，
\[
 \|J_R\|_\infty
 \le C_B R^{-1/2}\sum_{j<R}(R+1-j)|\beta_j|
 \le C_B/R.
\]
因而
\[
 g_R=\lambda_R g_R^*+J_R,\qquad g_R(n)=y_n,\qquad
 \|g_R\|_\infty\le
 \frac{|m_R|}{T M_R(-q)}(1+C_B R^{-1/2})+C_B/R. \tag{5}
\]
没有在补矩后缩放目标。

最后，$s_R=\sum_{n=1}^R\pi_n=1+O_B(R^{-1})$。这是步长 $1/\sqrt R$ 的复合梯形公式，因 $p(0)=0,\ p''\in L^1$ 且尾部指数小。故 $|m_R|\le s_R\|d\|_\infty$。将
\[
 \|d\|_\infty\le
 \frac{T M_R(-q)(1-C_B/R)}{s_R(1+C_B R^{-1/2})}
\]
代入 (5)，即可保证全轴模至多 1。由 [GLOBAL 式 (2)](GLOBAL.md) 得定理。
