# R116 · 从半轴支撑到整函数插值与极限

以下取 `0802d34` 下 R103/AIRY.md (1)、(2) 为定义，独立核对同版 PRODUCT.md (13)、(16)–(19)、(25)–(28)。取 $\widehat f(t)=\int e^{-itc}f(c)\,dc$，实函数 $|f|\le1$ 几乎处处，
$$
 \widehat W(t)=\pi^{-1/2}e^{it^3/3}\widehat f(t),\qquad
 \operatorname{supp} W\subset[0,\infty),\qquad
 H_f(s)=s^{-1/2}\langle W,e^{-s u}\rangle .
$$
最后一项在负轴作光滑快速衰减延拓。下文允许零端的分布作用。没有检验从有限窗抽出此类 f 的论证。

## 1　闭支撑、点值和增长

对 Schwartz 测试 $\phi$，先按 $\widehat W$ 展开，再对反变换用 Cauchy–Schwarz 的权 $(1+x^2)^{1/2}$，由 Plancherel 及相位导数 $it^2$ 得
$$
 |\langle W,\phi\rangle|\le C(\|\phi\|_2+\|\phi''\|_2+\|u\phi\|_2).
$$
常数对整个单位球一致。若两 Schwartz 测试在非负轴一致，则差在零点所有阶导数为零。先截去零邻域再截远端即由支撑得配对相同。因此负侧延拓不能改动零点的导数。

定义 $\operatorname{Ai}(v)=(2\pi)^{-1}\int_{\mathbb R}\exp(z^3/3-vz)\,dt$，$z=a+it,\ a>0$。两条固定正实部直线之间，连接段由 $e^{-a_{\min}t^2+O_v(|t|)}$ 控制，得整函数且积分与 a 无关。令 $X=\operatorname{Re}v,\ Y=\operatorname{Im}v$，模指数为
$$
 a^3/3-aX+Y^2/(4a)-a(t-Y/(2a))^2.
$$
写 $\sqrt v=r+i b$ 为主根。若 $r\ge(1+|v|)^{-1}$，取 $a=r$，前三项等于 $-2\operatorname{Re}(v^{3/2})/3$。否则取 $a=(1+|v|)^{-1}$，用 $|Y|\le2r\sqrt{|v|}$ 及 $|\operatorname{Re} v^{3/2}|\le r^3+3r |v|$，两指数都一致有界。高斯中心、宽度和固定阶矩只有多项式代价。这证明 (16)，也处理了负实轴两侧。

对实 v，$e^{av}\operatorname{Ai}(v)$ 的傅里叶变换是 $e^{(a-it)^3/3}$，特别其积分为 $e^{a^3/3}$。$a\downarrow0$ 时在频率侧由 $|e^{(a-it)^3/3}|\le e^{1/3}$ 得温和分布收敛，实侧在紧支测试上收敛到 Ai。故 $\widehat{\operatorname{Ai}}=e^{it^3/3}$。使用这个加权极限可避免以未经控制的振荡积分换序。

对任意 $z\in\mathbb C$ 令
$$
 f_{\rm ent}(z)=\sqrt\pi\,\langle W,\operatorname{Ai}(u-z)\rangle,
$$
配对前加固定负侧光滑截断。紧 z 集上，截断后各导数在实 u 上一致快速衰减，故为整函数。对实轴紧支光滑 $\varphi$ 积分，内测试为 $\operatorname{Ai}*\varphi$，其傅里叶变换 $e^{it^3/3}\widehat\varphi(t)$ 在 $-t$ 处与 $\widehat W(t)$ 中相位正好抵消。这里可去掉负侧截断，因为卷积是 Schwartz 函数。于是 $f_{\rm ent}=f$ 作为分布相等，连续性给全实轴限幅及实值性。下文一律用这个代表，不对 $L^\infty$ 等价类直接取点值。

为对整圆估计，令 $L=1+|z|$。负侧截断宽度改作 $1/L$，导数仅付 L 的幂。$\operatorname{Re}(u-z)^{3/2}$ 沿实 u 的导数为 $(3/2)\operatorname{Re}\sqrt{u-z}\ge0$，在负实切线上实部为零。截断段引起的指数变化至多 $O(L^{-1/2})$。对 $u\ge4L$ 又有 $|u-z|\ge3u/4$、$|\arg(u-z)|\le\arctan(1/3)$，故相对起点至少多 $cu^{3/2}$，因为 $\operatorname{Re}(-z)^{3/2}\le u^{3/2}/8$。代入上面的三范数界即得
$$
 |f(z)|\lesssim (1+|z|)^N e^{-2\operatorname{Re}(-z)^{3/2}/3}
$$
且 N 一致。若误用固定宽度负侧截断直接取模，会引入 $e^{O(\sqrt{|z|})}$，后面的多项式判别将失去依据。

最后在实轴乘 $e^{-sc}$ 积分，$s>0$ 固定。沿 $c\to+\infty$，固定负侧截断后的测试三范数只按多项式增长，沿 $c\to-\infty$ 有 $e^{-c_0|c|^{3/2}}$ 衰减。故可先积 c，令 $v=u-c$ 得内积分 $e^{-su+s^3/3}$。因此
$$
 H_f(s)=\frac{e^{-s^3/3}}{\sqrt{\pi s}}\int_{\mathbb R}e^{-sc}f(c)\,dc .
$$

## 2　半整数圆如何排除遗漏整函数项

用 [乘积核算](PRODUCT.md) 的 $c_n,D,A,\Pi$，置 $F=f/\Pi,\ r_n=f(c_n)/\Pi'(c_n)$。各 $|r_n|$ 一致有界。令
$$
 S(z)=\sum_{n\ge1}r_n\frac{z}{c_n(z-c_n)}.
$$
远尾在任意紧集为 $O(\sum c_n^{-2})$，在 $c_n$ 的留数为 $r_n$。当 $f(c_n)=0$ 取可去值。故 $P=F-S$ 整。这里减去的是在零点取值为零的主部，不能漏掉基点常数。

在 $|z|=R_N=A(N+1/2)^{2/3}$ 上，(18) 与 (26) 指数精确相消，$|F|\lesssim R_N^{N_0+1/2}$ 对某固定 $N_0$ 成立。对 S 的内、外两段分别估 $\sum_{c_n<R_N/2}1/c_n$ 和 $\sum_{c_n>2R_N}R_N/c_n^2$，均 $O(\sqrt{R_N})$。中段由均值定理
$$
 |z-c_n|\ge |R_N-c_n|\gtrsim R_N^{-1/2}|N+1/2-n|,
$$
故 $|S|\lesssim\sqrt{R_N}\log R_N$。对 P 在零点用这些圆作 Cauchy 估计，高阶系数全零。再在正实点 $R_N$ 用限幅，$|F(R_N)|=O(\sqrt{R_N})$，所以多项式 $P(R_N)=o(R_N)$ 只能为常数。由 $\Pi(0)=1$ 得 $P=f(0)$。全圆只要求多项式增长，不能直接假设一次减项的圆周积分消失。改取 $|z|=c_N$ 则 (26) 在正实点立即失败。

## 3　两步极限，包括负无穷

对 $r>0$，乘积对数导数给
$$
 \sum_n\frac r{c_n(c_n+r)}
 =\frac ZA+\sqrt r+\frac1{2r}+E'(r).
$$
$2Dr_n-1\le0$，故对非负亏量使用单调收敛，得到
$$
 2D F(-r)-\sqrt r\to J_0=2Df(0)+\frac ZA+\sum_n\frac{2Dr_n-1}{c_n}.
$$
绝对值主和给 $F(-r)=O(1+\sqrt r)$，由 $E(r)=O(1/r)$，替换 $F(-r)$ 为 $e^{-E(r)}F(-r)$ 的加性误差趋零。因此 $a(r)=\sqrt r(2e^{2r^{3/2}/3}f(-r)-1)$ 也趋于 $J_0$，允许 $J_0=-\infty$。

将 Laplace 公式拆为正负半轴，正侧乘 s 后趋零。负侧令 $y=\sqrt s(\sqrt r-s)$，用
$$
 d\mu_s=(2\sqrt{\pi s})^{-1}e^{sr-2r^{3/2}/3-s^3/3}dr
 =\frac{1+y/s^{3/2}}{\sqrt\pi}
   e^{-y^2(1+2y/(3s^{3/2}))}dy,\quad y>-s^{3/2}.
$$
去掉括号和指数修正的绝对误差在该域至多 $Cs^{-3/2}(|y|+|y|^3)e^{-y^2/3}$，补齐高斯左尾仍指数小。故 $s(\int d\mu_s-1)=O(s^{-1/2})$，单有弱收敛还不够。另有 $s/\sqrt r$ 正好消去密度前括号，故 $\int_{r\ge r_0}s\,d\mu_s/\sqrt r\to1$ 对固定 $r_0>0$ 成立。$r\le r_0$ 的原积分可先由紧区间有界性压成指数小。

因此只需在 $r\ge r_0$ 将 $a(r)$ 夹于 $J_0\pm\epsilon$，再先令 s 趋无穷、后令 $\epsilon$ 趋零。若 $J_0=-\infty$，改为任意固定负上界再令其趋负无穷。结论为 $s(H_f(s)-1)\to J_0$，证明 (13)。没有对整个函数族交换上确界与极限。
