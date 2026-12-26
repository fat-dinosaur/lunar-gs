# R097　全格权重的二阶展开及定量补矩

沿用 R088 [PROFILE](../R088/PROFILE.md) 的 $q,b,h,p,c_*,r_j,b_{j,n},c_j,a_{R,n}$，$0<B<\pi$ 固定。只在本页记
\[
 y=\frac{hn^2}R,\qquad \pi_{R,n}=\frac{p(n/\sqrt R)}{\sqrt R}
 =\frac{2hn}R e^{-y},\qquad n\ge1.
\]
把所有有限正弦多项式的系数在超阶处补零。

**结论。** 一切 $O_{\ell^1}$ 均按 $n=1,2,\ldots$ 的绝对和计。包括最靠近零的格点在内，
\[
 a_{R,n}=\frac2n e^{-y}
 +\frac{\pi_{R,n}}R\left[
 \frac{1-h+h^2}{2h}-\frac{3-h^2}{12h}y\right]
 +O_{\ell^1,B}(R^{-2}). \tag{1}
\]
由[整列极限](WEIGHTS.md)，当 $t_R\to x\in[0,T)$ 时，任意最优实奇微分器的交替化系数只需在方括号内再加 $G'(x)$，余项改为 $o_{\ell^1}(R^{-1})$。

## 一　周期高斯控制单项

在 $v=\pi-\xi$ 上对 $q^j r_j(\pi-v)$ 作正弦展开，系数就是 $q^j b_{j,n}$。令
\[
 a=\frac1{4h},\quad d=\frac{h^2-3}{192h^3},\quad
 \gamma(u)=\operatorname{arcosh}\frac{\cosh u+1-b^2}{b^2}.
\]
由 $\cosh\gamma(0)=(1+h^2)/b^2$、$\sinh\gamma(0)=2h/b^2$，可直接比较幂级数，得到
\[
 \gamma(u)=-\log q+a u^2+d u^4+O_B(u^6).
\]
在零的小邻域内取 $u=iv$，正指数支给 $e^{-ajv^2+djv^4+O_B(jv^6)}/2$，负指数支指数小。考虑实线模型
\[
 H_j(v)=\tfrac12(v-v^3/6+j d v^5)e^{-ajv^2}
\]
及其 $2\pi$ 周期化。令 $E_j$ 为 $q^j r_j(\pi-v)$ 减去此周期化。在 $|v|\le\delta_B$ 写 $t=\sqrt j\,v$，对函数和一次 t 导数都有
\[
 |E_j(t/\sqrt j)|+|\partial_t E_j(t/\sqrt j)|
 \le C_B j^{-5/2}(1+|t|^{12})e^{-a t^2/2}+C_B e^{-c_B j}. \tag{2}
\]
具体地，指数余项 $w=j[dv^4+O_B(v^6)]$ 满足 $|w|\le a t^2/4$，$|w|+|\partial_t w|\le C_B(1+|t|^4)/j$，$w-dt^4/j$ 及一次导数为 $O_B((1+|t|^6)/j^2)$。用 $e^w-1-w=O(|w|^2e^{|w|})$ 及其导数，再乘正弦的三阶展开即得。其他周期副本及 $[-\pi,\pi]$ 剩余区域的函数与导数指数小，后者因 $T_j$ 的带外增长率严格小于 $q^{-1}$，穿越 $\pm1$ 只需保留导数多项式因子。

所以 $\|E_j\|_2=O_B(j^{-11/4})$，$\|E_j'\|_2=O_B(j^{-9/4})$。对 Fourier 系数用权 $1+n^2/j$ 的 Cauchy–Schwarz 与 Parseval，得到绝对和 $O_B(j^{-5/2})$。模型的正弦系数直接在实线上积分。置 $x=n/\sqrt j$，由
\[
 \frac1\pi\int_0^\infty t e^{-at^2}\sin(xt)\,dt=c_*p(x)
\]
及 x 导数得到
\[
 q^j b_{j,n}=\frac{c_*}j\left[p(x)+
       \frac{p''(x)/6+d p^{(4)}(x)}j\right]
       +O_{\ell^1,B}(j^{-5/2}). \tag{3}
\]
特别是 R088 PROFILE (2) 中的绝对和误差为 $O_B(1/j)$。

## 二　从高阶尾反推有限截断

对 $j\ge1$，正积分公式为
\[
 c_j=\frac2{b^2}\int_0^\infty e^{-j\gamma(u)}\,\frac{du}{\sinh\gamma(u)}
 =\frac{q^j}{c_*\sqrt j}
 \left[1-\frac{1+5h^2}{16h j}+O_B(j^{-2})\right].
\]
可用第一节的同型余项界，缩放 $u=t/\sqrt j$ 后两个一阶修正的高斯平均为 $-\coth\gamma(0)/2$、$-3d/(4a^2)$。远段由 $\gamma$ 严格递增和 $1/\sinh\gamma$ 可积控制。

将上式乘 (3)，记 $Y=hx^2$，整理得到
\[
 c_j b_{j,n}=j^{-3/2}p(x)
 +j^{-5/2}p(x)E(Y)+O_{\ell^1,B}(j^{-3}),\quad
 E(Y)=-\frac{1+h^2}h+\frac{5+h^2}{4h}Y+\frac{h^2-3}{12h}Y^2.
 \tag{4}
\]
这里用了 $p''/p=h(4Y-6)$、$p^{(4)}/p=h^2(16Y^2-80Y+60)$。

关键在于先取完整锯齿函数，再扣掉 $j\ge R$。切比雪夫级数 $\sum_{j\ge0}c_jr_j(\xi)$ 在 $|\xi|<\pi$ 的每个紧段都有复邻域的正常收敛，因为 $\pm s$ 对应的最大椭圆参数严格小于 $q^{-1}$。在带内它等于 $\xi$，故在整个开段也相等。由零邻域高斯控制和余段指数界，$\sum c_j\|r_j\|_{L^1[-\pi,\pi]}<\infty$，因通项 $O_B(j^{-3/2})$。逐个正弦系数配对可得
\[
 a_{R,n}=\frac2n-\sum_{j\ge R} c_j b_{j,n}. \tag{5}
\]
完整权 $2/n$ 不可求和，(5) 只逐项使用。对 (4) 的误差则可绝对求和。

写 $U(s)=s^{-3/2}p(n/\sqrt s)$、$V(s)=s^{-5/2}p(n/\sqrt s) E(hn^2/s)$。在 $s\ge1$ 上，$\|\partial_s^k U(s)\|_1\le C_{B,k}s^{-1-k}$，$\|\partial_s^k V(s)\|_1\le C_{B,k}s^{-2-k}$，由高斯乘多项式的格点和直接得到。逐个 n 在 $[R,\infty)$ 对 U 用梯形法、对 V 用左矩形法，再以二阶及一阶导数的绝对和积分控制余项。故
\[
 \sum_{j\ge R}(U(j)+V(j))=\int_R^\infty(U+V)(s)\,ds
                    +U(R)/2+O_{\ell^1,B}(R^{-2}).
\]
置 $t=hn^2/s$，第一项积分为 $2(1-e^{-y})/n$，第二项为
\[
 \frac{\pi_{R,n}}R\frac{e^y}{y^2}\int_0^y t e^{-t}E(t)\,dt
 =\frac{\pi_{R,n}}R\left[-\frac{1+h^2}{2h}+\frac{3-h^2}{12h}y\right].
\]
末式微分即验。将 $U(R)=\pi_{R,n}/R$ 及上述两式代入 (5) 即得 (1)。

### 独立核算总和

令 $s=h/R$。对 $2\sum_{n\ge1}e^{-sn^2}/n$ 按 s 求导，对 $x e^{-s x^2}$ 用 Euler–Maclaurin 到四阶导数可得导数 $-1/s+1/6+O(s)$。其积分常数为 $\gamma_E$。例如减去 $2\sum_{n\le1/\sqrt s}1/n$，剩余 Riemann 和趋于 $\int_0^\infty(e^{-u}-{\bf1}_{u\le1})\,du/u=-\gamma_E$，由 $\Gamma$ 函数在零处的 Laurent 展开可见。故主项之和为 $\log R+\gamma_E-\log h+h/(6R)+O_B(R^{-2})$。括号内各项求 $\pi$ 平均用梯形法，因 $p(0)=0$ 且二阶导数可积，得到 $(3-6h+7h^2)/(12h)+O_B(R^{-1})$。正弦系数交替化后非负，故总和的 $1/R$ 系数为 $(1-2h+3h^2)/(4h)$，与 WINDOW 一致。

## 三　有限样本的精确补矩

令 $|d_{R,n}|\le M$，$m_R=\sum_{n\le R}\pi_{R,n}d_{R,n}$，$u_k$ 为这些样本指定的低阶矩。控制 $1\le j\le R/2$ 时，用 (3) 和 $\|\partial_s(s^{-1/2}p(n/\sqrt s))\|_1\le C_B/s$，得到
\[
 \left|(-1)^Ru_{R-j}/\sqrt R-c_*m_R(-q)^j\right|
 \le C_B M q^j(1+j)/R.
\]
具体地，$k=R-j$ 的主项先给 $c_*(-q)^j\sqrt{R/k}\sum\pi_{k,n}d_{R,n}$。这里 $d_{R,n}$ 在 $n>R$ 补零，求和范围取全格。$j>R/2$ 时，左边用 $C_B M\sqrt{1+j}\,q^j$ 控制足够。

在 CARRIER (9) 中若按有限 $m_R$ 设定负频主部，则其低矩还多出 $c_*m_R(-q)^{2R-j}$ 的反射项，$j=R$ 时两项相同。故目标减构造的矩差满足
\[
 \sum_{j=1}^R j^2|\Delta u_{R-j}|/\sqrt R\le C_B M/R .
 \tag{6}
\]
按极限 m 设定主部时，右边再加 $C_B|m_R-m|$。这里尚未断言指定主部的限幅场一定存在。

可不用半整数基，直接设
\[
\begin{aligned}
 L_j(\theta)&=\cos((R-j)\theta)-2\cos((R+j)\theta)+\cos((R+3j)\theta)\\
 &=-4\cos((R+j)\theta)\sin^2(j\theta),\\
 J_R(x)&=\frac2\pi\int_0^\pi
 \frac{\sin(x\omega(\theta))}{\sin\omega(\theta)}
 \sum_{j=1}^R{}'\Delta u_{R-j} L_j(\theta)\,d\theta .
\end{aligned}
\]
仅 $j=R$ 取半权。余弦正交使第 $R-j$ 低矩恰补 $\Delta u_{R-j}$，另外两项都在高端，碰到相同高频时系数相加。$\sin\xi T_k(s(\xi))$ 按正弦次数三角可逆，故全部样本无损补齐。

振幅 $\sin^2(j\theta)/\sin\omega$ 在零点消失，导数以 $C_Bj^2$ 控制，因为 $\sin\omega\gtrsim_B\theta$、$|\sin(j\theta)|\le j\theta$。展开余弦后，若 $|x|\le(R+j)/2$ 则单调一阶导估计足够，否则在 $\theta\asymp u$ 的二进片上二阶导模至少 $c_B(R+j)u$，振幅上确界与变差至多 $C_B j^2 u$。逐片贡献 $O_B(j^2\sqrt{u/R})$ 可和，故
\[
 \|J_R\|_\infty\le C_B\sum_{j=1}^R j^2|\Delta u_{R-j}|/\sqrt R.
\]
补矩场在 $P_R$ 后的残差至多 $C_Bq^R\|J_R\|_\infty$，由同一个全域算子界给出。式 (6) 只量化补矩步骤，未给 CARRIER 的全域驻相主项或最优值的收敛速度。
