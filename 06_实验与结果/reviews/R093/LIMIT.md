# R093　正临界倍数下的一维中心导数半径

[登记](PLAN.md) · [载波引理与精确插值](CARRIER.md)

## 结论

取固定 $0<B<\pi$，$b=\sin(B/2)$，$h=\cos(B/2)$，$q=(1-h)/(1+h)$。实函数 $g$ 的分布频谱支撑在 $[-B,B]$，取连续代表。令 $D_R(\epsilon)$ 为 $\|g\|_\infty\le1$、$|g(n)|\le\epsilon$（整数 $|n|\le R$）下 $|g'(0)|$ 的上确界。两可行函数之差的一半满足这组约束；在零数据下取 $\pm g$ 达到相同最坏半径，故也等于 [R088](../R088/UNIFORM.md) 的最小最大误差。取奇部再调总符号，只需最大化奇函数的 $g'(0)$。

设 $\epsilon=\tau Rq^R$，**固定** $\tau>0$，自然对数。定义
$$
 \tau_*=\frac{\pi(1-q^2)}{\sqrt q},\quad
 t=\tau/\tau_*,\qquad \kappa_B=\gamma_E-\log h,\qquad
 E_1(x)=\int_x^\infty e^{-y}\frac{dy}{y}.
$$
独立核算得到
$$
 \boxed{\displaystyle \frac{D_R(\epsilon)}{\epsilon}-\log R\longrightarrow
 \kappa_B-\begin{cases}
 0,&t\le1,\\
 2 E_1\big(\log(2/(1-1/t))\big),&t>1.
 \end{cases}} \tag{1}
$$
本审查还得到严格次临界的下一项。若 $0<t<1$ 固定，则
$$
 \boxed{\displaystyle
 \frac{D_R(\epsilon)}{\epsilon}
 =\log R+\kappa_B+\frac1R\left[
 \frac{1-2h+3h^2}{4h}+
 \frac{\pi\sqrt q}{\tau}\{1-t^2+2(1-q)t\}\right]+o(R^{-1}).} \tag{2}
$$
在 $t=1$，(2) 方括号只证明了相应的上极限界。以下将导数的截断余项和样本选择损失分开。所有下限构造都精确匹配低阶样本，不用会损失对数主项的整体缩放。

## 1　全列核的两个极限

令 $s=(\cos x-h^2)/b^2$，$T_j$ 为第一类 Chebyshev 多项式。以 $g(x)=\mathcal P[e^{ix\xi}]$ 定义谱配对，
$$
 u_j=\mathcal P[i\sin\xi\,T_j(s(\xi))].
$$
令 $v_n=(-1)^{n-1}g(n)/\epsilon$，$1\le n\le R$，其余补零。$|v_n|\le1$。把变量换成 $y=\pi-\xi$，定义实系数
$$
 q^j\sin y\,T_j((h^2+\cos y)/b^2)=\sum_{n\ge1} d_{jn}\sin(ny).
$$
$n>j+1$ 时精确为零。于是
$$
 u_j=(-1)^j\epsilon q^{-j}\sum_n d_{jn}v_n,\qquad 0\le j<R. \tag{3}
$$
正弦多项式按次数三角可逆，指定这些矩等价于指定全部奇样本。

**全列估计。** 对 $j\ge1$，
$$
 \sum_{n\ge1}|d_{jn}-p_{jn}|=O_B(j^{-3/2}),\qquad
 p_{jn}=\frac{2h^{3/2}}{\sqrt\pi}\frac{n}{j^{3/2}}e^{-hn^2/j}. \tag{4}
$$
证明：在 $y=0$ 的固定小邻域设 $\gamma_-(y)=\operatorname{arcosh}((h^2+\cos y)/b^2)$，则
$$
 \gamma_-(y)=-\log q-y^2/(4h)+(h^2-3)y^4/(192h^3)+O_B(y^6).
$$
用周期化的 $\frac y2 e^{-jy^2/(4h)}$ 代替上式正弦多项式。它的正弦系数是 $p_{jn}$，由实线高斯变换求导即可（含双曲余弦的 $1/2$）。在 $[-\pi,\pi]$ 上，小邻域外的差及一阶导数指数小。确实，振荡段上 $|T_j'|\le j^2$，双曲段离峰后指数底严格降低，周期化的其余副本也指数小。小邻域内，除指数小项，差模和差的一阶导数模分别不超过
$$
 C_B(|y|^3+j|y|^5)e^{-c_Bjy^2},\quad
 C_B(y^2+jy^4+j^2 y^6)e^{-c_Bjy^2}.
$$
由 Taylor 展开及对指数差用中值定理得到。两项 $L^2$ 范数分别为 $O_B(j^{-7/4})$、$O_B(j^{-5/4})$。用 Parseval 和权 $1+n^2/j$ 的 Cauchy–Schwarz，即得 (4)。所以 $\sum_n|d_{jn}|\le C_B/\sqrt{j+1}$，不需假定每一行的每个系数非负。

设
$$
 y_n=hn^2/R,\quad w_{Rn}=\frac{2hn}R e^{-y_n},\qquad
 m_R=\sum_{n=1}^R w_{Rn}v_n.
$$
记 $a_{-k,R}=(-1)^R u_{R-k}/\sqrt R$（$1\le k<R$），$a_{-R,R}=(-1)^Ru_0/(2\sqrt R)$，更低阶置零。$1/2$ 用于余弦合成常数项。对每个固定非负整数 $p$，
$$
 \sum_{k\ge1}(1+k)^p
 |a_{-k,R}-(-q)^k\,\tau\sqrt{h/\pi}\,m_R|=O_{B,\tau,p}(R^{-1}). \tag{5}
$$
事实上 $k\le R/2$ 时，(3) 给 $(-q)^k\tau\sqrt R$ 乘 $d_{R-k}$ 的配对。由 (4) 换为 $p_{R-k}$ 代价 $O(q^k/R)$；$\sum_n|\partial_j p_{jn}|\le C_B j^{-3/2}$，再换为 $p_R$ 只损 $O(kq^k/R)$。式 (3) 的逐行界对其余 k 给 $O(\sqrt R q^k)$，总和指数小。故即使 $v$ 依赖 R、处处变号，也只能留下一个负频参数。另有 $\sum_{n\le R}w_{Rn}=1+O_B(R^{-1})$，把步长 $1/\sqrt R$ 的梯形公式用于 $2hx e^{-hx^2}$ 即见，端点零且二阶导可积。

**导数权列。** 写
$$
 \gamma(v)=\operatorname{arcosh}((\cosh v+h^2)/b^2),\quad
 c_j=\frac{2-\mathbf1_{j=0}}{b^2}\int_0^\infty\frac{e^{-j\gamma(v)}}{\sinh\gamma(v)}\,dv,
 \quad \lambda_{Rn}=\sum_{j<R}c_jq^{-j}d_{jn}.
$$
由 $\xi/\sin\xi=\int_0^\infty(\cosh v+\cos\xi)^{-1}dv$ 的几何展开，$\xi/\sin\xi=\sum c_j T_j(-s)$。如 [R086 `1](../R086/BASELINE.md)，级数在闭带稍大邻域连同固定阶导数收敛，且 $|u_j|\le C_B\|g\|_\infty\sqrt{j+1}$。后界只需把端距 $d$ 分到 $j^{-2}$，每片导数 $O_B(j/\sqrt d+1/d)$，最末片平滑多延 $O(j^{-2})$，逆变换一范数按 $C_B\sqrt j\,d^{1/4}$ 求和。因 $c_jq^{-j}=\sqrt{\pi/(hj)}(1+O_B(1/j))$，有
$$
 g'(0)=\epsilon\sum_n\lambda_{Rn}v_n+T_R(g),\quad
 T_R(g)=\sum_{j\ge R}(-1)^j c_j u_j,\qquad
 |T_R(g)|\le C_B\|g\|_\infty q^R . \tag{6}
$$
这里 $T_R(g)$ 记截断余量，与多项式 $T_j(s)$ 的自变量区分。

还可得**与样本无关**的强误差
$$
 \lambda_{Rn}\ge0,\qquad
 \sum_{n\ge1}\left|\lambda_{Rn}-\frac2n e^{-y_n}\right|\le C_B/R. \tag{7}
$$
正号只对加权前缀断言。按 [R073](../R073/README.md) 的思路，在 $\cos y$ 处把 $T_j$ 按增量 $(b^{-2}-1)(1+\cos y)$ 展开。每个正阶导数乘 $\sin y$ 后均为非负正弦组合，由 $T'_l(\cos y)\sin y=l\sin(ly)$ 及 $T'_l$ 的非负余弦展开归纳，再乘 $1+\cos y$ 保持此性质。零阶合并后，首槽 $c_0-c_2/2$，其余槽 $(c_{n-1}-c_{n+1})/2$，越界项取零，均非负。

对第二式先求无限列的各单个系数。几何展开在每个 $0<y<\pi$ 仍收敛，乘 $\sin y$ 后总和为 $\pi-y$。靠近零处绝对和由 $C_B y(1+\sum_{j\ge1}j^{-1/2}e^{-c_Bjy^2})$ 控制，其余处有几何界，故可逐项积分。无限列系数为 $2/n$。从中减去 $j\ge R$ 的尾部。由 (4) 与 $c_j$ 渐近，尾部在 $\ell^1$ 中相差 $O_B(\sum_{j\ge R} j^{-2})$ 就是
$\sum_{j\ge R}2hn j^{-2} e^{-hn^2/j}$。对连续 $j$ 求导后全列绝对和 $O_B(j^{-2})$，故再以同阶误差换成从 R 到无穷的积分，结果为 $(2/n)(1-e^{-y_n})$。这是逐坐标减去两个不必绝对可和的序列，估计取的是误差项的全列和，不把两个发散总和相减。

## 2　常数和可行区间

设 $A_R=\sum_n\lambda_{Rn}$。由 (7)，$A_R=\log R+\gamma_E-\log h+o(1)$。例如令 $x=n\sqrt{h/R}$，扣去 $2\sum_{x\le1}1/n$ 后余项趋于 $\int_0^\infty(e^{-u}-\mathbf1_{u\le1})du/u=-\gamma_E$。此积分由 Gamma 函数零点附近的 Laurent 常数可得，或先对带参数的阶跃截断分部积分。高阶系数单独核算如下。记 $J_j=\sum_n d_{jn}$，由 $\int_0^\pi\sin(ny)\cot(y/2)\,dy=\pi$，
$$
 J_j=\frac{q^j}\pi\int_0^\pi(1+\cos y)T_j((h^2+\cos y)/b^2)\,dy.
$$
前述 $\gamma_-$ 的四次项、以及 $\gamma(v)=-\log q+v^2/(4h)+(h^2-3)v^4/(192h^3)+O_B(v^6)$，分别代入两个积分。$J_j$ 的归一振幅为 $1-y^2/4+O(y^4)$，$c_j$ 的为 $1-(1+h^2)v^2/(8h^2)+O(v^4)$。归一高斯二、四阶矩为 $2h/j,12h^2/j^2$。在小邻域积分的相对余项由 $O_B(y^4+jy^6+j^2y^8)$ 乘略宽高斯控制，余段指数小。因此
$$
 J_j=\sqrt{\frac h{\pi j}}\left(1-\frac{3+7h^2}{16hj}+O_B(j^{-2})\right),\quad
 c_j q^{-j}=\sqrt{\frac\pi{hj}}\left(1-\frac{1+5h^2}{16hj}+O_B(j^{-2})\right).
$$
相乘后为 $1/j-(1+3h^2)/(4hj^2)+O_B(j^{-3})$。前缀止于 $R-1$，调和数的修正为 $-1/(2R)$，故
$$
 A_R=\log R+\kappa_B+\frac{1-2h+3h^2}{4hR}+O_B(R^{-2}). \tag{8}
$$

全轴限幅所给出的新约束是
$$
 \boxed{\displaystyle
 \inf\{\|g\|_\infty:g(n)=\epsilon(-1)^{n-1}v_n,\ 1\le n\le R,\ g\ {\rm odd}\}
 = t|m_R|+o(1).} \tag{9}
$$
误差对所有样本立方体一致，证明见[载波引理](CARRIER.md)。这里 inf 限于同一带宽。特别地，沿 $m_R\to m$ 的任意可行列，$|tm|\le1$。反向若 $|tm|<1$，则充分大 R 可以在严格小于 1 的限幅内命中全部样本。**不能**从 (9) 断言 $|tm|=1$ 的每个有限窗都能插值。

## 3　无需猜测极值形状的翻尾界

由 (6)，单位球上 $T_R/\epsilon=O_{B,\tau}(1/R)$。所以加法常数由非负损失 $\Delta_R=\sum\lambda_{Rn}(1-v_n)$ 的最小极限给出。当 $t<1$ 时 $v_n=1$ 可取。当 $t>1$，令 $a=\log(2/(1-1/t))$，$r_n=1-v_n\in[0,2]$。由 (9)，可行列满足 $\sum w_{Rn}r_n\ge 1-1/t-o(1)$。式 (7) 中主权恰等于 $w_{Rn}/y_n$。故
$$
 \Delta_R\ge \frac{1-1/t}{a}
 -2\sum_{y_n>a}w_{Rn}\left(\frac1a-\frac1{y_n}\right)-o(1)
 = 2E_1(a)+o(1).
$$
最后使用 $\sum w_{Rn}\delta_{y_n}\Rightarrow e^{-y}dy$ 及 $1-1/t=2e^{-a}$。上式的含义是 $\liminf\Delta_R\ge2E_1(a)$。把 $y_n$ 很小的区域保留在线性不等式内，避免在零点直接使用无界的弱收敛测试。正确截点是 $h n^2/R=a$，即 $n/\sqrt R=\sqrt{a/h}$。

取 $\log2<a'<a$，在 $y_n\ge a'$ 上令 $v_n=-1$，其余为 1。则 $m_R\to1-2e^{-a'}\in(0,1/t)$，可精确实现，损失趋于 $2E_1(a')$。先令 R 趋于无穷，再令 $a'\uparrow a$。当 $t=1$ 同样取任意有限 $a'>\log2$，最后令 $a'\to\infty$。此顺序在等号处也不会损失常数，证得 (1)。

## 4　下一阶能确定到哪一步

称一列为加法阶最优，若 $D_R-g'_R(0)=o(\epsilon)$。由前节，$t<1$ 时 $\Delta_R\to0$，此时 $m_R\to1$：在 $y_n\le M$ 用 $w_{Rn}\le M w_{Rn}/y_n$，其余权至多 $2e^{-M}+o(1)$，再令 M 增大。$t=1$ 同理。$t>1$ 时，若 $m_R$ 比 $1/t$ 低一个固定量，前节线性下界会严格增加；故 $m_R\to1/t$。事实上对 $t>1$ 离开 $y=a$ 的两侧，交换损失的严格正权还迫使加法阶最优列在 $w$ 加权平均下趋于该翻尾符号。

[载波引理 `4](CARRIER.md) 给 $m_R\to m$ 的可行列上的上界
$$
 \limsup \frac{T_R(g)}{q^R}
 \le \pi\sqrt q\big(1-(tm)^2+2(1-q)tm\big). \tag{10}
$$
$|tm|<1$ 时，右侧能沿给定样本列任意逼近；$tm=1$ 时，所有可行列的截断余量都有同一极限 $2\pi\sqrt q(1-q)$。取 $o(q^R)$ 近极大列，由 $\Delta_R\ge0$、(8) 与 (10) 得 (2) 上界。严格次临界下取 $v_n=1$ 并逼近 (10)，损失严格为零，得到下界。这还与 [R086](../R086/BASELINE.md) 的无噪系数相容：先在 (2) 按 $q^R$ 尺度写余量，再令 $\tau\downarrow0$，余量系数趋于 $\pi\sqrt q$。

$t\ge1$ 时，已知截断余量极限仍不能代替有限窗最小 $\Delta_R$ 的下一阶。特别在等号处，尚不能断言存在损失 $o(1/R)$ 的可行列。式 (5)、(7) 的 $O(1/R)$ 也不提供 (9) 的同阶速度。不能把 $t<1$ 的次阶式直接套到等号或移动阈值。

**边界自检。** 当 $t\downarrow1$（从右侧）时损失等价于 $(1-1/t)/\log(2/(1-1/t))$，右导数趋零；当 $t\to\infty$（先取 R 极限）时损失趋于 $2E_1(\log2)$。$B\downarrow0$ 时 $\tau_*\sim4\pi/B$，$B\uparrow\pi$ 时 $\tau_*\sim2\pi(\pi-B)$。这些是固定参数答案的边界行为，未证明带宽趋端点或 $\tau$ 随 R 漂移时的一致式。
