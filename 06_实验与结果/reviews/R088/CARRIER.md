# R088 · 指定样本后可用的载波自由度

本节沿用 R086/BASELINE.md（d057fde）的驻相思路，增加了非零低阶矩、负频主部及精确补矩。为防止把零样本的必要条件误当充分条件，以下重列两端证明。

## 一　样本截面定理

$g\in X_B$ 为奇函数，$\|g\|_\infty\le1$。按 [PROFILE](PROFILE.md) 第二节取实数组 $d_{R,n}$，一致有界，令
$$
y_n=(-1)^{n-1}Rq^R d_{R,n},\qquad
m_R=R^{-1/2}\sum_{n=1}^R p(n/\sqrt R)d_{R,n}\longrightarrow m .
$$
记
$$
T=\frac{\pi(1-q^2)}{\sqrt q},\qquad
C_*=\pi\sqrt q,\qquad F_*(s)=1-s^2+2(1-q)s .
$$
定义有符号导数残差上确界
$$
H_R(d)=q^{-R}\sup\{g'(0)-S_{P_R}(g):g(n)=y_n,\quad 1\le n\le R\}.
\tag{1}
$$
取上确界时要求上述奇性和限幅。若无可行场，记作 $-\infty$。

**定理。** 当 $|m|>T$ 时，充分大的 R 没有可行场。当 $|m|\le T$ 时，
$$
\limsup_R H_R(d)\le C_*F_*(m/T).
$$
当 $|m|<T$ 时有严格的匹配结论，充分大 R 存在可行场，且
$$
\boxed{\displaystyle \lim_R H_R(d)=C_*F_*(m/T).}
\tag{2}
$$
$m=0$ 且所有样本为零给出 R086 的精确基线常数。$F_*(m/T)$ 可以为负，因为这里固定的是带符号的全部样本且减去了这些样本的已知贡献。

## 二　载波抽取及闭谱

以 $\mathcal P_R[e^{ix\xi}]=g_R(x)$ 规范实奇场的分布谱，定义 $u_k=\mathcal P_R[i\sin\xi\,T_k(s(\xi))]$。固定频域紧集上有 $|\mathcal P_R[f]|\le C\|f\|_{C^2}$，由逆变换及两次分部积分可知。又有一致界
$$
|u_k|\le C_B\sqrt{k+1}.
\tag{3}
$$
为核查它，在离带端距离 d 的二进片上乘光滑截断。片长 $O(d)$，$d\gtrsim k^{-2}$，振幅 $O(1)$，导数 $O_B(k/\sqrt d+1/d)$。这是由 $T_k(\cos\theta)=\cos(k\theta)$ 得到，中心处另一个平方根由 $s'(0)=0$ 抵消。最端片保留原多项式，并向外多延 $c/k^2$ 后截断，振幅仍为 $O(1)$，导数 $O_B(k^2)$。由加权 Cauchy–Schwarz 及 Plancherel，各片的逆变换一范数至多 $C(\|a\|_2\|a'\|_2)^{1/2}\le C_B\sqrt k\, d^{1/4}$，求和即得 (3)。低阶直接处理。

取任意可行场序列，在子列上令 $a_j=\lim_R(-1)^R u_{R+j}/\sqrt R$，$j\in\mathbb Z$。由 (3) 对每个固定 j 有界，极限序列一致有界。[PROFILE](PROFILE.md) 的式 (6)–(7) 给出负频项及统一尾界。于是圆周分布 A 可写成
$$
A(z)=A_+(z)-\frac{q c_*m}{z+q},\qquad
A_+(z)=\sum_{j\ge0}a_jz^j,\qquad c_*=\sqrt{h/\pi}.
\tag{4}
$$
该展开在 $q<|z|<1$ 是通常的 Laurent 级数。注意 $A_+$ 不含主部。由 $x/\sin x$ 的切比雪夫展开和 (3)，有
$$
q^{-R}(g_R'(0)-S_{P_R}(g_R))\longrightarrow
\sqrt{\pi/h}\, A_+(-q).
\tag{5}
$$
确实，残差为 $\sum_{j\ge0}(-1)^{R+j}c_{R+j}u_{R+j}$，其归一尾项有几何可和界。切比雪夫级数在稍大于闭带的开邻域及若干阶导数均一致收敛，因为 $c_k=O_B(q^k/\sqrt{k+1})$，刚越过端点的指数增长率可任意接近 1。这一论证允许分布谱。

**载波边界条件。** 以下证明
$$
 |A(e^{i\theta})|\le \mathcal W(\theta)
 =\frac{\sqrt\pi\,b h}2|1-e^{i\theta}|^{3/2}|1+e^{i\theta}|^{-1/2}
\quad\text{几乎处处}.
\tag{6}
$$
令 $l(\theta)=1/\omega'(\theta)$，$\theta_l$ 为其反函数，$l\in(1/b,\infty)$。记 $\varphi(l)=\theta_l-l\omega(\theta_l)$，则 $\varphi'=-\omega(\theta_l)$，$\varphi''=-\omega'(\theta_l)/l'(\theta_l)<0$。

在 l 的任一内紧区间上，$dl$ 经 $l\mapsto(l,R\varphi(l)\bmod2\pi)$ 推前弱收敛到 $dl\,d\alpha/(2\pi)$。非零 Fourier 项用分部积分即可。乘上 $(-1)^R g_R(-Rl)$ 后在进一步子列上有联合弱极限 $G(l,\alpha)dl\,d\alpha/(2\pi)$，$G$ 实且 $|G|\le1$，由对未加权测度的支配及紧区间穷竭得到。取内紧支撑光滑 $\chi$，为计算第 $m_0\ge1$ 个谐波，令
$$
 f_R(\xi)=\int\chi(l)e^{-iR(m_0\varphi(l)+l\xi)}dl .
$$
则所需积分为 $(-1)^R\mathcal P_R[f_R]$。在负频和零的固定邻域，l 相位一阶导与零隔开，$f_R$ 连同前两阶导数任意次快速衰减。可先乘固定带外截断，再切去这一部分。

对所得正频测试 f，余弦展开给
$$
\mathcal P_R[f]=\frac1\pi
 \sum_{k\ge0}{}' u_k\int_0^\pi
     \cos(k\theta)\frac{f(\omega(\theta))}{i\sin\omega(\theta)}\,d\theta .
\tag{7}
$$
撇号表示零阶半权。商在零端消失，在 $\pi$ 端有偶光滑延拓，余弦系数快速衰减。乘回 $i\sin\xi$ 得正负支的奇扩张，奇分布的配对是原式的两倍。为处理闭端点，展开在闭带上连同前三阶导数一致收敛（切比雪夫导数只按幂增长）。逐项在带外以端点三阶 Taylor 式乘固定截断延拓，保持 $C^3$ 收敛。延拓和原测试的差在闭带上连同前三阶导数全消失，贴端截断后的 $C^2$ 范数趋零，故配对不变。

与零样本不同，(7) 的 $k<R$ 项不能全部删去。但由 [PROFILE](PROFILE.md) 式 (7)，对任一固定 $\eta>0$，$k\le(1-\eta)R$ 的总贡献指数小。若 $m_0\ge2$，其余项的双变量相位为
$$
 -R(m_0\varphi(l)+l\omega(\theta))\pm k\theta .
$$
l 导数为零蕴含 $\omega(\theta)=m_0\omega(\theta_l)$，因此 $\theta>\theta_l$，$l\omega'(\theta)<1$。以 $\chi$ 的紧支撑为准，驻点候选集上与 1 有固定间隔，先选 $\eta>0$ 小于该间隔的一半即可。将 $\pi$ 端余弦积分按偶性延至整圆。对 $k/R$ 有界时梯度模至少 $c(R+k)$，$k/R$ 大时直接用角导数。沿梯度方向分部积分任意多次，乘 (3) 后可和。故高谐波均为零。

若 $m_0=1$，对 $\xi=\omega(\theta)$，l 相位只有 $l(\theta)$ 一个驻点，驻值 $\theta$。在对应的固定内角段有
$$
 f_R(\omega(\theta))
 =\frac{e^{-iR\theta+i\pi/4}}{\sqrt R}
 \left[\chi(l(\theta))\sqrt{2\pi l'(\theta)/\omega'(\theta)}
       +O_{C^4}(R^{-1})\right].
$$
这里用带符号平方根将相位差化为 $-y^2/2$，Jacobian 为 $1/\sqrt{-\varphi''}$。紧支撑光滑振幅作 Fourier 展开，振荡高斯积分给 $e^{i\pi/4}\sqrt{2\pi/R}$ 及 $e^{-i\zeta^2/(2R)}$，后者与 1 之差模至多 $\zeta^2/(2R)$。振幅及四阶参数导数的变换快速衰减，因此余项可在 (7) 中对 $k-R$、$k+R$ 分别积分四次作可和控制。非驻部分连同固定阶角导数任意次快速衰减。换元 $dl=l'd\theta$ 后只留下差频项，得
$$
 \int G(l,\alpha)e^{-i\alpha}\frac{d\alpha}{2\pi}
 = \frac{-ie^{i\pi/4}}{\sqrt{2\pi l'(\theta)\omega'(\theta)}}\,
   \frac{A(e^{i\theta})}{\sin\omega(\theta)},\qquad\theta=\theta_l .
$$
此式先按分布成立。G 为实函数，仅余常数及一对首谐波，故首谐波模至多 $1/2$，内段上得到 (6)，因为 $\mathcal W=\sqrt{\pi l'\omega'/2}\sin\omega$。

$\mathcal W$ 在两端可积，负角由实系数共轭确定。原圆周分布与上述 $L^1$ 代表的差只支撑在 $0,\pi$，由有限阶点质量及其导数组成。其 Fourier 系数是 $p_1(n)+(-1)^n p_2(n)$，其中 $p_i$ 为多项式。原负频系数几何趋零，$L^1$ 代表的负频也趋零，沿负奇偶两条子列得 $p_i=0$。故 (6) 确实给全圆边界，且 $A_+$ 是 $H^1$ 函数。

## 三　有一个已知极点的盘内极值

定义
$$
O(z)=\frac{\sqrt\pi\,b h}{2}(1-z)^{3/2}(1+z)^{-1/2},\qquad
B_q(z)=\frac{z+q}{1+qz}.
$$
复幂在零点取正实分支。$|O|=\mathcal W$ 在边界成立，$O(-q)=\sqrt{\pi h q}$。$B_qA$ 在盘内解析，属于 $H^1$，因为主部的极点已消去。由 (6)，
$$
F(z)=B_q(z)A(z)/O(z)
$$
是解析 Schur 函数，即盘内模不超过 1。为核查零端，先乘 $[(1+r)(1-z)/(2(1-rz))]^2$，$0<r<1$。此因子盘内模至多 1，且它除以 O 后有界。正则化后的 F 属于 $H^1$，其边界模至多 1，由 Poisson 延拓得盘内界，令 $r\uparrow1$ 即可。由 (4)，
$$
 F(-q)=\frac{-q c_*m}{(1-q^2)O(-q)}=-m/T.
$$
所以必要条件正是 $|m|\le T$。

取 $s=m/T$。常数项由主部扣除后的有限值给出，
$$
\frac{A_+(-q)}{O(-q)}
=\frac{[(1+qz)O(z)F(z)]'_{z=-q}}{O(-q)}
=(1-q^2)F'(-q)+2(1-q)s.
\tag{8}
$$
这里 $(1-q^2)O'(-q)/O(-q)=-(2-q)$。F 在实区间取实值，Schwarz–Pick 给 $(1-q^2)F'(-q)\le1-s^2$，在 $|s|=1$ 时 F 必为常数。代入 (5) 得上侧，因为 $\sqrt{\pi/h}\,O(-q)=C_*$。

## 四　严格内部的反向构造

设 $|s|<1$。取 $0<\rho,\lambda<1$ 充分接近 1，令
$$
G_\rho(z)=\left(\frac{1+\rho}{2}\frac{1-z^2}{1-\rho z^2}\right)^6,
\qquad
\alpha=-\frac{s}{\lambda G_\rho(-q)},\qquad
F(z)=\lambda G_\rho(z)
      \frac{\alpha+B_q(z)}{1+\alpha B_q(z)} .
$$
可确保 $|\alpha|<1$。此时 $F(-q)=-s$ 严格成立，且 $\|F\|_\infty\le\lambda$。令 $A=OF/B_q$，则其 Laurent 负频系数恰为 $a_{-j}=c_*m(-q)^j$，$j\ge1$，全部系数为实数。先固定两参数构造场，最后才令两者趋于 1。此时 (8) 趋于 $F_*(s)$，因为 $G_\rho$ 在内紧集上连同导数趋于常数 1 及其导数，而实盘自同构达到 Schwarz–Pick 等号。

定义
$$
U_R(\theta)=\frac{2(-1)^R\sqrt R}{\pi}
\Re\{e^{iR\theta} A(e^{i\theta})\},
\qquad
g_R^*(x)=\int_0^\pi
 \frac{\sin(x\omega(\theta))}{\sin\omega(\theta)}U_R(\theta)d\theta.
\tag{9}
$$
这是实奇带限函数。严格有
$$
u_k^*=(-1)^R\sqrt R\,(a_{k-R}+a_{-k-R}),\qquad k\ge0 .
\tag{10}
$$
由余弦正交性得到，$k=0$ 时两项相同，零阶积分的倍数正好补上。与零样本构造不同，第二项通常非零，不可只取第一项当作有限 R 的矩。

**全域界。** 有 $\limsup_R\|g_R^*\|_\infty\le\lambda$。为说明它不受负频项影响，直接按 (9) 对边界振幅作驻相。展开后两项相位为 $x\omega\pm R\theta$，前因子为 $\sqrt R/\pi$，取虚部。先用光滑截断避开两端，每个 x 至多一项有驻点，$|x|/R=l(\theta)$。在略宽的内段有驻点时，第 2 节的统一驻相估计给振幅上限
$$
\frac{\sqrt{2\pi}}{\pi\sqrt{l|\omega''|}}\,
\frac{|A(e^{i\theta})|}{\sin\omega(\theta)}
\le\lambda,\qquad l|\omega''|=l'\omega'.
$$
若略宽段也无驻点，一阶导模至少 $c(R+|x|)$，分部积分使该项为 $o(1)$。零端和 $\pi$ 端距离 u 的二进片上，振幅 $A/\sin\omega$ 的模与片内变差分别为 $O_{\rho,\lambda,s}(u^{13/2})$ 与 $O_{\rho,\lambda,s}(u^{11/2})$，因 $G_\rho$ 有六阶零。若 $|x|<R/2$，两相位均可用单调一阶导积分。否则二阶导模分别至少 $c R u$ 及 $c R$。用 [UNIFORM](UNIFORM.md) 式 (5) 的分段估计，乘 $\sqrt R$ 后两端各片至多 $C u^6$ 及 $C u^{11/2}$。求和再令端段缩小，得所需全域界。该步骤包含驻点移近端点及 $|x|/R\to\infty$ 的情形。

**精确补齐样本。** 令 $u_k$ 为目标决定的窗内矩，$\Delta u_k=u_k-u_k^*$，$0\le k<R$。由 (10) 和 [PROFILE](PROFILE.md) 式 (6)–(7)，对每个固定 $j\ge1$ 有
$$
 |\Delta u_{R-j}|/\sqrt R\to0,\qquad
 |\Delta u_{R-j}|/\sqrt R\le C\sqrt{1+j}\,q^j\quad(1\le j\le R).
$$
第二个不等式用到了 $q^{2R-j}\le q^j$。将 [UNIFORM](UNIFORM.md) 式 (4) 的 $\beta_k$ 改成 $\Delta u_0+2\sum_{i=1}^k\Delta u_i$，由同一正交性得到精确补矩场 $J_R$。式 (5) 的振荡估计给
$$
\|J_R\|_\infty
 \le\frac C{\sqrt R}\sum_{i<R}(R+1-i)^2|\Delta u_i|=o(1)
$$
由支配收敛成立。故对充分大的 R，$g_R=g_R^*+J_R$ 有全域模不超过 1 且所有样本精确等于 $y_n$，不用事后归一化。式 (3) 作用于 $J_R$ 表明每个固定的归一高阶矩改变量趋零，且残差尾部仍几何可和。由 (5) 得构造值为 $\sqrt{\pi/h}A_+(-q)$ 的极限。最后令 $\rho,\lambda\uparrow1$，得 (2)。

该构造严格依赖 $|m|<T$。在 $|m|=T$，最大模原理要求 F 恒为一侧极值，在保持极点的同时再插入端点零和限幅余量便不直接可行。因此未给这一点的二阶可达性。
