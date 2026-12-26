# R117　缩放、低矩、端点分布与留数

按 `0802d34:06_实验与结果/reviews/R103/AIRY.md` 行号和公式号。固定 B。用双线性分布配对，不在测试上隐式取共轭。沿用[分割核验](SPLIT.md) 的 $A=2k/h$ 与 $J_e$，读原稿时取 $e=1$。

## 1　极值子列和符号

实奇闭带单位球在固定有限样本上的像紧。可用固定带外光滑截断将函数表示为与 Schwartz 核的卷积，得局部等度连续，取局部一致子列并按温和分布取极限保持闭带。故正向交替半径取得。$T_R\ge t_R\to T$ 只给下侧，另一侧对每个固定 $d>T$ 用 [R088 截面](../R088/CARRIER.md) 的常数组 $d_n=d$ 不可行，再用缩放得 $T_R\to T$。由 [R103 RADIUS](../R103/RADIUS.md) 也有 $\liminf A(T_R/T-1)\ge1/25$。

取实现 $K_B^*=\limsup A(T_R/T-1)$ 的一条子列，再由 $L^1$ 可分性沿子列抽出 (4) 的实 $f$，$\|f\|_\infty\le1$。这一步在选测试函数、$L,M,e,N$ 之前进行。对每个 Schwartz 测试 m，
\[
 \int\widehat f_R(t)m(t)\frac{dt}{2\pi}
 =\int f_R(c)\check m(-c)\,dc
 =(-1)^{R+1}\mathcal P_R[e^{iR\xi/b}m(k\xi/b)] .
\]
这里 $\check m$ 是带 $1/(2\pi)$ 的逆变换。把单频 $e^{ix\xi}$ 代入即可核对测试的符号和缩放，无附加 $k/b$。对一般闭带谱，可先在谱侧插固定截断，Schwartz 积分与其两阶频率导数都收敛。以 $\|\check m\|_1$ 控制并按 (6) 延拓，故 $m_R\to m$ 于 $H^1$ 时可变测试与弱星极限同时使用。

## 2　半轴支撑

在 $\xi=bt/k$ 附近，逆函数展开给
\[
 \theta=t/k+(h^2/24)(t/k)^3+O_B((t/k)^5),\qquad
 R(\theta-\xi/b)=t^3/3+O_B(t^5/k^2).
\]
紧集内连一阶导收敛。对 $\varphi$ 支于 $[-b_0,-a_0]$，$0<a_0<b_0$，(7) 去掉线性调制后是
$\chi_0(\theta)e^{iR(\theta-\xi/b)}\widehat\varphi(-k\theta)$。截断内 $|k\theta|\asymp|t|$，$\partial_t(k\theta)=O_B(1)$，相位导数 $O_B(t^2)$，所以连一阶导有任意幂衰减，按 (6) 可换回极限测试。特别要先去线性调制，否则直接求导会付 $R/k$。

(7) 的奇部即
\[
 i\chi_0(\theta)\int\varphi(u)\sin((R+ku)\theta)\,du .
\]
除 $i\sin\omega$ 后的系数由 $\sin(p\theta)=\theta\int_0^p\cos(v\theta)dv$ 给出，$0<R+ku\le R-ka_0$。这里是加号。误取 $\widehat\varphi(t)$ 会把测试移到未知高矩。若 $d_j$ 是该偶商按 $d_0+2\sum_{j\ge1}d_j\cos(j\theta)$ 展开的系数，配对为
\[
 d_0u_0+2\sum_{j\ge1}d_j u_j.
\]
零阶和窗内低阶都保留。固定 R 时偶商在 0 光滑，近 $\pi$ 为零。余弦展开转成 $\mathcal T_j(s(\xi))$ 后固定阶导数至多多项式增长，故闭带上可逐项作三阶延拓，用 [baseline 的 ba:order 与 ba:reconstruct](../../../01_基础知识/sampling_manuscript/baseline.tex) 配对。零样本版本的求和下标 R 在这里不适用。

设 $D=ka_0/2$。光滑截断乘 $\theta/\sin\omega$ 的连续 Fourier 变换任意幂下降，故
\[
 |d_j|\lesssim_N\int_0^{R-2D}(1+|j-v|)^{-N}\,dv.
\]
$j<R-D$ 的和由 (12) 至多 $C_B\sqrt R\sum_{\ell>D}\sqrt{1+\ell}q^\ell$。其余项令 $j=R-D+p$，p 从一个 $[0,1)$ 中的数起逐个加 1，界为
\[
 C_{B,N}\sum_p(\sqrt R+\sqrt{1+p})(1+D+p)^{1-N}
 =O_{B,N}\left(\sqrt R(1+D)^{2-N}+(1+D)^{5/2-N}\right).
\]
$N=5$ 已足够。于是 $\langle W,\varphi\rangle=0$，得到 $\operatorname{supp}W\subset[0,\infty)$。不需要对触及原点的测试取零。

## 3　有限均值 (8) 的另一种推导

在本题只需交替数据，可直接用 [R110 ENDPOINT (1)](../R110/ENDPOINT.md) 的带符号和，省去一般数组的轮廓展开。$j\le R/2$ 时
\[
 \frac{(-1)^R u_{R-j}}{\sqrt R}
 =(-q)^j T_R\sqrt R\sum_n q^{R-j}b_{R-j,n}
 = c_*T_R(-q)^j\left(1+O_B((j+1)/R)\right).
\]
$j>R/2$ 且 $j\le R$ 时由 (12) 得指数小总和。$\sum_{n\le R}\pi_n=1+O_B(1/R)$ 由半轴梯形公式、$p(0)=0$、$p''\in L^1$ 与高斯尾得到。因此以 $c_*T\sigma_R(-q)^j$ 替换至 R 的负阶，总绝对误差 $O_B(1/R)$。这也直接核对 RADIUS (2) 在所需输入上的精度。

$\mathscr A_R$ 的 $-j$ 系数在 $j>R$ 是 $(-1)^R u_{j-R}/\sqrt R$，必须另算。$\|\Phi_{R,e}\|_1=O_{B,e}(k^{1/2})$，$\|\Phi_{R,e}^{(4)}\|_1=O_{B,e}(k^{9/2}+\eta^{-5/2})$。确实零端四阶导按几何尺度求和为 $\sum u^{-9/2}\min(1,(ku/e)^6)$，末端为 $\sum u^{-5/2}\min(1,(u/\eta)^6)$。原始谱和理想极点尾的 $j>R$ 配对总误差至多
\[
 C_{B,e} (k^{9/2}+\eta^{-5/2})\sum_{j>R}j^{-4}\sqrt{1+j/R}
 = O_{B,e}(R^{-3/2}).
\]
前 R 项配对误差 $O_{B,e}(R^{-5/6})$，乘 A 后仍消失。

为了核对解析均值，在单位圆上直接化简 $Pw=(1-q^2)z/(1+qz)^2$。所以 $\Phi_{R,e}$ 本身解析且常数系数为零，全部非负载波系数严格无贡献。此操作由四阶可积性与矩系数的平方根增长保证绝对可和。理想化后的均值恰为
\[
 c_*T\sigma_R\sum_{j\ge1}(-q)^j\widehat\Phi_{R,e}(j)
 = c_* T\sigma_R\,\Phi_{R,e}(-q)
 =\sigma_R D_{R,e}(-q).
\]
最后一步用 $q c_*T=(1-q^2)O(-q)$。这避免给可能只是分布的非负频部分直接赋边界点值。$D_{R,e}(-q)=(1+e/A)^{-6}(1+\eta/h)^{-6}=1-6e/A+o_{B,e}(1/A)$。

## 4　近弧 (10) 的复相位和系数 2

令 $\Psi=\gamma_R\Phi_{R,e}\chi(X/M)$，$\chi$ 是实偶、非负且不超过 1 的光滑平台截断。配对的实部取法由角反射和 $u_{|j|}$ 直接给出。对带符号 $\theta$，$p(\theta)=\overline{\Psi(\theta)}e^{iR\theta}$ 满足 $p(-\theta)=\overline{p(\theta)}$。$i\sin\xi$ 已为奇，故奇谱只留下 p 的偶部 $\Re p$，允许用 p 本身，没有倍数 2。只在零端附近变换。若先删宽 $\zeta$ 的零片，$W^{4,1}$ 误差为 $O_{R,e,L,M}(\zeta^{3/2})$，转回 $\xi$ 乘正弦后在 $C^2$ 中趋零，足以两侧配对。

由 (5)，测试是 $-A i\sin\xi\,p(\theta)e^{-iR\xi/b}/\sqrt R$。$\Phi$ 的负号恰好消去前面的负号。$P(1)=h$，$\overline{w(1)}=1$，$O(e^{-i\theta})\sim\sqrt{\pi}\,bh(i\theta)^{3/2}/(2\sqrt2)$，主支按实 t 的正负两边共轭。故
\[
 \frac{2k}{h\sqrt R}\,(ib t/k)\,
 \frac{2\sqrt2 h}{\sqrt\pi b h (it/k)^{3/2}}
 =\frac{2}{\sqrt\pi\sqrt{it}} .
\]
此处用 $k^{3/2}=h\sqrt R/(2\sqrt2)$。再乘 $J_e(it)e^{it^3/3}\chi_L(t)\chi(t/M)$。固定 $e,L,M$ 时，$X=t+O_{B,M}(k^{-2})$，$X/t$ 在零点光滑，原测试及极限在零端按 $|t|^{11/2}$、一阶导按 $|t|^{9/2}$ 控制。这给 $H^1$ 收敛，结合第 1 节和 [SPLIT 第 4 节](SPLIT.md) 得 (10)，无需同时让 M 与 R 增长。

## 5　(11)、半轴支撑和留数

对 Schwartz 函数 $\psi$，令 $m(t)=\widehat\psi(-t)$。由 $\|f\|_\infty\le1$、(6) 和 Plancherel，
\[
 |\langle W,\psi\rangle|
 \lesssim\|m\|_2+\|m'\|_2+\|t^2m\|_2
 \lesssim\|\psi\|_2+\|u\psi\|_2+\|\psi''\|_2.
\]
右侧定义空间 $\mathcal D=H^2(\mathbb R)\cap L^2(u^2du)$ 的等价范数。先截远端、再光滑化可证稠密。若 $\psi=0$ 于 $[0,\infty)$，用 $\psi(u+\epsilon)$ 左移。加权项的连续性来自 $u\psi(u+\epsilon)=(u+\epsilon)\psi(u+\epsilon)-\epsilon\psi(u+\epsilon)$。再截远端并用半径小于 $\epsilon/2$ 的核光滑化，即由严格负支撑的测试逼近。故在此空间中两函数只要正半轴相同就给同一配对，零点的导数迹也相符。

**一个实际失效的简化。** 若直接取 $m(t)=J_e(it)\chi_L(t)/\sqrt{it}$，$|t^2m|^2\sim L^4/|t|$，故反变换不在 $\mathcal D$，不能直接用 (11)。原稿引入的 $m_N=m(1+it/N)^{-6}$ 修复了这一对数发散。$m_N,m_N',t^2m_N$ 均平方可积，$\psi_N(u)=\int e^{-itu}m_N(t)dt/(2\pi)$ 满足 $\widehat\psi_N(-t)=m_N(t)$。先以光滑截断逼近这些范数，再用上面的延拓，(11) 与频侧配对相容。令 N 趋于无穷时改用 [SPLIT 的二进尾界](SPLIT.md)，不声称 $\mathcal D$ 范数收敛。

$u\ge0$ 时向下闭合，$s=it$ 的实部非负。$\sqrt{s}$ 主支和两个正则因子在该开半平面无奇点。原点绕弧贡献 $O_{e,L,N}(r^{13/2})$，无穷远弧因 $m_N=O_{e,L,N}(|t|^{-17/2})$ 消失，包含 $u=0$。唯一极点 $t=-iL$ 的 Poisson 因子留数为 $iL/2$，顺时针给 $-i$，故
\[
 \psi_N(u)=\tfrac L2\,J_e(L)L^{-1/2}(1+L/N)^{-6}e^{-Lu}.
\]
乘 2 后与 W 配对得 $LJ_e(L)(1+L/N)^{-6}H_f(L)$。令 N 趋无穷就是原式所需值。若改用 $e^{itu}$ 或向上闭合，会引入额外奇点并错取支撑。

最后先沿同一子列取 R 极限，再去 M 截断，按上式计算固定 L 的留数。由 (8) 和 $T_R/T\to1$，$A([\Phi_{R,e}\mathscr A_R]-1)=A(T_R/T-1)-6e+o(1)$。余下只需 [SPLIT (9) 核算](SPLIT.md)。固定一个 L 已排除 $K_B^*=+\infty$。该不等式对每个 L 使用同一个 f，故有权取整个正实轴的下极限。无需按 L 再抽子列或预设 $H_f(L)$ 有渐近级数。
