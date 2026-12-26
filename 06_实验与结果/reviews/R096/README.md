# R096　英文双帧、精度与基线的交叉复审

[预登记](PLAN.md) ed31168。核对 595624a 的 frames.tex，20f2053 的 precision.tex，3457b93 的 scalar.tex 与 3308053 的 baseline.tex，并复验后续公开修订 98f31a3。参与过 R086 及英文基线起草，本次只审这些公共版本的数学断言。本目录不生成或读取数据。

**结论。** 未发现足以改变 fr:main、pr:ratios、pr:stability 或标量无噪常数的反例。frames.tex 原稿有两处证明范围需要明示，另有一处连续代表歧义。已逐项告知，核查 98f31a3 确已修复。下列行号以原提交为准。

| 原位置 | 反证检查 | 98f31a3 |
|---|---|---|
| frames 305–314 | fr:measure 的文字定义要求误差在闭带的开邻域有测度表示，而 sc:filter 只在指定闭带给相等。其带外线性接零通常不等于原解析残差，不能按原带宽直接声称有共同开邻域。 | 改取 $B'=B+c_0/R$。$\log q_B$ 在紧带区间光滑，$q_{B'}^R=O_B(q^R)$，成本不变。 |
| frames 713–714 | $J$ 的矩约束只保证在 $\mathcal I_R$ 内。若把 “every lattice point” 按字面延到全格，固定正步长时方向项的对数增长无法由全格有界噪声支持。 | 已限定为每个窗内点。 |
| frames 84–85 | 若 $X$ 为任意代表，把 $\cos(Bv\cdot x)$ 在整数点改为 0，分布谱不变，偶乘子输出在原点一般非零，会误得指数小上界。 | fr:even 明确限定连续代表，保持与 scalar、baseline 相同的取值约定。 |

第二行还有直接的全格检验。若有界场 X 的球谱在严格过采样区间内，取 $(-\pi,\pi)^d$ 中在球邻域等于 1 的光滑截断。任一球上光滑乘子乘该截断后作周期延拓，所有 Fourier 系数绝对可和，且固定阶导数的级数也绝对收敛。因此原点输出受全格样本上确界乘固定常数控制，对分布谱也成立。将此用于 fr:split 的各项，固定 B、d、t、v 时全格差预算只能给 $O(\epsilon)$。故无限格和有限窗不可能混用。

## 一　precision.tex 的独立估计

**端点与非对称范数。** 第 37–67 行中的 $r_j(\pi-y)=\sin y\,\cosh(j\psi(y))$。$\psi(0)=-\log q$，$\psi'(0)=0$，$\psi''(0)=-1/(2h)$，$h=\cos(B/2)$。故周期两端同阶，幅值与导数的二范数分别为 $O(q^{-j}j^{-3/4})$ 和 $O(q^{-j}j^{-1/4})$。其余紧段的底数严格小于 $1/q$，多项式因子可吸收。Parseval 权 $1+n^2/j$ 的倒数和为 $O(\sqrt j)$，开方后恰得 $j^{1/4}$，给 $q^{-j}/\sqrt j$。几何前缀求和不损失幂次。

**坐标与归一化。** $r(\omega)/d=2b\sum_{k<R} d_k\sin((k+1/2)\theta)$。半整数正交积分为 $\pi/2$，故第 78 行分母是 $\pi b$。反射项的频率 $2R+3/2-k$ 仍为半整数，其半整数下标最小为 $R+2$，与所有坐标正交。两正弦差是 $2\cos((R+1)\theta)\sin((k-R-1/2)\theta)$。由此 $d_k=\mathcal L_r(g_k)$，没有额外的 2。其幅度导数由 $C_B(R+1-k)$ 控制，零端消失。若 $|z|\ge(R+1)/2$，以 $u$ 为距 0 的二进尺度，二阶相位导数下界为 $c_B(R+1)u$，振幅及变差代价为 $O(u)$，故每片贡献 $O_B(\sqrt{u/(R+1)})$，与窗口近轴退化相容。最后
$$
 \sum_{k<R}(R+1-k)q^{-k}/\sqrt{k+1}
 =O_B(q^{-R}/\sqrt R).
$$
因此第二种比值上界是 $q^{-R}/R$，不同于只控制 $E_B(r)$ 时的 $q^{-R}/\sqrt R$。

**尖阶下界。** 差分基 $\mathcal T_j(-s)-\mathcal T_{j-2}(-s)$ 对 s 的导数模至多 $2[(j-1)+(j-1)]$，因为 $|\sin((j-1)\theta)|\le(j-1)\sin\theta$。在 $s=\pm1$ 差分为零，带外接零是连续的，弱导数无跳跃原子。用开带缩放再极限，给 $\|\mathcal L_r\|\le C_B\sqrt j$。实际系数和至少为在 $\pi-j^{-1/2}$ 的取值模，因 $j(\psi(0)-\psi(j^{-1/2}))=O_B(1)$ 及 $\sinh\psi(j^{-1/2})\gtrsim_B1$。当 $j=R-1$ 时多余的 q 是固定带宽常数，R 有限小值由 $\sin x$ 处理。

**最优权。** 第 157–189 行使用 sc:dual 中的实正弦多项式最优解，不能泛化成任意取值相同的非线性规则的权重声明。以 $J_\epsilon(p)=\mathcal R_B(p)+\epsilon\|p\|_{\mathcal A}$ 记目标。对 $p_0,p_\epsilon$ 两个最优权，$J_\epsilon(p_\epsilon)\le J_\epsilon(p_0)$ 给
$$
 \mathcal R_B(p_\epsilon)
 \le D_R(0)+\epsilon(\|p_0\|_{\mathcal A}-\|p_\epsilon\|_{\mathcal A})
 \le D_R(0)+\epsilon\|p_\epsilon-p_0\|_{\mathcal A}.
$$
乘第二种比值上界再用三角不等式，得 $(1-K_R\epsilon)\|p_\epsilon-p_0\|_{\mathcal A}\le 2K_RD_R(0)$。$K_R=C_Bq^{-R}/R$，所以选择小的 $c_B$ 后 $0<\epsilon\le c_BRq^R$ 内对所有最优解均成立。与 sc:filter 的零噪比较规则同样有 $O_B(1/R)$ 距离。取 secant 两侧界即得 pr:weights。

这个新精度也能与前期临界常数相容。令 $P_R$ 为 E023-N 的普通正弦 Chebyshev 截断。由 ba:moments 的乘子界，$\mathcal R_B(P_R)=O_B(q^R)$。故 pr:ratios 还给 $\|P_R-p_*\|_{\mathcal A}=O_B(1/R)$。若采用已证明的 $A_R=\log R+\gamma_E-\log h+O_B(1/R)$（见 R073、R077），则可将 pr:weights 的 $\|p_*\|_{\mathcal A}$ 替为这个展开，常数和幂次不变。它不等于绝对半径的全部常数，临界预算 $\epsilon=q^R$ 时还要加上 ba:limit 给出的 $\pi\tan(B/4)$。仅用 ba:limit 的余项 $o(q^R)$ 不足以将绝对半径剩余项缩到 $O(q^R/R)$。

## 二　frames.tex 与标量引理的接口

1. **频率与虚平移。** $Y=(F(\cdot+tv)-G(\cdot-tv)-U)/t$ 全域模由 $2\|\partial_vK\|_1$ 控制。窗内中心 $Y/2$ 付 $2\epsilon/t$。奇项 $\partial_v U/2$ 各轴使用 sc:filter，首帧差为 $2\epsilon$，总付 $\epsilon\|v\|_1 V+O_{B,d}(\epsilon+q^R)$。两偶项依次付 $O(t(q^R+\epsilon))$ 和 $O(t^2q^R+t\epsilon)$。球内 $|v\cdot\xi|\le B$，不需在含极点的整个实方盒上定义同一乘子。
2. **解析分支与测度。** 行 153–190 的负实割线、指数和幂律一致。除去线性项后奇商的跳跃模是 $2|\sin(\pi a)|(\cosh(ay)-1)/\sinh y$。$k>|a|$ 使外圈消失，$|\gamma'(y)|\le C\min(y,1)$ 使割线零端权降到二次。$\sup_{y\ge0}\{py-2\log\cosh(y/2)\}\le2\log2\,p^2$，故增长常数正确。$T_k$ 在带内变差 $O(k)$，带外 $O(q^{-k})$，乘回正弦不破坏求和。fr:warp 先取 $B'>B$，再对横移核作周期系数绝对和估计，最后截横频，次序正确。其余项的测度表示仅需在闭带邻域成立，卷积结合律避免对一般分布乘不光滑函数。fr:slow 的移位密度严格支撑在 $(-\beta,\beta)$，故可公用一个开带。有限小 R 的常数用 $\tau\ge q^R$ 即可。
3. **椭圆。** 在 $\zeta$ 环内，$1+a+a\zeta^{-2}$ 模至少 1，内边界足以消去多项式损失。任取复 z 的 $|\zeta|\ge1$ 原像，$a|1+\zeta^{-2}|=2|z|/|\zeta|$，$\log|\zeta|\le |z|/a$，因此原文的 fr:imag 实际可加强到 $C\tau(1+2|z|)^m e^{\Lambda|z|}$，也可由此省去对有界复移位的一段另证。$\Lambda\le(9/5)\log2+\max(4\sinh1,20/9+4/e)<6$，对最小极点 $2\pi$ 有绝对余量。$g$ 的偶性给零处去一次项，$\cosh(sy)-1$ 与所有固定阶频率导数近零均为 $O(y^2)$，因此第 430–441 行的积分、求和和分布配对合法。
4. **加权下界。** $\theta_{-n}=\theta_n$ 足够。反射坐标时连同权一起反射，之后投影 $P_j$ 仅用于球上的一致误差，未另花一份加权预算。最大与次大坐标差距的处理覆盖单轴与相等分量。先选小的次大比例、再取大的横频常数 M，随后缩小 $u_0$。第 593 行的 $B-B_u=O(u^2)$ 给 sc:extrap 中的固定 A，若需可取 $A=\max(1,C_{B,d})$。最后才选 $K_0$ 令 $Rh^2=K_0L$。目标积分为 $2w\log(1/h)+O(1)$，其归一值为 $wV+O(1)$。这保留 $\ell=R^\alpha$ 时的次对数修正。
5. **亮度。** 第 665 行 $\zeta\le\delta B k_B/32\le\delta D_*/8$，与混合权 $\delta/8$ 合计不超过 $\delta/4$。中心失真由伸缩核的 $L^1$ 连续性控制，离中心半径 $1/2$ 外有严格导数间隔，与方向一致。$\beta\le1-3\delta/4$，叠加场的物面幅值 $\le3\delta/8$，合计加半亮仍合法。$r\ge D_*$ 是饱和充分条件。$\delta\downarrow0$ 的过渡区不在匹配下界的统一范围。
6. **量词。** fr:main 没有声称一般斜向 $M_R(\epsilon)$ 在极小预算下能扣无噪基线再得 $O(\epsilon)$ 余项。这个限制不能凭 pr:weights 消去，后者控制的是单列实正弦规则。$M_R(0)$、$D_R(0)$、$D_*(v)$ 各自的约束不同，合稿时应保留原定义。

## 三　新增推论

[OPTICAL](OPTICAL.md) 将单帧标量的无噪基线推广到实轴有界物面经固定光学传递 H 后的中心光学导数。对闭带邻域内任意光滑 Hermitian H，允许相位、一段零频响或平坦零点。首常数为 $\pi\tan(B/4)$ 乘以频响模的 Poisson 几何平均，物面若取 $[0,1]$ 再乘 $1/2$。新推论不改变双帧定理。
