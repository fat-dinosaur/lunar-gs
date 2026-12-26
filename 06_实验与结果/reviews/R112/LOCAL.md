# R112 · 局部谐波引理的反证检查

**审查结论。** 对 `bc54d36ab45741a23519d508a91a86c62f465655` 的 R102/HARMONICS.md，式 (12) 连同实奇、实轴限幅和闭带假设足以推出 (13)。下文给出独立的常数和全和核算。原文开头的“高次谐波不与已知低矩之外的频率相交”只应指截断后的主部。紧支波包通常泄漏到所有频段。即使一个非零光滑紧支函数本身，其变换也由指数幂级数给出整函数，不可能在整个频带外恒为零。必须保留余项配对。未发现足以推翻 (13) 的反例。

输入为 [baseline](../../../01_基础知识/sampling_manuscript/baseline.tex) 的 `ba:order`、`ba:geometry`、`ba:moments`、`ba:reconstruct` 和 [transition](../../../01_基础知识/sampling_manuscript/transition.tex) 的 `tr:negtail`。下文符号与 R102 相同，$B$ 固定在 $(0,\pi)$，$b=\sin(B/2),h=\cos(B/2)$，$R$ 为正整数，$q=(1-h)/(1+h)$。常数可依赖固定带宽、矩常数、缩放后支集的固定内外缓冲及有限个光滑半范数。$K$ 也须允许依赖这些量。不能令相位导数界随谐波、片号或 R 变大。

## 1　先核归一化

采用 $\mathcal P[e^{ix\xi}]=g(x)$。在闭带用角变量 $\omega(\theta)=2\arcsin(b\sin(\theta/2))$，$r=1/\omega'$，$y=r(\theta_y)$。对光滑正频率测试 $J$，先作奇差再作偶余弦展开。若 $c_j=\int_0^\pi J(\omega(\theta))\cos(j\theta)/(i\sin\omega(\theta))\,d\theta/\pi$，则
$$
 2\mathcal P[J]=u_0c_0+2\sum_{j\ge1}u_j c_j.
$$
必须保留 $j=0$ 的半权，标量工作证明原例的前 R 项全为零，在这里仅指数小。展开在闭带成立的理由是偶反射给各阶系数衰减，角多项式代回后各固定阶导数仅有多项式增长。对一般只在闭带给出的 $C^3$ 测试，可用端点 Taylor 延拓。两延拓之差在闭带为零，用宽度趋零的截断后 $C^2$ 范数趋零，所以不要求谱是测度。

对局部 $\Phi$，其负角为正角的共轭。把 $e^{-iR\theta}\Phi$ 换成偶部即实部。实轴反演中，$i\sin\xi$ 乘偶部给实奇核。合并正负 x 后，在 $x=Ry>0$ 上每支系数为 $R/(\pi\sqrt R)$，相位为 $R(y\xi\pm\theta)$。只有减号支有驻点。写 $\Phi=M a e^{i\kappa}$。驻相主项的实权密度为
$$
 \frac{\sqrt R}{\pi} |\Phi|\sin\omega
 \sqrt{\frac{2\pi\omega'}{Rr'}}\,r'
 =\frac{2}{\pi}|\Phi|\,\sin\omega\sqrt{\pi r'\omega'/2}
 =\frac{2}{\pi}|\Phi O|.
$$
负二阶导数给 $-\pi/4$。从而主项确为 $(-1)^R\int_0^\pi 2\sin\alpha\,g(Ry)|\Phi O|\,d\theta/\pi$，其中 $\alpha=R(y\omega(\theta_y)-\theta_y)+\kappa-\pi/4$。

令 $V,Y$ 为频率和 y 的片宽，$S=\sup|\sin\xi|$，$\lambda=RVY$。零端、内段、末端的 $(V,Y,S)$ 依次同阶于 $(u,u^2,u),(1,1,1),(u^2,1/u,1)$。缩放后驻相前的整个积分因子为 $M S \sqrt R V Y\asymp D\sqrt\lambda$，其中 $D=M u |O|_{\rm scale}$。相位二阶导数缩为 $V(d r/d\xi)/Y\asymp1$，各高阶有界。稍宽紧段内以相位差的带符号平方根做二次化，借 $\left|e^{i\zeta^2/(2\lambda)}-1\right|\le\zeta^2/(2\lambda)$ 得余项 $C\lambda^{-3/2}$，乘回为 $CD/\lambda$。段外及加号支的非驻相界为 $C\lambda^{-2}(1+|t|)^{-2}$，后者将 $y$ 反号后使用相应平移的 t，积分成本仍有界。$\lambda<K$ 时直接去掉线性调制，估缩放反变换的 $L^1$ 范数，成本 $C_K MS/\sqrt R\asymp C_KD/\sqrt\lambda$。这避免在转折尺度内部假设大参数。

## 2　脉冲近似和所需估计

写 $|\Phi O|d\theta/\pi=D a_0(t)dt$，$y=y_0+Yt$。$a_0$ 非负、光滑紧支，缩放后一致有界。相位导数 $\alpha'=RY\omega(\theta_y)+\kappa'$ 的模有下界 $cZ$，各正阶导数有上界 $C_j Z$，零端及内段 $Z=\lambda$，末端 $Z=R/u\ge\lambda$。这里取零端 $y_0=1/b$。先取 $K$ 充分大，令 $\kappa'$ 项可吸收。

以 $d\alpha/(2\pi)$ 为均值，取质量为 $\pi,-\pi$ 的对跖两点脉冲并用非负光滑近似恒等核卷积。正负合成的第一谐波趋于 $2\sin\alpha$，高模的系数模至多 1。绝对值由同号脉冲卷积控制，其常数模为 1，非零模作用于 $a_0$ 的绝对和至多 $C_N\sum_{j\ne0}(|j|Z)^{-N}$，取 $N>1$。因此只需对
$$
 I_m=\int a_0(t)g(Ry)e^{-im\alpha(t)}dt,\qquad m=3,5,\ldots
$$
证明 $\sum_m|I_m|\le C_N\lambda^{-N}$。负模由共轭给出。以下估计与卷积宽度无关，不对 g 分部积分，也无需把脉冲本身与谱分布相乘。

## 3　远频率和固定紧段

设 $J_m(\xi)=\int a_0(t)e^{iRy\xi-im\alpha(t)}dt$，$I_m=\mathcal P[J_m]$。在固定闭带邻域消除无驻点的 t 相位，须支付到二阶的频率导数。反复分部积分 J 次可在以下三种情形分别给出界。J 可按目标幂选得充分大。

| 情形 | 单个 m 的配对代价上界 | 求和依据 |
|---|---|---|
| 末端，$3\omega(\theta_y)>B+c$ | $C_J(R/u)^2(mR/u)^{-J}$ | $\sum m^{-J}<\infty$ |
| 内段，m 大于固定常数 | $C_J R^2(mR)^{-J}$ | 同上 |
| 零端，$v=mu$ 大于固定大数 | $C_J R^2(m\lambda)^{-J}$ | $m\gtrsim1/u$ |

零端最后一行的总和至多 $C_J R^2 u^{-1}(Ru^2)^{-J}\lesssim C_J R^{7/3-J/3}$，因为 $\lambda=Ru^3\ge K$。取 $J>3N+7$ 即可。对 $v_0\le v\le C$ 在 $\xi$ 靠零和负半带同一估计有效，数量 $O(1/u)$。余下正频率加固定光滑截断后有 $\theta$ 离零，且 $y=1/b+O(u^2)$，故 $y\omega'\le1-c(v_0)$，先固定 $v_0$ 再选零端邻域。对每个 $j\ge(1-c/2)R$ 得余弦系数 $O_J((R+j)^{-J})$，先乘矩再求和是 $O_J(R^{3/2-J})$，再付 $O(R^{1/3})$ 仍可取任意衰减。较低阶至多 $O(R^2 q^{cR/2})$。

内段余下有限个 m 在 t 方向可能驻相，故要用联合相位。若 $\xi=\omega(\theta)$ 足够接近 $m\omega(\theta_y)$，则 $\theta$ 严格大于 $\theta_y$ 且相隔固定正量，故 $y\omega'(\theta)<1-c$。不接近时 t 导数控制 $R$，若 $j\gg R$ 则角导数单独控制 j。相加得高阶的联合梯度下界 $c'(R+j)$。在 $\pi$ 把振幅和 $\omega$ 一同偶反射，余弦两支合成整段指数后再分部，不能把每支在半段的边界项直接删掉。负频率和零邻域仍由 t 分部处理。低阶照前段。

## 4　零端小 v 的危险窗口

当 $mu=v<v_0$，直接用上节 $C^2$ 估计会引入 $R^2$，在 $u=(K/R)^{1/3},m=3$ 时无法由固定的 $m\lambda$ 吸收。另一个危险是未作频率截断就把联合相位梯度视为一致非退化。取 $\theta=\theta_y$ 时角导数失去间隔，按下文 L 归一化后的 t 导数仅 $O(m^{-2})$。可以在 $\lambda$ 固定、$m\to\infty$、$mu\to0$ 同时出现。须限定这个例子的范围，此时 $z=\theta_y/v=O(1/m)$ 在后续保留区之外。截断后大 m 已有 $vz\ge2\theta_y$，也可以将它和有限 m 分开估计。此例只反驳未截断的直接简化，不否定截断后的联合估计。

令 $H=\alpha/\lambda$，$H'=\omega(\theta_y)/u+O(1/\lambda)$ 在固定正紧区间。令 $A=m\lambda,\ L=m^3\lambda$。在 $\eta=\xi/v$ 上保留稍宽于 $H'$ 值域且远离零的光滑截断 $\chi$。余部去掉 $e^{iR\xi/b}$ 后，沿 t 分部可对任意固定 $j,k,N$ 得
$$
 \sup_\eta (1+|\eta|)^j
 \left|\partial_\eta^k\left[(1-\chi(\eta))\int a_0 e^{iA(t\eta-H)}dt\right]\right|
 \le C_{j,k,N}A^{-N}.
$$
每个 $\eta$ 导数至多多付 A，分母带 $1+|\eta|$。反变换 $L^1$ 范数至多常数乘函数及二阶导数的 $L^1$ 范数之和，调制、缩放不改变反变换 $L^1$ 范数，由实轴限幅直接配对。此处不能再对已恢复的调制求导。

正频保留部除以 $i\sin\xi$ 后，在 $\theta=vz$ 上为 $v^{-1}e^{iR\theta}U(z)/i$。其相位 $L\Psi$ 和振幅为
$$
 \Psi=\frac{\omega(vz)/b-vz}{v^3}
        + m^{-2}(t\omega(vz)/v-H),\qquad
 a_0(t)\frac{v\chi(\omega(vz)/v)}{\sin\omega(vz)} .
$$
z 在固定正紧段。$\Psi_z=(y\omega'(vz)-1)/v^2$。按 $|\omega(vz)/v-H'|$ 作平滑分割。差小的部分，因 $m\ge3$ 且 $\omega(\theta_y)/u$ 有统一正下界，令容差小、K 大可得 $\omega(vz)\ge 2\omega(\theta_y)$。由凹性 $vz\ge2\theta_y$。利用 $-\omega''(x)\asymp x$ 得 $-C_1\le\Psi_z\le-c_1<0$，常数对 m 一致。差大部分沿 t 积分 J 次给 $O(A^{-J})$，每阶 z 导数最多付 $L$，因 $L\le A^3$ 可吸收。

**连续傅里叶截断。** 取光滑乘子 $\rho(p/L)$，在 $[-C_1,-c_1]$ 的邻域为 1，支撑在 $(-2C_1,-c_1/2)$，变换用负指数。记保留部 $U_0$，余部 $U_1$。差小部分在 $1-\rho$ 支集有 $|L\Psi_z-p|\ge c(L+|p|)$，每次 p 导数仅产生有界 z 或乘子导数。分部得到余谱的各固定阶导数 $\le C_J(L+|p|)^{-J}$。差大部分已在任意 Schwartz 半范数中为 $O_N(L^{-N})$，乘子在这些范数上一致连续。反演估 $\sup|z^j\partial_z^k U_1|$ 时对 p 积分要再付 $L^{k+1}$，取 $J>N+k+1$。故
$$
 \sup_z(1+|z|)^j|\partial_z^k U_1(z)|\le C_{j,k,N}L^{-N}.
$$

**离散模和配对。** 先周期化再加角反射。未反射的保留部第 n 个系数正比于 $\widehat U_0(v(n-R))$，尺寸 $O(1)$，因为 $v^{-1}$ 与角宽相消。非零者满足
$$
 R-2C_1Rv^2<n<R-c_1Rv^2/2.
$$
负角反射取相反频率，配对用 $u_{|n|}$。选 $v_0$ 使 $2C_1v_0^2<1/2$。有 $Rv^2\gtrsim R^{1/3}$，全部代价至多 $C R^2 q^{c Rv^2}$，再求 $O(R^{1/3})$ 个 m 仍任意阶小。完整测试周期化无混叠，因原支集在 $(0,\pi)$ 内，两个截断部各自则必须保留所有副本。

对余部，在原点用固定偶截断分离未平移本项和反射，$\theta(\xi)=\omega^{-1}(\xi)$ 作奇延拓。乘回 $\sin\xi$ 并去掉 $e^{\pm iR\xi/b}$，缩放到 $\xi=v\eta$。前因子 $\sin(v\eta)/v$ 至多线性增长，$\theta(v\eta)/v$ 模与 $|\eta|$ 同阶，且相位 $R(\theta(v\eta)-v\eta/b)$ 的各固定阶导数由 $C_j L(1+|\eta|)^3$ 控制。于是由余部估计再得各阶 Schwartz 界 $O_N(L^{-N})$，配对仍用反变换 $L^1$。其余平移和远段有 $|(\theta+2\pi l)/v|\gtrsim(1+|l|)/v$，对任意固定角导数阶 k，多付至多 $C_k v^{-1}(1+R+v^{-1})^k$。取衰减幂大于 $3k+3$、L 衰减再加 k，即可求和并吸收 $R=L/v^3$。在 $\pi$ 必须对两侧反射之和使用偶性。因 $B-\omega(\pi-x)$ 是 $x^2$ 的光滑非退化函数，反复用 $f'(x)/x=\int_0^1 f''(tx)dt$，六阶角控制转回三阶闭带控制。闭带配对得到 $O_N(L^{-N})$，覆盖了端点分布。

最后对 $m\ge3$ 求和，$\sum_m(A^{-N}+L^{-N})\lesssim_N\lambda^{-N}$ 对 $N>1$ 成立。先固定所需精度再增加分部次数即可得到任意目标幂。此时才令脉冲卷积宽度趋零，利用第一谐波收敛以及两个统一的绝对和界，得到 (13)。不需要交换 $R\to\infty$ 和逐个 m 的弱极限。

## 5　后续窄片写法

复核 `a8b93082149432cade3aa8f5b58a3b1ac8c74fa4` 对 HARMONICS.md 的修改。新版已明确频率泄漏、K 的依赖、大 v 总和和 $N>1$。末段的窄片方案也成立。把原环按角度比值细分为固定个光滑非负小片，支集落在 $[u,1.1u]$。令零端邻域充分小，$\omega(\theta_y)/u$ 下界可取 $0.98b$，上界为 $1.1b$。在细分后使 $|\kappa'|/\lambda\le0.02 b$，得到 $H'\in[0.96b,1.12b]$。取 $\chi$ 支于 $(0.9b,1.25b)$，在 $[0.95b,1.15b]$ 上及稍宽邻域为 1，则保留部的 $z>0.9$，故 $vz>2.7u>2\theta_y$。此时负间隔在整个保留区成立。对分割边缘原本的大参数片可能有子片落入小参数情形，此时原 $\lambda$ 也在一个固定有界区间，放大常数即可，或先分片再选择原 K。这里仅核对 R102 对该简化的说明，未读取分支中的其他路径。
