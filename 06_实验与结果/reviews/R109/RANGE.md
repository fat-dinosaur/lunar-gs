# R109　半径超量和零噪基线的同阶上下界

本页进一步估计 [LIMITS](LIMITS.md) 中尚未控制的量。沿用 [TANGENT](TANGENT.md) 的定义与 (23)、(26)–(29)，仍是固定 $0<B<\pi$、实奇单位球、$\|d\|_\infty\le D$。写 $\tau=R^{-1/3}$，$\sigma=h^{1/3}/25$。证明
$$
 \boxed{\begin{aligned}
 |m|/T&\le 1+O_{B,D}(\tau),\\
 |E(g)|/C&\le 1+O_B(\tau) \qquad (d=0).
 \end{aligned}} \tag{38}
$$
两条上界均不依赖 R103。结合 R103 的全轴构造及下文指明的零矩变体，有
$$
 \boxed{\begin{aligned}
 1+\sigma\tau-K_B R^{-1/2}
 &\le t_R/T\le T_R/T\le1+K_B\tau,\\
 1+\sigma\tau-K_B R^{-1/2}
 &\le G_R(0)/C\le1+K_B\tau .
 \end{aligned}} \tag{39}
$$
因此两种半径和零噪基线的**正超量都是** $\Theta_B(R^{-1/3})$，没有确定等价常数。第二行下界用到 R103 全轴引理证明的分段估计与严格转折余量，单独知道其最终范数不等式不算验证了变体。

## 1　两个试验函数共用一个端点估计

取 $\rho=1-\tau$ 和
$$
 D_\tau(z)=\left(\frac{1+\rho}{2}\frac{1-z}{1-\rho z}\right)^4,\qquad
 L_m=\frac{P_q I D_\tau}{O},\qquad L_0=\frac{P_q D_\tau}{O}.
$$
圆周 $|D_\tau|\le1$，$D_\tau(-q)=1+O(\tau)$。令 L 分别为 $L_m,L_0$，后者只在 $d=0$ 时使用。对 [TANGENT (24)](TANGENT.md) 相同的 A 与 F，两个配对依次为
$$
 \langle L_m A\rangle=D_\tau(-q)F(-q),\qquad
 \langle L_0 A\rangle=D_\tau(-q)(1-q^2)F'(-q)\quad(F(-q)=0).
$$
在第一式中取 $D_\tau F$ 在 $I=0$ 的常数项，第二式取一次项。也可用 $P_q I=(1-q^2)z/(1+qz)^2$ 和留数直接验证。先截 $A_+$ 再撤截断仍成立，因 $L_m$ 盘内解析，$L_0$ 只有 $-q$ 处单极点，$\langle L z^j\rangle=O_B(q^j)$ 对 $j\ge1$ 一致。负频替换代价 $O(R^{-1}\tau^{-1/2})$，这里 $\|L\|_1\lesssim\tau^{-1/2}$。

各阶导数在端距 r 的片上满足
$$
 |\partial_\theta^k L|\lesssim_k r^{-k}
 \begin{cases}
 r^{-3/2}\min(1,(r/\tau)^4), &\theta\to0,\\
 r^{1/2},&\theta\to\pi .
 \end{cases}
$$
和 (26) 一样先在两端距 $1/R$ 处光滑切除得到 t。此处 $\|L-t\|_1\lesssim R^{-7/2}\tau^{-4}+R^{-3/2}\lesssim R^{-3/2}$，$\|t''\|_1\lesssim\tau^{-5/2}+\sqrt R$。所以 (26) 的替换总误差至多
$$
 O(R^{-1/2}+R^{-1}\tau^{-5/2}).
$$
这个粗估计中的第二项是 $R^{-1/6}$，**不足以使用**。对零端改用三次分部积分，$\|t'''\|_1\lesssim\tau^{-7/2}+R^{3/2}\lesssim R^{3/2}$（零端 $r<\tau$ 的每片贡献 $O(r^{1/2}\tau^{-4})$）。于是 $|\langle t z^j\rangle|\lesssim R^{3/2}|j|^{-3}$，求和 $|j|\gtrsim R$ 并乘 $O(1+\sqrt{|j|/R})$ 只损 $O(R^{-1/2})$。故可用 (26)–(27)，误差 $o(\tau)$。

高端去掉 $r<R^{-2/5}$ 及固定内段、高端剩余片完全沿用 [TANGENT 第 2–4 节](TANGENT.md)，每个保留片的主质量现在为
$$
 V\,dl=|U|\,dl=|D_\tau|P_q\chi\,d\theta/\pi.
 \tag{40}
$$
所有片的总主质量至多 1。零端按同样的固定细分取 $\theta\in[a,1.2a]$。若 $a<\tau$，对 (27) 的 f 先乘 $e^{iR\xi/b}$，不改变逆变换的一范数。因为 $\theta(\xi)-\xi/b=O(\xi^3)$，一阶导数为 $O(\xi^2)$，对应的 $\Delta,M,K$ 可取 $a,a^{-1/2}(a/\tau)^4,1+Ra^3$。这些片贡献合计 $\lesssim R^{-1/2}\tau^{-1/2}=\tau$。

余下只需处理 $\tau\le a\le a_0$，$a_0$ 为充分小的固定常数。写
$$
 \lambda=Ra^3\ge1,\qquad \Delta\asymp a,\quad J\asymp a^2,\quad M\asymp a^{-1/2}
$$
（M 表示所用的上界尺度）。由 (28) 的证明，每片驻相积分误差 $\lesssim M\sqrt{\Delta J}/\lambda\lesssim a/\lambda$，可按二进片求和为 $O(\tau)$。现在需要 (30) 的局部版，不能把 $\lambda\gtrsim1$ 误作随 R 多项式增长。

## 2　小角片的高谐波估计

用 (28)–(30) 的 $\phi,V,\beta$，$l=1/b+O(a^2)$，$l=l_0+Js$。按 (40)，$JV/a$ 对 s 各阶有界，$\beta$ 各正阶导数有界。对每个固定整数 $N\ge1$，
$$
 \begin{aligned}
 \left|\int V e^{ip(R\phi+\beta)}\,dl\right|&\lesssim_N a\lambda^{-N} &&(p\ge1),\\
 \left|\int g(-Rl)V e^{ip(R\phi+\beta)}\,dl\right|&\lesssim_N a\lambda^{-N} &&(p\ge3).
 \end{aligned}\tag{41}
$$
第一行由 s 分部积分，$RJ\phi'\asymp\lambda$。第二行继续用 (30) 的 $f_p$、$u=\omega(a)$、$\eta$。这里必须保留小因子 a。

**低频部分。** 对 $(1-\eta)f_p$ 乘 $e^{iR\xi/b}$ 后写 $\xi=av$，积分相位为 $R[p\phi(l)-(l-1/b)av]$。在 $v\le2u/a$ 上，s 导数模至少 $c\lambda(p+|v|)$，高阶导数同阶有界。按 s 分部积分，$\beta$ 的代价至多每次 p，按 v 求导另损 $O(\lambda)$。在负无穷处为保留 v 衰减，先把 $\beta$ 并入相位。当 $\lambda$ 大于某固定常数时，一阶下界仍成立，高阶界不变，任意次分部积分均得到 $(\lambda(p+|v|))^{-1}$。若 $\lambda$ 有界，(41) 直接由 $|g|\le1$ 和 $\int V\lesssim a$ 得到，以下只考虑足够大的 $\lambda$。于是调制后函数及其一阶 v 导数均受 $C_N a\lambda^{-N}(1+|v|)^{-2}$ 控制。Plancherel 和 Cauchy 给逆变换一范数 $\lesssim_N a\lambda^{-N}$，缩放和线性调制不影响它，故低频部分满足要求。

**高频部分的系数。** 记
$$
 \alpha_j=\frac1\pi\int_0^\pi\cos(j\theta)
 \frac{\eta(\omega(\theta)) f_p(\omega(\theta))}{i\sin\omega(\theta)}\,d\theta .
$$
所求配对为 $\sum_{j\ge0}{}'u_j\alpha_j$。取光滑 $\chi_*(t)$，$t\ge-c_0$ 时等于 1，$t\le-2c_0$ 时为零，$c_0>0$ 足够小。设
$$
 d_j^*=\chi_*\big((j-R)/(Ra^2)\big)\alpha_j,
$$
负 j 延零。被舍去的项由 (23) 至多 $O(R^k q^{c_0Ra^2})$，其中 k 是固定常数，$Ra^2\ge R^{1/3}$。这对 (41) 的任意固定 N 都可忽略。这里 $d_j^*$ 与样本 d 无关。

对差分 $\nabla v_j=v_{j+1}-v_j$，任意固定 $k,N\ge0$ 有
$$
 |\nabla^k d_j^*|\lesssim_{k,N}
 a^{k+1}(\lambda+a|j-R|)^{-N}. \tag{42}
$$
说明如下。先在 $j\ge R-3c_0Ra^2$ 上估计 $\alpha_j$ 的差分。按 (30) 偶延拓。在 $\eta$ 支撑上 $\theta\ge1.5a$（负角用绝对值），而 $\theta_l\le1.2a$，故 $1-l|\omega'(\theta)|\gtrsim\theta^2$，这由零端展开及其余紧段的间隔给出。再把 $\theta$ 积分按 $|\theta|\asymp t\gtrsim a$ 二进分片，最远片跨 $\pm\pi$，$t\asymp1$。选小 $c_0$，则相位 $\pm j\theta-Rl\omega(|\theta|)$ 在每片的缩放变量下一阶导模至少
$$
 c(Rt^3+t|j-R|),
$$
二阶及以上的缩放导数至多同阶，因为 $\omega''=O(t)$。这里仅要求一阶导数的下界，反号支的一阶导数模可以更大。每次 j 差分给因子 $e^{\pm i\theta}-1$，模和缩放导数都是 $O(t)$。振幅分母与截断合计的缩放导数为 $O_k(1/t)$，由片宽 t 抵消。把 l 积分绝对估计为 $O(a)$，每片在 k 重差分后至多
$$
 C_{k,L}\, a\, t^k (Rt^3+t|j-R|)^{-L}.
$$
取 $L>N+k+1$ 即可求和得到 (42)，因为括号至少为 $(t/a)(\lambda+a|j-R|)$ 的常数倍。乘 $\chi_*$ 后每阶差分只增加 $(Ra^2)^{-1}=a/\lambda$ 的因子，固定 k 的过渡平移不影响下界。

**不能逐个取矩的绝对值。** 将 (42) 重合成为光滑乘子。令
$$
 B_a(\theta)=\sum_j d_j^*e^{i(j-R)\theta}.
$$
由 (42) 求和及离散分部求和，任意固定 $k,L,N$ 都有
$$
 |\partial_\theta^k B_a(\theta)|\lesssim_{k,L,N}
 a^{-k}\lambda^{-N}(1+|\theta|/a)^{-L},\qquad |\theta|\le\pi .
 \tag{43}
$$
确实 $((j-R)a)^k d_j^*$ 的 L 阶差分绝对和为 $O(a^L\lambda^{-N})$，只需在 (42) 增大衰减次数。用 $|e^{i\theta}-1|\gtrsim|\theta|$ 即得。

对 $u_j$ 求和对应的闭带乘子是
$$
 \frac{i\sin\xi}{2}\left[
 e^{iR\theta}B_a(\theta)+e^{-iR\theta}B_a(-\theta)\right],
 \qquad \theta=\omega^{-1}(|\xi|).
$$
在零附近先乘固定偶光滑截断，改用 $\theta$ 的奇延拓（括号关于 $\theta$ 为偶）。两项分别去掉 $e^{\pm iR\xi/b}$，写 $\xi=av$。由 (43)、$\sin\xi=O(a|v|)$ 及 $Ra|\theta'(\xi)-1/b|\lesssim\lambda v^2$，每项及其一阶 v 导数均为 $O_N(a\lambda^{-N}(1+|v|)^{-2})$。故此段逆变换一范数 $\lesssim_N a\lambda^{-N}$。

离零固定距离后，(43) 可任取 L。关于 $\theta$ 的四阶以内导数即使乘上 $O((R+1/a)^4)$，也可由 $R=\lambda/a^3$ 在 (43) 取更大 L、N 吸收，余量仍为 $O_N(a\lambda^{-N})$。在 $\pi$ 端合并后的括号光滑且关于 $\pi$ 偶，故改成 $\xi$ 后至二阶导数仍同阶。具体可写成 $\pi-\theta=\sqrt{B-|\xi|}$ 乘光滑正因子，偶函数按距离平方求两阶导由原函数到四阶导控制（两次利用 $F'(t)/t=\int_0^1 F''(vt)\,dv$）。由固定带上的 $C^2$ 配对界即得此处估计。于是高频部分也满足 (41)。这一步以频率集中和去线性调制避免了 $\sum|u_j\alpha_j|$ 的多余幂损失。

## 3　求和及应用

每片单独取 [TANGENT 第 4 节](TANGENT.md) 的 Fejér 核，阶数改为 $n=\lceil\lambda\rceil+1$。第一谐波归一损失 $O(1/\lambda)$ 乘该片主质量 $O(a)$。用 (41) 取 $N=3$，合计高次谐波误差 $O(a/\lambda)$ 以内。所有零端保留片的误差由
$$
 \sum_{a\gtrsim\tau}\frac{a}{Ra^3}\lesssim\frac1{R\tau^2}=\tau
$$
控制。连同 (40) 即得 $|\langle LA\rangle|\le1+O(\tau)$。用 $D_\tau(-q)=1+O(\tau)$、$F(-q)=-m/T$、零样本时 $E/C=(1-q^2)F'(-q)+O(R^{-1})$ 完成 (38)。取交替满额 $d=T_R\mathbf1$，因 $T_R\to T$，样本系数有界且 $s_R=1+O(R^{-1})$，得到 (39) 第一行上界。零样本取上确界给第二行上界。

## 4　零矩下界需对 R103 做的变更

(39) 第一行下界已经在 [BALANCE (16)](BALANCE.md) 审查。对第二行下界，使用 `0430ca6` 中 R103 的 `GLOBAL.md`。把该文 (1) 的 $\mathcal A_R=-OM_R/I$ 乘 $-I$，改成 $\widetilde{\mathcal A}_R=OM_R$，仍用 (3) 的积分合成 $\widetilde g_R$。这一变换不要求也不声称一般实轴有界函数乘该谱因子后保持范数。对具体相位检查如下。

* $-I(e^{i\theta})$ 为固定光滑因子，模 1，任意固定阶缩放导数有界，实系数对称性保持。因此 GLOBAL (6) 的片界及 (8) 的非驻估计不变阶，(9) 的驻相主项只改变相位。内段与 $\pi$ 端仍为 $1+O_B(R^{-1/2})$，包括无穷远。
* 零端转折前的 $O_B(|c|^{-3/2})$ 和转折后的 $1-c_B/(k\alpha)^2+O_B((k\alpha)^{-3})$ 主估计不变，可增大固定 K。$|c|\le K$ 时负相位振幅多乘 $-\overline{I(e^{it/k})}\to-1$，在固定 t 紧段一致。截断以外仍为 $O_B(L^{-3/2})$，故转折极限只换总符号。TRANSFER 的严格余量仍适用。于是 $\|\widetilde g_R\|_\infty\le1+K_B R^{-1/2}$。
* 新振幅解析且闭盘连续，所有负频精确为零。[BALANCE](BALANCE.md) 的双项反射公式给 $0\le i<R$ 的全部矩恰为零，无需补项。高阶矩用同一几何尾计算得到
$$
 E(\widetilde g_R)=\sqrt{\pi/h}\,\widetilde{\mathcal A}_R(-q)+O_B(R^{-1})
 =C M_R(-q)+O_B(R^{-1}).
$$
这次可以除以 $1+K_B R^{-1/2}$，零样本不变。由 $M_R(-q)=1+\sigma\tau+O_B(R^{-1/2})$ 得 (39) 的第二行下界。

## 5　两项直接后果

在上述假设下，[LIMITS (37)](LIMITS.md) 的 $e_R=G_R(0)-C$ 满足
$$
 C\sigma\le\liminf e_R/\tau\le\limsup e_R/\tau<\infty.
$$
因此 **恒取 $x=T$** 时
$$
 I_R(T)=\log R+\kappa_B+\frac1{2R}-\Theta_B(R^{-4/3}).
$$
这里最后一项指减去一个正量，阶数是 R 的负三分之四次幂。相反，未扣基线的比值在这一阶系数为零。没有证明 $e_R/\tau$ 收敛，也没有给出其最优常数。

若 $x_R-T>0$、$x_R\to T$ 且 $(x_R-T)/\tau\to+\infty$，则 $\delta=x_R-T_R\sim x_R-T$。此时 [LAYER](LAYER.md) 给 $G_R(x_R)\to-\infty$，[WEIGHTS](WEIGHTS.md) 给 $W_R\sim-R/\log(2x_R/\delta)$。更靠近 $T_R$ 的 $\log R/R$ 窄带仍应相对于实际有限窗半径定位，(39) 的阶数不足以确定它的精确中心。
