# R109　等号处对任意输入的定量切线上界

[有限窗配平](BALANCE.md) 的最后一问需要 $o(R^{-1/3})$ 上界。这里给出 $O_B(R^{-2/5})$。这条上界不用 R103 的构造。核心是只估计等号的**切线泛函**，其对应的圆周权在转折端有二阶零点。用有限三角多项式检验实轴限幅，高次奇谐波落入已知小矩或无驻点区。没有假定一般输入的谱为测度。

## 1　命题和圆周恒等式

用 [CHECK](CHECK.md)、[BALANCE](BALANCE.md) 记号。固定 $0<B<\pi$，$g$ 是单位球实奇带限场，$d_n=(-1)^{n-1}g(n)/(Rq^R)$，$\|d\|_\infty\le D$，D 固定，$m=\sum\pi_n d_n$。以下常数可依赖 B 和 D。则
$$
 \boxed{\left|E(g)/C+2q m/T\right|\le 2+O(R^{-2/5}).} \tag{21}
$$
因此一致地，对 $0\le x\le D$，
$$
 G_R(x)\le P(x)+O(R^{-2/5}),\qquad P(x)=2C-2Cqx/T. \tag{22}
$$

设 $g(t)=\mathcal P[e^{it\xi}]$，$s(\xi)=(\cos\xi-h^2)/b^2$，
$u_j=\mathcal P[i\sin\xi\,T_j(s(\xi))]$。由 [R093 (3)–(6)](../R093/LIMIT.md)，
$$
 |u_j|\lesssim\sqrt{1+j},\qquad
 |u_j|\lesssim R q^{R-j}\quad (0\le j<R).
 \tag{23}
$$
定义 $a_j=(-1)^R u_{R+j}/\sqrt R$ 对 $j\ge -R$，在 $j=-R$ 再乘半权，以下为零。这里的 $a_j$ 只在本证明暂指载波系数。令
$$
 A_+(z)=\sum_{j\ge0}a_jz^j,\qquad
 A(z)=A_+(z)-q c_* m/(z+q),\qquad F(z)=I(z)A(z)/O(z).
$$
$I=(z+q)/(1+qz)$，$O=(\sqrt\pi b h/2)(1-z)^{3/2}(1+z)^{-1/2}$。F 在开盘内解析，**没有**假定 $|F|\le1$。由 (23) 与余量的几何尾展开，
$$
 F(-q)=-m/T,\qquad
 E(g)/C=-2(1-q)F(-q)+(1-q^2)F'(-q)+O(R^{-1}).
$$
的确 $E(g)=\sqrt{\pi/h}\, A_+(-q)+O(R^{-1})$，再取 $A=(1+qz)OF/(z+q)$ 的正则项。

圆周均值记为 $\langle\cdot\rangle$，$z=e^{i\theta}$。取
$$
 P_q=\frac{1-q^2}{|1+qz|^2},\quad
 W=2(1-\Re I)P_q,\quad
 L=-\frac{WI}{O}=\frac{(1-I)^2 P_q}{O}.
$$
$P_q\,d\theta=d\arg I$，$W\ge0$，$\langle W\rangle=2$。于是
$$
 (1-q^2)F'(-q)-2F(-q)
   =\langle L A\rangle
   =\sum_{j\in\mathbb Z}a_j\langle L z^j\rangle+O(R^{-1}).
 \tag{24}
$$
为避免在圆周直接乘分布，先把 $A_+$ 截成任意多项式。把 $P_q$ 写成 $(1-q^2)z/[(1+qz)(z+q)]$，则 $LA/z=(1-I)^2(1-q^2)F/(z+q)^2$。因 $I'(-q)=1/(1-q^2)$，留数正是 (24) 左边。截断后的 $LA/z$ 在两端连续延零，故内圆趋于单位圆时可直接取极限。特别 $F\equiv-1$ 对应正值 2。化简得到
$$
 L(z)=\frac{2(1-q)^2(1-q^2)}{\sqrt\pi b h}\,
 \frac{z\sqrt{1-z^2}}{(1+qz)^3(z+q)}. \tag{25}
$$
故正 j 的 $\langle L z^j\rangle$ 按 $O(q^j)$ 衰减，截断可撤去。负频列由 [R093 (5)](../R093/LIMIT.md) 替换，误差绝对和 $O(R^{-1})$。式 (25) 同时给出两端距 r 上 $|\partial_\theta^k L|\lesssim_k r^{1/2-k}$。若少掉 $1-\Re I$，零端估计就不成立。

## 2　换回实轴测试，端点有统一误差

先用实偶光滑截断 $\chi_R$ 在两个端距 $r\le1/R$ 时取零，$r\ge2/R$ 时取一，$0\le\chi_R\le1$，过渡导数按端距缩放有界。令 $t=L\chi_R$。把 (24) 的 L 换为 t 至多损失 $O(R^{-1/2})$。在 $|j|\le 2R$ 用 $\|L-t\|_1\lesssim R^{-3/2}$ 及 $|a_j|\lesssim1$。在 $j>2R$ 用 L 的几何界及
$$
 |\langle t z^j\rangle|\lesssim R^{1/2}j^{-2},
 \qquad |a_j|\lesssim \sqrt{j/R}.
$$
前式由 $\|t''\|_1\lesssim\sqrt R$。同一估计允许把 (24) 改成
$$
 \mathcal L(t)=\frac{(-1)^R}{\sqrt R}
 \sum_{j\in\mathbb Z}u_{|j|}\langle t z^{j-R}\rangle
 \tag{26}
$$
而只再损失 $O(R^{-1/2})$，新加的 $j<0$ 项按 $(R+|j|)^{-2}$ 求和，零阶从半权改全权同样安全。

写 $\omega(\theta)=2\arcsin(b\sin(\theta/2))$，$\theta=\theta(\xi)=\omega^{-1}(\xi)$ 对 $0<\xi<B$。在该段取
$$
 f(\xi)=i\sin\xi\, t(\theta)e^{-iR\theta},\qquad
 \Phi(x)=\frac1{2\pi}\int_0^B f(\xi)e^{ix\xi}\,d\xi
$$
并将 f 延零。由 (26) 的余弦级数、
$t(-\theta)=\overline{t(\theta)}$ 和 $\mathcal P$ 的实奇对称性，
$$
 \mathcal L(t)=\frac{2(-1)^R}{\sqrt R}\Re\,\mathcal P[f]
 =2(-1)^R\sqrt R\Re\int_{\mathbb R}g(-Rl)\Phi(Rl)\,dl . \tag{27}
$$
为核对二倍数，在正频带合并 $\pm j$ 得到 $i\sin\xi\,\Re(t e^{-iR\theta})$。同一奇函数在负带的贡献等于正带，在正带 $-\overline f$ 与 f 的配对互为共轭。分布配对的合法性如下。固定紧谱邻域用两次分部积分即可由测试函数 $C^2$ 范数控制配对。余弦级数与其任意固定阶导数在闭带一致收敛，因为系数快衰而 $T_j$ 在 $[-1,1]$ 上各阶导数仅多项式增长。可按两端 Taylor 多项式配固定截断作 $C^2$ 延拓。两个延拓在闭带相同，差到二阶 jet 都为零，在宽度趋零的边缘截掉差不影响配对。故 (26)–(27) 也适用于闭带分布谱。

在 $0<\theta<\pi$ 作非负光滑分割，其片宽与端距同阶，缩放后各阶导数有界。可固定细分使每片都包含于 $[a,1.2a]$，a 为该片的左端。内紧段只需有限片，两端二进分片，共 $O(\log R)$ 片。负角共轭延拓。以下 t 可指分片后的一项。先去掉零端 $a<R^{-1/5}$ 和高端 $\pi-a<R^{-2/5}$ 的片。

确实，若 f 在宽度 $\Delta$ 上模至多 M，导数至多 $M K/\Delta$，$K\ge1$，则 $\|\Phi\|_1\lesssim M\sqrt K$。在 $|x|\le K/\Delta$ 用 Plancherel 与 Cauchy，在其余部分用 $x\Phi$ 的二范数。两端取 $r$ 为片端距，有
$$
 \begin{array}{c|ccc|c}
 &\Delta&M&K&R^{-1/2}\|\Phi\|_1\ \text{的上界阶}\\ \hline
 0&r&r^{3/2}&1+Rr&r^2+R^{-1/2}r^{3/2}\\
 \pi&r^2&r^{1/2}&1+Rr&r+R^{-1/2}r^{1/2}
 \end{array}
$$
由 $\sin\omega$、$\omega'$ 及 (25) 直接可见。故全部去掉的片由 (27) 至多贡献 $O(R^{-2/5})$。

## 3　保留片的驻相，按积分范数计误差

设 $l=l(\theta)=1/\omega'(\theta)$，$l'(\theta)>0$，$\theta_l$ 为逆映射。记
$$
 \phi(l)=l\omega(\theta_l)-\theta_l,\qquad
 U(l)=\frac{e^{i\pi/4}\sin\omega(\theta_l)\,t(\theta_l)}
 {\sqrt{2\pi\,d^2\theta/d\xi^2\,(\omega(\theta_l))}} .
$$
$\phi'(l)=\omega(\theta_l)>0$，U 在对应片外延零。每个保留片上
$$
 \sqrt R\int\left|\Phi(Rl)-R^{-1/2}U(l)e^{iR\phi(l)}\right|\,dl
 \lesssim 1/R . \tag{28}
$$
此处是 $l\xi-\theta(\xi)$ 的负二阶导产生 $e^{-i\pi/4}$，再乘 f 内的 i。

具体地，令 $\Delta$ 为 $\xi$ 宽、$J$ 为 l 宽，$\Lambda=R\Delta J$。由 $\omega'=b\cos(\theta/2)/(1-b^2\sin^2(\theta/2))^{1/2}$，两端和内段的尺度为
$$
 \begin{array}{c|cccc}
 &\Delta&J&\Lambda&M\\ \hline
 0&r&r^2&Rr^3&r^{3/2}\\
 \pi&r^2&1/r&Rr&r^{1/2}\\
 \text{内}&1&1&R&1
 \end{array}
$$
取片心 $\xi_0,l_0$，$\xi=\xi_0+\Delta v,\ l=l_0+Js$。去掉常相后，相位为 $\Lambda(sv-Q(v))$，$Q$ 由 $\theta$ 减常数与线性项后除以 $\Delta J$。在稍宽固定的缩放片，$Q''\asymp1$ 且固定各阶导数有界。零端用 $\theta(\xi)=\xi/b+c_B\xi^3+O_B(\xi^5)$ 且 $c_B>0$，高端用 $\pi-\theta(\xi)=\sqrt{B-\xi}$ 乘光滑正函数。振幅除 M 后在缩放变量各阶有界。

对有界 s，驻点近片时把相位差化成负平方的一半，变换和逆变换的导数由 $Q''$ 上下界和高阶导数控制。平滑紧支撑振幅的 Fourier 变换二阶绝对矩有界，振荡高斯的 Fourier 乘子去首项后由 $\zeta^2/(2\Lambda)$ 控制，故余项 $O(\Lambda^{-3/2})$。驻点离开稍宽片时两次分部积分给 $O(\Lambda^{-2}(1+|s|)^{-2})$。这些界合计在 (28) 左边至多
$\sqrt R\,M\Delta J\Lambda^{-3/2}=M\sqrt{\Delta J}/\Lambda\lesssim1/R$。没有在无穷 l 区间上直接积分点态常数。

令 $t=L\chi$，$\chi$ 是该片所占的非负截断。由
$|O|=\sqrt{\pi l'(\theta)\omega'(\theta)/2}\sin\omega(\theta)$
精确有
$$
 |U(l)|\,dl=|O|\,|t|\,d\theta/\pi=W\chi\,d\theta/\pi . \tag{29}
$$
因此各片的积分质量相加不超过 2。余下必须把 (27) 的第一谐波 $2\cos$ 以系数 1 而不是 $4/\pi$ 控制。

## 4　有限谐波测试

写 $U=V e^{i\beta}$，$V=|U|$。在每个保留片取 $\beta=\arg(e^{i\pi/4}L)$ 的光滑支，不需要除以会消失的截断。按上一节的缩放变量 s，$\beta$ 各正阶导数有界，$J V$ 及各阶导数也一致有界，由 (25)、(29) 可见。对任意固定 $A>0$，一致于所有保留片，
$$
 \begin{aligned}
 \int V e^{ip(R\phi+\beta)}\,dl &=O_A(R^{-A}) &&(1\le p\le R),\\
 \int g(-Rl)V e^{ip(R\phi+\beta)}\,dl &=O_A(R^{-A}) &&(3\le p\le R).
 \end{aligned}\tag{30}
$$
这里 p 是整数。第一行按 s 分部积分即可。$J\phi'$ 的量级在零端为 $r^3$，在高端为 $1/r$，在内段为常数，其缩放导数也受同阶控制。故每次至少得到 $(R^{2/5}p)^{-1}$，对 $e^{ip\beta}$ 求导至多损 p。

第二行用 $\mathcal P$ 配对
$$
 f_p(\xi)=\int V(l)e^{ip\beta(l)}
            e^{iR(p\phi(l)-l\xi)}\,dl.
$$
置 $u=\omega(a)$，a 为该片左端，取光滑 $\eta(\xi)$ 在 $\xi\le1.5u$ 为 0，在 $\xi\ge2u$ 为 1，过渡按 u 缩放。

* 对 $(1-\eta) f_p$，在固定闭带邻域中需估计的部分满足 $p\phi'(l)-\xi\ge pu/3$。相位一阶 s 导数至少 $RpJu/3$，高阶导数为 $O_k(RpJu)$，$RJu\gtrsim R^{2/5}$。分部积分 N 次得 $O_N(R^{-2N/5})$，已允许振幅求导损失 $p^N$。求至多两阶 $\xi$ 导数另付固定多项式因子即可，因为 $u\gtrsim R^{-1/5}$，$|l|+J\lesssim R^{2/5}$。由分布的 $C^2$ 界，此部分任意幂小。
* 对 $\eta f_p$，当 $1.5u\ge B$ 时带上为零。否则只需考虑 $1.5u<B$，这使 l 有统一上界。按奇谱的余弦展开，配对是
$$
 \frac1\pi\sum_{j\ge0}{}'u_j
  \int_0^\pi \cos(j\theta)\,
  \frac{\eta(\omega(\theta)) f_p(\omega(\theta))}{i\sin\omega(\theta)}\,d\theta .
$$
撇号只在零阶乘半。该式把正频测试作奇延拓后除二，合法性同 (27)。$j<R-\sqrt R$ 的总和由 (23) 指数压低，分母至多损 $O(1/a)$。其余 j 先在每项代入 l 积分，考察 $\pm j\theta-Rl\omega(\theta)$。用偶延拓至 $[-\pi,\pi]$，不会在 $\pi$ 留下边界项。正角支撑上 $\theta\ge1.5a$，因 $\omega$ 凹且 $\omega(0)=0$。相对地 $\theta_l\le1.2a$，从而
$$
 l|\omega'(\theta)|\le\frac{\omega'(1.5a)}{\omega'(1.2a)}
 \le1-c_B a^2 .
$$
负角用偶延的 $\omega(|\theta|)$ 给相同模界。最后一步由零端二次展开和其余紧段的严格单调性。因 $a\ge R^{-1/5}$，$Ra^2\gg\sqrt R$，故相位一阶导模至少 $c_B'(R+j)a^2$，高阶至多 $C_k(R+j)$。振幅 $\eta(\omega)/\sin\omega$ 的第 k 阶导数至多 $C_k a^{-1-k}$。于是每个 j 项在乘 $u_j$ 前由 N 次分部积分控制为
$$
 C_N a^{-1}\big((R+j)a^4\big)^{-N}.
$$
具体说，每个相位导数倒数提供 $(R+j)^{-1}a^{-2}$，每次再求导至多损 $a^{-2}$，l 积分只需 $\int V\le2$。由 (23) 求和至多 $C_N a^{-1} R^{3/2}(Ra^4)^{-N}$，而 $Ra^4\ge R^{1/5}$。这给出第二行的任意幂界，不需要对 p 固定后另取极限。两行的负谐波由共轭得到。

现在取 Fejér 核 $K_R(\alpha)=|\sum_{j=0}^{R-1}e^{ij\alpha}|^2/R$，均值 1，$\rho=1-1/R$。令
$$
 J_R(\alpha)=\frac{K_R(\alpha)-K_R(\alpha-\pi)}{2\rho},\quad
 B_R(\alpha)=\frac{K_R(\alpha)+K_R(\alpha-\pi)}{2\rho}.
$$
$J_R$ 等于 $2\cos\alpha$ 加次数不超过 $R-1$ 的高阶奇谐波，$|J_R|\le B_R$，$B_R$ 的常数项是 $1/\rho$，所有系数绝对值一致有界。故取 $\alpha=R\phi+\beta$，用 (30) 第二行、$|g|\le1$、(30) 第一行依次得
$$
 \left|2\int g(-Rl)V\cos\alpha\,dl\right|
 \le\int V B_R(\alpha)\,dl+O(R^{-2})
 =\rho^{-1}\int V\,dl+O(R^{-2}).
$$
次数随 R 增长已包含在 (30) 的一致估计内。由 (27)–(29) 求和，保留片总贡献至多 $2+O(R^{-1}\log R)$。加回截去片和端点余项，由 (24) 即得 (21)。

## 5　回到预算

恢复 $a_n$ 表示 [CHECK](CHECK.md) 的截断权。置 $z_n=x-d_n\in[0,2x]$。由 (21) 和 $s_R=1+O(R^{-1})$，
$$
 q^{-R}g'(0)-xRA_R
 \le P(x)+O(R^{-2/5})+
 \sum_{n=1}^R z_n\big((2Cq/T)\pi_n-Ra_n\big).
$$
在 $y_n\le(3/4)\log R$，$\psi_n\gtrsim R^{-5/4}/\sqrt{\log R}$，由 [CHECK 第 1 节](CHECK.md) 有 $a_n\ge\psi_n/2$，从而括号非正。在余段用 $a_n\ge0$ 和 $\sum\pi_n=O(R^{-3/4})$（仅对余段求和，比较递减高斯尾积分）。所以取上确界得到 (22)。所用 $2/5$ 是便于分片的可证指数，不主张最优。

## 6　等号处所有最优规则

现在才引入 R103 的全轴引理，取 [BALANCE (18)](BALANCE.md) 的 $x_+$。对 $x_R\to T$ 且 $\limsup R^{1/3}(x_R/T-1)<\sigma$，有 $x_+-x_R\gtrsim R^{-1/3}$。每个最优斜率都满足
$$
 W_R(x_R)\ \ge\ \frac{G_R(x_+)-G_R(x_R)}{x_+-x_R}
 \ \ge\ G'(T)-O\!\left(\frac{R^{-2/5}}{x_+-x_R}\right).
$$
反向取固定 $0<a<T$，由 $W_R(x_R)\le(G_R(x_R)-G_R(a))/(x_R-a)$、(22) 和固定内点极限，$\limsup W_R\le G'(T)+C(T-a)/T^2$。再令 $a\uparrow T$，即 [SIDES (1)](../R102/SIDES.md) 的上限。得到
$$
 \boxed{W_R(x_R)\to -2Cq/T,\qquad
 N_R(x_R Rq^R)=\log R+\kappa_B+\frac{h^2+2h-1}{4hR}+o(R^{-1}).} \tag{31}
$$
同样的推论只需 $x_R\to T$ 且 $(x_+-x_R)/R^{-2/5}\to+\infty$。上式是任意最优规则的绝对权和，和增量的 $1/(2R)$ 不同。奇投影不增残差与权和，正预算下若权和严格变小就违反最优性，所以任意最优线性规则也有同一结论。全列形状只就奇规则或作奇投影后的列而言。

## 7　复核补强

在 (21)–(22) 可把 $O(R^{-2/5})$ 改成 $O(R^{-1/2})$。原证明已足以得 (31)，这里单列所需改动。第 2 节零端截在 $R^{-1/4}$，高端截在 $R^{-1/2}$。端片与 (26) 的误差都至多 $O(R^{-1/2})$，(28) 同前。(30) 第一行和第二行的 $1-\eta$ 部分用 $RJu\gtrsim R^{1/4}$，其余链式求导仅损固定幂。对 $\eta$ 部分，把低矩分界改为 $R-R^{1/4}$，仍有指数小尾。正角支撑上 $\theta_l\le0.8\theta$，所以
$$
 l\omega'(\theta)\le\omega'(\theta)/\omega'(0.8\theta)\le1-c_B\theta^2.
$$
对 $Q=\pm j\theta-Rl\omega(\theta)$，$|Q'|\gtrsim(R+j)\theta^2$，因为 $R\theta^2\gtrsim R^{1/2}\gg R^{1/4}$。又 $|\partial^kQ'|\lesssim_k(R+j)\theta^{2-k}$ 对 $k\ge1$ 成立，由 $\omega''=O(\theta)$。求导得 $|\partial^k(1/Q')|\lesssim_k(R+j)^{-1}a^{-2-k}$，负角同理。因此每次分部积分只损 $a^{-3}$，$Ra^3\ge R^{1/4}$ 足以在求和后保持任意幂衰减。预算比较的尾部仍为 $O(R^{-3/4})$。

所以只要 $x_R\to T$ 且 $R^{1/2}[T(1+\sigma R^{-1/3})-x_R]\to+\infty$，仍有 (31)。在 $x_R=T$ 还有单边速率 $W_R(T)\ge G'(T)-O_B(R^{-1/6})$。没有从左内点极限推出反向同速界。
