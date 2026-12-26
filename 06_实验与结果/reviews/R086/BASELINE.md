# R086　一维无噪中心导数恢复半径的首常数

令 $\mathcal B_B$ 为实轴有界实函数中分布谱支撑在 $[-B,B]$ 的类，取连续代表。$0<B<\pi$，$R\ge1$ 为整数。定义
$$
 D_R(0)=\sup\bigl\{|g'(0)|:\ g\in\mathcal B_B,\ \|g\|_\infty\le1,\
            g(n)=0\ (|n|\le R,\ n\in\mathbb Z)\bigr\}.
$$
这是 [R082 BASE](../R082/BASE.md) 的无噪基线。对任意一组已知样本，两个可行函数之差的一半满足上式的零样本约束，故两导数之差至多 $2D_R(0)$。取导数可行区间的中点即可达到此全局最坏误差上界。反向取零样本下的任一可行 $g$ 和 $-g$ 即知此界锐。

**定理。** 记 $b=\sin(B/2)$，$h=\cos(B/2)$，$q=\tan^2(B/4)=(1-h)/(1+h)$。则
$$
 \boxed{\displaystyle D_R(0)=\left(\pi\tan(B/4)+o(1)\right)q^R .} \tag{1}
$$
余项在 $B$ 限于 $(0,\pi)$ 的任一紧子集时一致。本节给出自包含证明。思路来自 [R077 LIMIT](../R077/LIMIT.md) 的载波分析与 [R080 TRANSFER](../R080/TRANSFER.md) 的联合极限，针对单列限幅为 1 的函数重新推导。全程无光学核、无平移、无半亮预算。

## 1　余弦矩和首个漏项

取奇部不改变中心导数，也不增大限幅。以下 $g$ 为实奇函数。以 $\mathcal P[e^{ix\xi}]=g(x)$ 规范其频谱。在固定紧支撑上
$|\mathcal P[f]|\le C\|g\|_\infty\|f\|_{C^2}$，由逆变换及两次分部积分可见。测试函数可先乘等于 1 于闭带邻域的光滑截断。非平凡情形允许谱为分布。

令
$$
 s(\xi)=\frac{\cos\xi-1+b^2}{b^2},\qquad
 \omega(\theta)=2\arcsin(b\sin(\theta/2)),\qquad
 s(\omega(\theta))=\cos\theta,\qquad 0\le\theta\le\pi .
$$
$T_j$ 为第一类 Chebyshev 多项式，$u_j=\mathcal P[i\sin\xi\,T_j(s)]$ 为实数。$\sin(n\xi)/\sin\xi$ 依次张成次数从 0 到 $R-1$ 的多项式空间，故窗内零约束等价于 $u_0=\cdots=u_{R-1}=0$。

需要两条估计。
$$
 |u_j|\le C_B\sqrt{j+1},\qquad
 \frac{\xi}{\sin\xi}=\sum_{j\ge0}c_j T_j(-s),\qquad
 c_j=q^j\sqrt{\frac{\pi}{hj}}\,(1+O_B(1/j))\quad(j\ge1). \tag{2}
$$
第一条可把 $T_j(s)$ 分成离带端距离 $d$ 的光滑二进片，$d$ 从固定长度降到 $\asymp j^{-2}$。每片长 $O(d)$，振幅 $O(1)$，导数 $O_B(j/\sqrt d+1/d)$，由 $T_j(\cos\theta)=\cos(j\theta)$ 得到。中心处另一平方根由 $s'(0)=0$ 抵消，固定中心片的导数为 $O_B(j)$。最小片保留原多项式并向外多延 $c/j^2$ 后光滑截断，双曲余弦公式给振幅 $O(1)$、导数 $O_B(j^2)$。各片之和在闭带邻域内仍是原乘子。每片 $a$ 的逆变换 $L^1$ 范数由带权 Cauchy–Schwarz 和 Plancherel 至多为 $C(\|a\|_2\|a'\|_2)^{1/2}\le C_B\sqrt j\,d^{1/4}$。求和即得，乘回 $i\sin\xi$ 只需两个平移。低阶直接处理。

第二条从 $\xi/\sin\xi=\int_0^\infty(\cosh v+\cos\xi)^{-1}dv$ 得出，等式由 $\tanh(v/2)$ 换元可验。写 $\gamma(v)=\operatorname{arcosh}((\cosh v+1-b^2)/b^2)$，几何展开给
$$
 c_j=\frac{2-\mathbf1_{j=0}}{b^2}\int_0^\infty
                   \frac{e^{-j\gamma(v)}}{\sinh\gamma(v)}dv .
$$
由 $\gamma(v)=-\log q+v^2/(4h)+O_B(v^4)$、$\sinh\gamma(0)=2h/b^2$，在零端以 $\sqrt{\gamma(v)-\gamma(0)}$ 换元，半正轴高斯积分给 (2)，其他部分指数更小。级数在闭带稍大的开邻域连同任意固定阶导数收敛，因为 $T_j$ 的指数增长底数可取任意接近 1。故可作用于分布谱。

对任意 $R\to\infty$ 和相应零样本的可行 $g_R$，由 (2) 取子列使 $u_{R+j}/\sqrt R\to a_j$ 对所有固定 $j\ge0$ 成立。$a_j$ 实且序列有界。记 $A(z)=\sum_{j\ge0}a_jz^j$，其边界 $A(e^{i\theta})$ 先作圆周分布。由 (2) 和几何可和控制，
$$
 \frac{(-1)^R g_R'(0)}{q^R}
   =\frac{(-1)^R}{q^R}\sum_{j\ge R}(-1)^jc_j u_j
   \longrightarrow \sqrt{\frac\pi h}\,A(-q). \tag{3}
$$

## 2　从全实轴限幅推出解析边界条件

定义
$$
 l(\theta)=1/\omega'(\theta),\quad
 k(\theta)=\sqrt{\pi l'(\theta)\omega'(\theta)/8},\quad
 \theta_l=l^{-1}(l),\quad
 \phi(l)=\theta_l-l\omega(\theta_l).
$$
函数 $l(\theta)$ 在正角开区间严格递增，由 $1/b$ 至无穷。$\phi'=-\omega(\theta_l)<0$、$\phi''=-\omega'(\theta_l)/l'(\theta_l)<0$。目标是证明
$$
 |A(e^{i\theta})|\le 2k(\theta)\sin\omega(\theta)\quad(0<\theta<\pi)
 \quad\text{几乎处处}. \tag{4}
$$

**正频恢复。** 对正频紧支撑测试 $f$，其支撑避开零。由于 $\mathcal P_R$ 为奇分布，
$$
 2\mathcal P_R[f]
   =\frac2\pi\sum_{j\ge R}u_j
      \int_0^\pi\cos(j\theta)\,\frac{f(\omega(\theta))}{i\sin\omega(\theta)}\,d\theta .
 \tag{5}
$$
确实，商在两端按偶性延拓光滑。余弦展开后，在正频上乘 $i\sin\xi$ 恢复 $f(\xi)$，负频支给 $-f(-\xi)$。常数项因 $u_0=0$ 消失，正频系数的归一化是 $2/\pi$。闭带端点无须排除。展开系数快速衰减，$T_j(s)$ 各固定阶导数只按幂增长，故闭带上的三阶导数以内一致收敛。要配对，可以在带外以端点三次 Taylor 多项式乘固定光滑截断，连续延拓至紧支撑 $C^3$。该延拓与原光滑测试之差在闭带上零至三阶导数全消失，贴着带端收缩截断后的 $C^2$ 范数趋零，故不改变配对。这里使用第 1 节的 $C^2$ 界。

**联合极限。** 在 $1/b<l<\infty$ 内部的任意紧段上，$dl$ 经 $l\mapsto(l,R\phi(l)\bmod 2\pi)$ 推前弱收敛到 $dl\,d\alpha/(2\pi)$。这是因为 $\phi'\ne0$，可先逐谐波分部积分再稠密逼近。乘 $g_R(-Rl)$ 后另取子列，在穷竭的内紧段上同步取测度弱极限。由 $|g_R|\le1$，对任一连续测试的积分模不超过测试模对无权极限的积分。故所得联合极限为
$$
 G(l,\alpha)\,dl\,d\alpha/(2\pi),\qquad G\ \text{实值},\quad |G|\le1.
$$
为求第 $m\ge1$ 个谐波，取内紧支撑光滑 $\chi$，有
$$
 \int \chi(l)g_R(-Rl)e^{-imR\phi(l)}dl
 =\mathcal P_R[f_R],\qquad
 f_R(\xi)=\int\chi(l)e^{-iR(m\phi(l)+l\xi)}dl .
$$
在闭带内负频及零的固定邻域上 $f_R$ 连同前两阶导数任意次快速衰减，因为 $l$ 相位导数与零隔开。借第 1 节的分布界可平滑切除这部分，再用 (5)。

**高谐波。** 若 $m\ge2$，(5) 中相位为 $-R(m\phi(l)+l\omega(\theta))\pm j\theta$，$j\ge R$。若 $l$ 导数为零，必 $\omega(\theta)=m\omega(\theta_l)$。在正角部分这蕴含 $\theta>\theta_l$，故 $l\omega'(\theta)<1$，$\theta$ 导数不可能同时为零。靠 $\pi$ 端以偶性延至整圆，负角用绝对值，零附近已切除。由紧性，对 $j/R$ 有界时梯度模至少 $c(R+j)$，$j/R$ 大时直接用 $\theta$ 导数。沿梯度方向分部积分任意次，余项 $O_N((R+j)^{-N})$ 乘以 $O(\sqrt{j+1})$ 后求和仍趋零。故 $G$ 的所有高谐波都为零。

**第一谐波。** 若 $m=1$，对 $\xi=\omega(\theta)$ 相位 $l\mapsto \phi(l)+l\omega(\theta)$ 仅在 $l=l(\theta)$ 驻相，驻值 $\theta$。在包含 $\chi$ 对应驻点的固定内角段上
$$
 f_R(\omega(\theta))
  =\frac{e^{-iR\theta+i\pi/4}}{\sqrt R}
     \left[\chi(l(\theta))\sqrt{\frac{2\pi l'(\theta)}{\omega'(\theta)}}
                + O_{C^4}(R^{-1})\right] .
$$
局部取带符号平方根把相位差化为 $-y^2/2$，Jacobian 在驻点为 $1/\sqrt{-\phi''}$。紧支撑振幅的 Fourier 变换及其固定阶参数导数快速衰减，振荡高斯积分给 $e^{i\pi/4}\sqrt{2\pi/R}$ 和因子 $e^{-i\zeta^2/(2R)}$，后者与 1 的差模至多 $\zeta^2/(2R)$。可先加正阻尼再取极限。非驻相部分连同各固定阶导数快速衰减。因此余项足以在 (5) 中对 $\cos((R+j)\theta)$ 的两支分别分部积分四次，再乘 $|u_{R+j}|/\sqrt R\le C_B\sqrt{1+j}$ 求和。只有正支与 $e^{-iR\theta}$ 相消，留下 $e^{ij\theta}/2$。换元回 $dl=l'd\theta$ 得
$$
 \Gamma(l)=\int_0^{2\pi}G(l,\alpha)e^{-i\alpha}\frac{d\alpha}{2\pi}
 =\frac{-ie^{i\pi/4}}{\sqrt{2\pi l'(\theta)\omega'(\theta)}}\,
       \frac{A(e^{i\theta})}{\sin\omega(\theta)},\quad \theta=\theta_l . \tag{6}
$$
系数核算为 $\tfrac12\cdot\tfrac2\pi\cdot\tfrac12\cdot\sqrt{2\pi l'/\omega'}/l'$。依次来自奇谱的正支、余弦展开、相消的复相位、驻相及换元。

由于 $G$ 实且高谐波全消失，$G=G_0(l)+2\Re(\Gamma(l)e^{i\alpha})$ 几乎处处。限幅恰给 $|G_0|+2|\Gamma|\le1$，故 $|\Gamma|\le1/2$。式 (6) 先按分布成立，随后给出 $A$ 在内段的函数代表及 (4)。这里若只用单复振幅的绝对值，会漏掉因子 2。

## 3　外函数可直接写出

由 $\omega'=b\cos(\theta/2)/\sqrt{1-b^2\sin^2(\theta/2)}$ 算得
$$
 \begin{aligned}
 W(\theta)&=2k(\theta)\sin\omega(\theta)
   =\sqrt\pi\,b h\,\frac{\sin^{3/2}(\theta/2)}{\cos^{1/2}(\theta/2)}\\
   &=\frac{\sqrt\pi\,b h}2
      |1-e^{i\theta}|^{3/2}|1+e^{i\theta}|^{-1/2}.
 \end{aligned}
$$
该权可积。$A$ 的负角按实系数共轭，故去掉两个端点后所得代表是圆周 $L^1$ 函数。若原分布与代表的差支撑在 $0,\pi$，它由有限个点质量及其导数组成（由有限阶界和局部 Taylor 截断可见），Fourier 系数为 $p(n)+(-1)^n r(n)$，其中 $p,r$ 为多项式。负频端原分布系数为零，$L^1$ 代表的系数趋零。取负奇、负偶两条子列得 $p=r=0$。因此 $A$ 的边界确属 $L^1$，负阶系数全零，其 Poisson 延拓为解析 $H^1$ 函数。

取
$$
 O(z)=\frac{\sqrt\pi\,b h}2(1-z)^{3/2}(1+z)^{-1/2}
$$
在零点取正分支。$O$ 解析无零，径向 $L^1$ 收敛，模边界为 $W$。由 (4) 有 $|A/O|\le1$ 在边界几乎处处。为确保盘内也成立，可先乘 $\big(\frac{1+r}2\frac{1-z}{1-rz}\big)^2$，$0<r<1$。该因子模不超过 1，除以 $O$ 后有界解析。乘后的商为 $H^1$，故是其边界的 Poisson 延拓，模至多 1。令 $r\uparrow1$ 即得 $|A|\le |O|$ 在盘内。结合 (3)，
$$
 \limsup \frac{D_R(0)}{q^R}
 \le\sqrt{\frac{\pi}{h}}O(-q)
 =\frac{\pi b}{1+h}=\pi\tan(B/4).
$$
此处可先选取逼近上确界至 $o(q^R)$ 的场，再取实现上极限的子列。

## 4　用实正弦合成达到常数

先固定 $0<\rho<1$，取
$$
 A_\rho(z)=O(z)\left(\frac{1+\rho}2\frac{1-z^2}{1-\rho z^2}\right)^6,
 \qquad
 U_R(\theta)=\frac{2\sqrt R}{\pi}\Re\!\left(e^{iR\theta} A_\rho(e^{i\theta})\right),
$$
$$
 g_R(x)=\int_0^\pi \frac{\sin(x\omega(\theta))}{\sin\omega(\theta)}U_R(\theta)\,d\theta .
 \tag{7}
$$
$|A_\rho|\le W$，附加因子给两端高阶零。积分绝对收敛，$g_R$ 实奇，谱为支撑于闭带的有限测度。对 $\sin(x\omega)$，正负频支分别为 $\delta_\omega/(2i)$ 和 $-\delta_{-\omega}/(2i)$。因此 (7) 的 $u_j$ 恰为 $\int_0^\pi U_R(\theta)\cos(j\theta)d\theta$。$A_\rho$ 的系数均实且只有非负频，故 $u_j=0$ 对 $j<R$，$u_{R+j}=\sqrt R[z^j]A_\rho$ 对 $j\ge0$。这也直接核对了 $2/\pi$ 的归一化。

**全域限幅。** 用 $\sin(x\omega)=\Im e^{ix\omega}$，将 (7) 写成 $\sqrt R/\pi$ 乘两项振荡积分再取虚部。相位为 $x\omega\pm R\theta$，振幅为 $A_\rho/\sin\omega$ 与 $\bar A_\rho/\sin\omega$，模均不超过 $2k$。先在离端点至少 $\delta>0$ 的内段作光滑截断，取值在 $[0,1]$。两个相位至多一个有驻点，且 $|x|/R=l(\theta)$。若驻点位于略宽内段，参数 $|x|/R$ 处于固定紧区间，按第 2 节的驻相论证，上界为
$$
 \frac{\sqrt{2\pi}}{\pi\sqrt{l|\omega''|}}\,2k+o(1)
   =1+o(1),\qquad l|\omega''|=l'\omega'.
$$
略宽内段也无驻点的相位，其一阶导模至少 $c_\delta(R+|x|)$，分部积分后为 $o(1)$。这一处理覆盖移动驻点穿过内截断边界。

角端须在整个实轴一致控制。由外函数的显式幂次，距 0 和 $\pi$ 为 $s$ 的二进片上振幅模与片长乘一阶导数模分别为 $O_\rho(s^{13/2})$ 与 $O_\rho(s^{11/2})$。若 $|x|\le R/2$，一阶相位导数单调且模至少 $R/2$，积分后乘 $\sqrt R$ 总计 $O_\rho(R^{-1/2})$。否则由
$$
 -\omega''(\theta)=\frac{b h^2\sin(\theta/2)}{2(1-b^2\sin^2(\theta/2))^{3/2}}
$$
可知二阶导模在两端各片分别至少 $c_B R s$、$c_B R$。设下界为 $L$，按一阶导模是否小于 $\sqrt L$ 切分，短段长至多 $2/\sqrt L$，其余段按单调一阶导数分部积分。故两端每片乘 $\sqrt R$ 后至多 $C_\rho s^6$ 与 $C_\rho s^{11/2}$。对 $s\lesssim\delta$ 求和再令 $\delta\downarrow0$，得到 $\limsup_R\|g_R\|_\infty\le1$。这覆盖了靠近 $|x|/R=1/b$ 的退化驻点、$|x|/R\to\infty$ 及负实半轴。

将 (7) 除以 $\max(1,\|g_R\|_\infty)$，不改变零样本约束。用 (3) 得下极限至少 $\sqrt{\pi/h}A_\rho(-q)$。在此之后才令 $\rho\uparrow1$，即得 (1)。若带宽在紧集变化，沿任一 $B_R\to B_*$ 的子列，上界以内紧段测试并使用各自 $\phi_R$，下界在固定 $\rho$ 使用各自显式 $O_R$，所有局部驻相、端点和几何尾界一致。故余项如定理所述。

**与 R082 的接口。** 其式 (B) 已有噪声增量的加法常数。由 (1) 合并，在 $\epsilon=q^R$ 时，足够大 $R$ 有
$$
 \frac{D_R(q^R)}{q^R}
 =\log R+\gamma_E-\log h+\pi\tan(B/4)+o(1).
$$
这里 $\gamma_E$ 为 Euler 常数。若 $\epsilon\ll q^R$，(1) 的余项仍是 $o(q^R)$，不能代替 R082 在增量公式里扣掉的精确 $D_R(0)$。
