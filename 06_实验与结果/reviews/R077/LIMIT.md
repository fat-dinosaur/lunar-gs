# R077　无噪归一化极值的极限

[临界提升与分离](SPLIT.md) · [预登记](PLAN.md)

本节只用一维有界物面的约束，不限制其谱总变差。令 $b=\sin(B/2),h=\cos(B/2),q=\tan^2(B/4)$，$\omega=2\arcsin(b\sin(\theta/2))$，$0\le\theta\le\pi$。写 $H(x)=\exp(-9x^2/32)\operatorname{sinc}(x/2)$。对 $0<\theta<\pi$ 定义
$$
 l(\theta)=1/\omega'(\theta),\quad
 k(\theta)=\sqrt{\frac{\pi l'(\theta)\omega'(\theta)}8},\quad
 \tau(\theta)=t\omega(\theta),\quad
 W(\theta)=H(\omega)\sin\omega\,\sin\tau\, k(\theta).
$$
频率权对负角按绝对值延拓。$l$ 严格递增，从 $1/b$ 到 $+\infty$，$l'\omega'=-\omega''/\omega'>0$。

**固定极值问题。** 取两个圆周 $L^1$ 函数 $A,C$，傅里叶系数实数，负频率系数为零。以同一字母表示它们在单位盘的解析延拓。要求几乎处处
$$
 |e^{i\tau}A-C|\le W,\qquad |e^{-i\tau}A-C|\le W. \tag{1}
$$
记 $\mathcal J(B,t)$ 为所有这些对中 $|A(-q)|$ 的上确界。则
$$
 \boxed{\ \lim_{R\to\infty}M_R(0)/q^R
             =\sqrt{\pi/h}\,\mathcal J(B,t).\ } \tag{2}
$$
这给出不再含窗口半宽的常数。下文分必要性、可达性证明，保留实物面非负预算的因子 $1/2$。

## 1　先化成单张物面的正反射

所有物面先减半亮。原两世界若为 $f,g$，目标导数为 $F'(0)$，则取 $p(x)=(f(x)+g(-x))/2$ 及其反射。两组同像条件保持，目标变成 $(F'(0)-G'(0))/2$。损失至多 $O_B(t q^R/R)$。确实，被舍去的 $(F'+G')/2$ 在零处恰是 [SPLIT 第 2 节](SPLIT.md) 两个偶乘子 $d,e$ 作用于两差场之和。常数及次数 $\le R$ 的项为零，剩余系数 $O_B(t q^k/(k+1)^{3/2})$，单个 $T_k$ 作用于有界带限场的范数 $O_B(\sqrt{k+1})$，见[所审定理第 4 节](../../../01_基础知识/bandlimited_noise/THEOREM.md)的分层延拓论证。这里不以频谱为测度。反射之后只需一张实物面 $|p|\le1/2$，光学图为 $P=K*p$，满足
$$
 P(n)=P(-n),\qquad P(t+n)=P(t-n)\qquad(1\le n\le R). \tag{3}
$$

写 $\mathcal P[\varphi]$ 为物面谱对频率测试函数的作用，归一化为 $\mathcal P[e^{ix\xi}]=p(x)$，在谱外可添任意恒等截断。对 $s=(\cos\xi-1+b^2)/b^2$，定义实数
$$
 u_j=\mathcal P[i\sin\xi\,H(\xi)T_j(s)],\qquad
 v_j=\mathcal P[i\sin\xi\,e^{it\xi}H(\xi)T_j(s)] .
$$
由正弦多项式基底，(3) 等价于 $u_j=v_j=0$ 对所有 $0\le j<R$。同一延拓界给 $|u_j|+|v_j|\le C_B\sqrt{j+1}$。取任一 $R\to\infty$ 序列及可行场，提取子列使
$$
 u_{R+j}/\sqrt R\to a_j,\qquad v_{R+j}/\sqrt R\to c_j\qquad(j\ge0).
$$
定义圆周分布 $A=\sum_{j\ge0}a_j e^{ij\theta}, C=\sum_{j\ge0}c_j e^{ij\theta}$，系数实且有界。由频带内 $x/\sin x$ 的系数渐近（所审定理第 2 节），
$$
 \frac{(-1)^R P'(0)}{q^R}
 =\frac{(-1)^R}{q^R}\sum_{j\ge R}(-1)^j c_j^{\rm diff} u_j
 \longrightarrow \sqrt{\pi/h}\, A(-q). \tag{4}
$$
这里 $c_j^{\rm diff}=q^j\sqrt{\pi/(hj)}(1+O_B(j^{-1}))$，几何可和一致控制逐项极限。对分布使用等式合法，因为乘子级数在闭带稍大的复邻域收敛。

## 2　从物面约束推出两条圆周不等式

### 2.1　实物面的角变量表示

对 $\xi>0$ 写 $m(\theta)=H(\omega)\sin\omega\sin\tau$。在 $[0,\pi]$ 上定义余弦泛函
$$
 U_R[\psi]=\frac2\pi\sum_{j\ge R}u_j\int_0^\pi\psi(\theta)\cos(j\theta)\,d\theta ,
$$
$V_R$ 同理用 $v_j$。测试函数按端点偶延拓光滑。对正频支中避开零点的光滑 $\varphi$，
$$
 2\mathcal P[\varphi]
  =U_R[e^{-i\tau}\varphi(\omega)/m]-V_R[\varphi(\omega)/m]. \tag{5}
$$
因 $\omega$ 在 $\pi$ 处偶延拓光滑，割去零端即可在两端使用余弦级数。右侧代回定义，在正频上乘子为 $i\sin\xi H(e^{-it\xi}-e^{it\xi})/m=2$，在负频上为零。余弦级数的光滑收敛也可在 $s$ 变量逐阶使用，因为 $T_j$ 各固定阶导数只按幂增长，$s$ 到 $\theta$ 的端点平方根由偶性消去。分布只作用于闭谱区间，两个测试函数在闭区间连同所有阶导数一致即给出同一配对。例如可在收缩邻域用截断及 Taylor 余项直接证明。对物面 $p(-x)$，(5) 中的分子换为 $e^{i\tau}U_R-V_R$ 。确实，反射把正频谱变为共轭，$U_R,V_R$ 为实泛函。

### 2.2　定位到物面尺度 $x=\pm Rl$

令 $\theta_l$ 为 $l(\theta)$ 的反函数，$l>1/b$，
$$
 \phi(l)=\theta_l-l\omega(\theta_l),\qquad
 \phi'(l)=-\omega(\theta_l),\qquad \phi''(l)=-\omega'(\theta_l)/l'(\theta_l)<0.
$$
以下极限只在该开区间的光滑紧支撑测试函数 $\psi$ 下取。对整数 $m_0\ge1$，考察
$$
 I_{R,m_0}=\int\psi(l)\,p(-Rl)e^{-im_0 R\phi(l)}\,dl.
$$
谱上测试函数为 $\varphi_R(\xi)=\int\psi(l)e^{-iR(m_0\phi(l)+l\xi)}dl$。在负频和零的一个固定邻域，关于 $l$ 分部积分任意次数，得连同各固定阶导数为 $O(R^{-N})$ 对任意 $N$。配对后仍可忽略，因为物面一致有界，频谱作用受固定紧集上测试函数的有限阶范数一致控制（例如逆变换的 $L^1$ 范数）。故可在 (5) 中使用平滑正频截断。

**第一谐波。** $m_0=1$，在 $\xi=\omega(\theta)$ 时相位驻点为 $l=l(\theta)$，驻值 $\theta$。去掉驻值后有
$$
 \varphi_R(\omega(\theta))
 =\frac{e^{-iR\theta+i\pi/4}}{\sqrt R}
 \left(\psi(l(\theta))\sqrt{\frac{2\pi l'(\theta)}{\omega'(\theta)}}
             +O_{C^k}(R^{-1})\right) . \tag{6}
$$
在驻点覆盖的内段可取任意固定 $k$，外段快速衰减。为见一致性，先用光滑分割隔离驻点，局部取带符号的平方根变量把相位差化成 $-z^2/2$，其雅可比在零处为 $1/\sqrt{-\phi''}$。对变换后的紧支撑振幅作 Fourier 反演，高斯振荡积分给 $e^{i\pi/4}\sqrt{2\pi/R}$ 乘频率因子 $e^{-i\lambda^2/(2R)}$。后者减 1 的模至多 $\lambda^2/(2R)$。紧参数集上振幅及参数导数的变换快速衰减，得所示余项。高斯积分可先加正阻尼取极限。

代入 (5)，$\cos((R+j)\theta)$ 只有正相位与 $e^{-iR\theta}$ 相消，另一项由分部积分快速衰减。$|u_{R+j}|/\sqrt R,|v_{R+j}|/\sqrt R\le C_B\sqrt{1+j}$，故取 $k\ge4$ 即可逐项取极限。于是 $p(-Rl)e^{-iR\phi(l)}$ 的弱极限为
$$
 \Gamma_-(l)=
 \frac{e^{i\pi/4}}{\sqrt{2\pi l'(\theta)\omega'(\theta)}}\,
 \frac{e^{-i\tau}A(\theta)-C(\theta)}{m(\theta)},\qquad \theta=\theta_l . \tag{7}
$$
该式先按分布理解。$p(Rl)$ 给出另一个符号的表达式，按 (5) 的共轭关系处理。两式左边都有界，故右边分别为局部有界函数。

**高次谐波必须消失。** 若 $m_0\ge2$，(5) 中每一项的联合相位是
$$
 -R(m_0\phi(l)+l\omega(\theta))\ \pm j\theta,\qquad j\ge R.
$$
若 $l$ 导数为零则 $\omega(\theta)=m_0\omega(\theta_l)$，从而 $\theta>\theta_l$ 且 $l\omega'(\theta)<1$，与 $\theta$ 导数为零不相容。因测试支撑紧，梯度模至少为常数乘 $R+j$。对 $j/R$ 在紧区间时由紧性得出，对 $j/R$ 很大时直接由 $\theta$ 导数得出。在 $\pi$ 端将余弦积分偶延拓至圆周，不产生边界项。沿相位梯度方向分部积分任意次数得 $O_N((R+j)^{-N})$，乘系数求和仍趋零。反射情形相同。这里使用了窗内的**全部**零样本。只凭物面的全局带宽会漏掉仍位于带内的高次谐波。

### 2.3　实值幅度的锐因子

对任意实 $a$，用两个平均值为 1 的非负 Fejér 核 $K_N(R\phi+a)$ 与 $K_N(R\phi+a+\pi)$ 作差。与 $p(\mp Rl)$ 和非负测试函数积分时，绝对值至多两核积分和的一半。先令 $R\to\infty$，利用 $\phi'\ne0$ 和高谐波消失，左右分别留下 $4(1-1/N)$ 乘某个实投影的积分与原测试函数积分。再令 $N\to\infty$ 并取稠密的 $a$，得 $|\Gamma_\pm|\le1/4$ 几乎处处。此处若直接对单个复积分取模只得 $1/2$，无法与可达界配平。

依 (7) 正是 (1)。点态解两式得 $|A|,|C|\le W/\sin\tau=H(\omega)\sin\omega\, k(\theta)$，右端在零、$\pi$ 附近分别为 $O_B(\theta^{3/2})$、$O_B((\pi-\theta)^{-1/2})$。故这两个分布在端点外的代表函数属于整个圆周 $L^1$。其差若支撑于 $0,\pi$，只能为有限个点质量和导数之和。负阶 Fourier 系数应趋零，因为原分布无负阶而 $L^1$ 函数系数趋零。分别取负偶数和负奇数即排除所有这样的点支撑项。由 (4) 得 (2) 的上界。

## 3　从解析对合成有限窗物面

### 3.1　多项式可逼近极值

先用
$$
 D_\lambda(z)=\left[\frac{1+\lambda}{2}\frac{1-z^2}{1-\lambda z^2}\right]^{m+1},
 \qquad 0<\lambda<1,\quad m\ge5
$$
同时乘两个函数。单位圆上模不超过 1，取值点 $-q$ 处趋于 1。除去公共多项式 $d(z)=(1-z^2)^m$ 后所得对仍为非负频率且有界，因为剩余的一阶零已消去 $\pi$ 端的可积奇性。对这一对作 Fejér 平均再乘回 $d$。约束 (1) 除以 $W$ 后的矩阵系数乘 $d$ 连续，端点都补零；特别 $W\asymp\theta^{5/2}$ 在零端。连续系数与正核近似恒等卷积的交换误差在一致范数中趋零，由连续模与有界输入直接估计。因此得到的多项式在 (1) 下至多超出因子 $1+o(1)$，统一缩小即可。评价点在盘内，取值收敛。故只需处理满足 (1) 且含 $d$ 因子的实系数多项式对。

### 3.2　有限窗合成

取 $A=\sum a_j z^j,C=\sum c_j z^j$ 为上述多项式，记
$$
 U^*(\theta)=\frac{2\sqrt R}{\pi}\sum_j a_j\cos((R+j)\theta),\quad
 V^*(\theta)=\frac{2\sqrt R}{\pi}\sum_j c_j\cos((R+j)\theta).
$$
以
$$
 p_R(x)=\Re\int_0^\pi e^{ix\omega}
        \frac{e^{-i\tau}U^*-V^*}{m(\theta)}d\theta \tag{8}
$$
为半亮增量。谱在闭带内。端点公共零保证积分绝对收敛。取光学场在 0、$t$ 两处的正弦矩，分别得到 $U^*,V^*$ 的余弦矩，故 (3) 精确成立。第 $R+j$ 阶矩恰为 $\sqrt R\,a_j,\sqrt R\,c_j$。其反射为第二世界。

式 (8) 展开为 $\sqrt R/\pi$ 乘两项振荡积分的实部，正相位 $R\theta$ 的振幅为 $(e^{-i\tau}A-C)/m$，负相位用 $\bar A,\bar C$。两振幅模都至多 $k$。在任意内段作平滑截断，对 $x=\mp Rl$，至多一个相位有驻点，二阶导数模为 $l|\omega''|=l'\omega'$。按 (6) 的同一证明，实部上界为
$$
 \frac{\sqrt{2\pi}}{\pi\sqrt{l'\omega'}} k+o(1)=\frac12+o(1).
$$
截断取值于 $[0,1]$，误差对 $x$ 一致。驻点位于该紧段附近时参数 $l$ 落在固定紧区间内，其余情况按非驻相处理。

两端可一致舍去。靠零一端振幅为 $O(\theta^{m-2})$，一阶导数为 $O(\theta^{m-3})$。若 $|x|<R/2$ 用一阶导，反之在 $\delta\le\theta\le2\delta$ 上二阶导模至少 $c_B R\delta$，乘 $\sqrt R$ 后该段贡献 $O(\delta^{m-5/2})$。靠 $\pi$ 一端振幅为 $O((\pi-\theta)^m)$，相同估计的二阶导模至少 $c_B R$。二阶界由切分一阶导数模小于二阶下界平方根的区间、余段分部积分得到。二进求和后令端段长度趋零，即得 $\limsup\|p_R\|_\infty\le1/2$。以 $1/\max(1,2\|p_R\|_\infty)$ 归一，不动采样等式，取值只损失 $1+o(1)$ 的因子。由 (4) 和逼近即证下界。

## 4　紧参数一致性

$B$ 在 $(0,\pi)$、$t$ 在 $(0,1/2]$ 的紧子集内取值时，所有上述估计可沿任一收敛参数序列执行。上界的测试函数先取在极限开区间内部，载波使用各自参数的 $\phi_R$。驻相、非驻相与系数界在这些紧支撑上一致。下界对一个预定多项式对在邻近参数下成立，因为 $d/W$ 及其乘相位后的连续系数随参数一致连续，允许 $1+o(1)$ 重标。固定极值 $\mathcal J$ 也连续。下半连续由多项式逼近，上半连续由 $H\sin\omega\, k$ 的共同可积上界取弱极限（以该共同权为基准取 $L^\infty$ 弱星子列），非负频率和两条凸约束都保持。因此 (2) 在这些紧集上一致。此论证不提供无噪极值收敛的显式速率。
