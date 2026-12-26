# R102 · 有限窗载波的定量实轴界

本页只用 [baseline 的闭带配对、几何和矩界](../../../01_基础知识/sampling_manuscript/baseline.tex)。核心是把一个正弦换成总变差恰当的实脉冲列。高次谐波截断后的主部只与已知的小矩配对。剩余频率仍有泄漏，须估计全部余项。靠转折点须保留相交条件的尺度，不能把固定紧弧上的常数直接带到端点。

## 记号与局部估计

固定 $0<B<\pi$。取工作证明中的 $\omega,r=1/\omega',\theta_y=r^{-1}(y),\varphi(y)=\theta_y-y\omega(\theta_y)$ 和
$O(z)=\sqrt\pi\,b h(1-z)^{3/2}(1+z)^{-1/2}/2$。
实奇 $g\in X_B$ 满足 $\|g\|_\infty\le1$，其谱泛函 $\mathcal P[e^{ix\xi}]=g(x)$、矩 $u_j=\mathcal P[i\sin\xi\,\mathcal T_j(s(\xi))]$。假设
\[
 |u_k|\le C\sqrt{k+1},\qquad
 |u_{R-j}|/\sqrt R\le C(1+j)^{1/2}q^j,\quad 1\le j\le R.
 \tag{12}
\]
这覆盖 [transition 中的一致有界数组](../../../01_基础知识/sampling_manuscript/transition.tex)。记圆周分布
\[
 A_R(\theta)=\frac{(-1)^R}{\sqrt R}\,
 e^{-iR\theta}\sum_{k\in\mathbb Z}u_{|k|}e^{ik\theta},\qquad
 [V]=\int_{-\pi}^\pi V\,\frac{d\theta}{2\pi}.
\]
考虑单个光滑局部测试 $\Phi$，满足 $\Phi(-\theta)=\overline{\Phi(\theta)}$。正弧支撑如下表，$\xi=\omega(\theta)$，$y=r(\theta)$。各片可取固定倍稍宽的开区间，始终在相应尺度内。

|片|正弧|频宽 $V$|$y$ 片长度 $Y$|大参数 $\lambda=RVY$|外函数模的尺度|
|---|---|---|---|---|---|
|零端|$\theta\asymp u$|$u$|$u^2$|$Ru^3$|$u^{3/2}$|
|内段|固定紧弧|1|1|$R$|1|
|末端|$\pi-\theta\asymp u$|$u^2$|$1/u$|$Ru$|$u^{-1/2}$|

设 $\Phi=M a(t)e^{i\kappa(t)}$，$M>0$，$a\ge0$，$a,\kappa$ 在正弧线性缩到固定长度后有一致的各阶导数界，$a$ 光滑紧支。记 $D=M u|O|_{\rm scale}$，内段约定 $u=1$。则
\[
 \left|[\Phi A_R]\right|
 \le [|\Phi O|]+C D/\lambda\quad(\lambda\ge K),\qquad
 \left|[\Phi A_R]\right|\le C_K D/\sqrt\lambda\quad(0<\lambda<K).
 \tag{13}
\]
这里 $K$ 是充分大的固定常数，可依赖带宽、矩界、缩放后支撑的固定缓冲宽度和有限阶一致光滑界，均不依赖 $m,R$ 及片号。首个主项的常数为 1。

## 反变换与驻相

圆周展开和矩定义给
\[
 [\Phi A_R]=\frac{(-1)^R}{\sqrt R}\mathcal P
 \left[i\sin\xi\,\Re(\Phi(\theta)e^{-iR\theta})\right],
 \quad \theta=\arccos s(\xi).
\]
实部在正负 $\xi$ 取相同值。对正频率外的负半带按奇性延拓整个乘子，带外取零。傅里叶反演将右侧写成 $(-1)^R\int_{\mathbb R}g(x)k(x)dx$，其中 $k$ 实奇，且
\[
 k(x)=\frac1{2\pi\sqrt R}\Im\int_0^B \sin\xi
 \bigl\{\Phi(\theta)e^{i(x\xi-R\theta)}
  +\overline{\Phi(\theta)}e^{i(x\xi+R\theta)}\bigr\}\,d\xi .
\]
只需 $x=Ry>0$，再乘 2。用 $\xi=\xi_0+V z,\ y=y_0+Y t$，零端取 $y_0=1/b$，另两段取 $y_0=0$。减号支在扣去与 $z$ 无关的项后，相位为 $\lambda(tz-L(z))$。因 $d\theta/d\xi=r(\theta)$，$L'=(r-y_0)/Y$，$L''$ 上下有正常数界，所有更高阶导数有界。这由 $\omega=b\theta-bh^2\theta^3/24+O(\theta^5)$ 及 $B-\omega\asymp(\pi-\theta)^2$ 的光滑展开直接得到。加号支可将 $y$ 改成 $-y$ 处理。若 $\lambda<K$，去线性相位后由两次分部积分的 $L^1$ 界，每支贡献至多 $C_K M\sup|\sin\xi|/\sqrt R\asymp C_K D/\sqrt\lambda$。

若 $\lambda\ge K$，标准一维驻相在 $t$ 的稍宽紧段上余项为 $O(\lambda^{-3/2})$，已除去 $M V\sup|\sin\xi|$。可将 $z$ 换成相位降落量两倍的带符号平方根，变换振幅各固定阶导数一致有界，Gaussian Fourier 乘子减 1 至多 $|\zeta|^2/(2\lambda)$。段外两次分部积分给 $O(\lambda^{-2}(1+|t|)^{-2})$。加号支的驻点不在 $y>0$。还原 $x$ 积分后总余项为 $O(D/\lambda)$。主项由 $\theta=\theta_y$ 给出，利用 $dy=r'd\theta$ 及 $|O|=\sin\omega\sqrt{\pi r'\omega'/2}$，含两半轴后恰为
\[
 (-1)^R\int_0^\pi g(Rr(\theta))\,
 2\sin\bigl(-R\varphi(r(\theta))+\kappa-\pi/4\bigr)
 |\Phi O|\,\frac{d\theta}{\pi}.
 \tag{14}
\]
下面把 $2\sin$ 的代价压到 1。单独估计其绝对值平均只能得到 $4/\pi$。

## 奇次谐波的消除

在相位圆上取 $\pi(\delta_{\pi/2}-\delta_{3\pi/2})$，此处 $\delta$ 为相对 $d\alpha$ 的单位点质量。按 $d\alpha/(2\pi)$ 归一，绝对质量均值为 1，第一谐波为 $2\sin\alpha$，其余只有系数模为 1 的奇次谐波。先卷积任意光滑非负逼近恒等核，最后令宽度趋零。绝对值可由两点质量的正和卷积同一核控制。将 (14) 的正权变为 $D a_0(t)dt$，其中 $a_0$ 是非负一致光滑紧支函数。相位 $\alpha(t)$ 一阶导模 $\asymp\lambda$、高阶 $O_j(\lambda)$，因为 $\varphi'=-\omega(\theta_y)$，该式在零端及内段按表成立。末端的一阶导模为 $\asymp R/u$，高阶至多 $O_j(R/u)$，这只会改善分部积分。故正和卷积的非零模用分部积分求和，总代价为 $[|\Phi O|]+O_N(D\lambda^{-N})$。只需证明对所有奇数 $m\ge3$，
\[
 \sum_m\left|\int a_0(t) g(Ry)e^{-im\alpha(t)}\,dt\right|
       \le C_N\lambda^{-N}.
 \tag{15}
\]
这里取 $\alpha=-R\varphi(y)+\kappa-\pi/4$。任一相反符号可由共轭得到。

**末端及固定紧段。** 对末端可使 $3\omega(\theta_y)>B+c$。将积分写为 $\mathcal P[J]$，$J(\xi)=\int a_0(t)e^{iRy\xi-im\alpha(t)}dt$。在闭带的固定邻域相位导数模 $\gtrsim mR/u$，更高阶导数 $O_j(mR/u)$。分部积分足以抵消两阶 $\xi$ 导数，得到 (15)。固定紧段同理处理大 $m$。余下有限个 $m$，可先略去靠零及负频率，因 $t$ 导数在那里有固定的 $R$ 级间隔。在正频部分对 $J(\omega(\theta))/\sin\omega(\theta)$ 做余弦展开，按 [baseline 的闭带重构](../../../01_基础知识/sampling_manuscript/baseline.tex) 配对。若 $t$ 方向驻相，则 $\omega(\theta)=m\omega(\theta_y)+O(1/R)$，因此 $y\omega'(\theta)\le1-c$。对 $k\ge(1-c/2)R$ 的余弦系数，联合相位 $Ry\omega(\theta)-m\alpha(t)\pm k\theta$ 的梯度模至少 $c'(R+k)$，反复沿梯度分部积分即可。其余低阶由 (12) 指数压低。末端 $\theta=\pi$ 用偶反射，无边界项。

**零端，$v=mu\ge v_0$。** 先固定充分小的 $v_0>0$，再缩小零端邻域。此时 $\lambda m=R u^2 v\gtrsim R^{1/3}v$。若 $v$ 大于某固定常数，闭带上 $t$ 相位导数模 $\gtrsim \lambda m$，同末端法处理。对其余 $v\ge v_0$，略去 $\xi<d v_0$（$d>0$ 足够小，用光滑截断），误差来自 $t$ 方向分部积分，任意阶 $R$ 幂均可获得。剩下的 $\theta$ 上 $y\omega'(\theta)\le1-c(v_0)$，因 $y=1/b+O(u^2)$。仅沿 $\theta$ 方向分部积分即可处理高阶余弦，低阶仍用 (12)。在 $v\le C$ 的这部分，$m=O(1/u)=O(R^{1/3})$，可吸收求和代价。在 $v>C$ 部分，$J$ 次分部积分并支付两阶频率导数后总和至多 $C_J R^2u^{-1}(Ru^2)^{-J}\lesssim R^{7/3-J/3}$，可取 $J>3N+7$。

**零端，$v=mu<v_0$。** 这是需要避免损失 $R$ 的幂次的一段。写 $\alpha=\lambda H(t)$，其中
\[
 H'(t)=\omega(\theta_y)/u+O(1/\lambda),\qquad
 J(\xi)=e^{iR\xi/b}\int a_0(t)e^{im\lambda(t\xi/v-H(t))}\,dt .
\]
$H'$ 上下有正常数界，所有正阶导数有界。用光滑函数 $\chi(\xi/v)$ 留下 $d<\xi/v<C$，且在 $H'$ 的值域及固定邻域上等于 1。被删部分在去掉线性调制后，作为 $\xi/v$ 的函数，各固定 Schwartz 半范数为 $O_N((m\lambda)^{-N})$，直接沿 $t$ 分部积分。其反变换 $L^1$ 范数同阶，因缩放与调制不改变该范数，故配对同阶。

在正角上置 $\theta=v z$，$L=R v^3=m^3\lambda$。保留部分除以 $\sin\xi$ 后写成
\[
 v^{-1}e^{iR\theta}U(z),\qquad
 U(z)=\int a_0(t)\frac{v\chi(\omega(vz)/v)}{\sin\omega(vz)}
                   e^{iL\Psi(z,t)}\,dt ,
\]
\[
 \Psi(z,t)=\frac{\omega(vz)/b-vz}{v^3}
             +\frac{t\omega(vz)/v-H(t)}{m^2}.
\]
$z$ 落在固定正紧段。振幅和相位的各正阶导数一致有界，$\Psi_z=(y\omega'(vz)-1)/v^2$。若 $|\omega(vz)/v-H'|$ 很小，则 $\omega(vz)$ 与 $m\omega(\theta_y)$ 的相对误差很小，$vz\ge2\theta_y$，故 $-C_1\le\Psi_z\le-c_1<0$。特别注意 $\Psi_t$ 带 $m^{-2}$，不能直接用联合梯度作一致估计。先以光滑截断隔出该小差区，在余区沿 $t$ 分部积分，任意固定次数 $z$ 导数的损失 $L^j$ 都能用 $(m\lambda)^{-N}$ 抵消，因 $L\le(m\lambda)^3$。于是余区的各固定 Schwartz 半范数为 $O_N(L^{-N})$。

取 $\rho\in C_c^\infty((-2C_1,-c_1/2))$ 在 $[-C_1,-c_1]$ 的邻域等于 1，把 $U$ 分成傅里叶乘子 $\rho(p/L)$ 保留的 $U_0$ 和剩余 $U_1$，约定变换核 $e^{-ipz}$。小差区在后者上有 $|L\Psi_z-p|\gtrsim L+|p|$。沿 $z$ 分部积分，包括任意固定次 $p$ 导数，给出
\[
 \sup_z(1+|z|)^j|\partial_z^k U_1(z)|\le C_{j,k,N}L^{-N}.
 \tag{16}
\]
将 $v^{-1}e^{iR\theta}U_i(\theta/v)$ 各自 $2\pi$ 周期化，再加角度反射，正好分解了偶延拓的余弦测试。$U_0$ 的周期项仅含 $k=R+p/v$ 及其反射，$p/L\in[-2C_1,-c_1/2]$，各系数 $O(1)$。缩小 $v_0$ 后，$R/2\le k\le R-c_1 Rv^2/2$。由 (12)，乘 $\sin\xi$ 后配对代价为 $O_N(L^{-N})$，因为 $Rv^2\gtrsim R^{1/3}$。

最后处理 $U_1$。在 $\xi=0$ 的固定小邻域保留未平移本项及其角度反射，用奇解析逆 $\theta=\omega^{-1}(\xi)$。乘回 $\sin\xi$ 并分别去掉 $e^{\pm iR\xi/b}$，缩到 $\eta=\xi/v$，得到的函数各固定 Schwartz 半范数均为 $O_N(L^{-N})$。确实 $\sin(v\eta)/v=O(|\eta|)$，$\theta(v\eta)/v\asymp|\eta|$ 按模成立，而 $R(\theta(v\eta)-v\eta/b)$ 及其各固定阶 $\eta$ 导数至多 $C_j L(1+|\eta|)^3$，可用 (16) 吸收。取偶光滑截断后，反变换 $L^1$ 范数给所需配对界。余下周期副本及远离零的部分以 (16) 获得任意额外幂 $v^j$，足以抵消任意固定阶角导数中的 $R=L/v^3$。在 $\pi$ 偶反射使转回闭带的 $C^3$ 范数受前六阶角导数控制（对偶函数反复用 $f'(s)/s=\int_0^1 f''(ts)dt$），故由闭带配对同样得到 $O_N(L^{-N})$。整个换算用了奇性 $2\mathcal P[J]=\mathcal P[J(\xi)-J(-\xi)]$，无须 $J$ 自身为奇。

两种误差 $(m\lambda)^{-N}$ 和 $(m^3\lambda)^{-N}$ 在 $N>1$ 时均可求和，证毕 (15)。对光滑化的脉冲列各 Fourier 系数界一致，令宽度趋零即完成 (13)。

## 英文稿中的简化

[英文稿](../../../01_基础知识/sampling_manuscript/threshold.tex) 的局部引理采用等价的窄片做法。先对每个零端片作有限个非负光滑细分，使每片 $u\le\theta_y\le1.1u$。新旧片宽尺度只有固定倍数差，先细分再选 $\lambda$ 下界。则 $H'(t)$ 可限制在 $[0.95b,1.15b]$，令 $\chi$ 支撑在 $(0.9b,1.25b)$ 并在该闭区间的邻域等于 1。保留部分中 $\omega(vz)\le b v z$ 强制 $z>0.9$。于是 $m\ge3$ 时 $vz\ge2.7u>2\theta_y$，整个保留部分都满足角导数的统一负间隔，无需再分成小差区与大差区。截去部分仍用 $t$ 分部和反变换 $L^1$ 控制，不能省略。
