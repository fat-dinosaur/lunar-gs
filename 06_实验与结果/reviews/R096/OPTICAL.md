# R096　一般传递函数下的一维无噪首常数

本节是复审后的独立推论。采用 [baseline.tex](../../../01_基础知识/sampling_manuscript/baseline.tex) 的 $X_B,\mathsf S_R,b,h,q,\omega,r,\theta_y,\varphi$ 与正频规范，$0<B<\pi$。物面 $p\in X_B$ 满足 $\|p\|_\infty\le1$。令 $H$ 在闭带的一个开邻域光滑，$H(-\xi)=\overline{H(\xi)}$。以 $F=T_Hp$ 记该频率乘子产生的实光学场。测量 $F(n)$，目标为同一光学场的 $F'(0)$。不使用双帧差分条件。记该模型的最小最大误差为 $D_R^H(\epsilon)$。

在下文令
$$
 a(\theta)=|H(\omega(\theta))|,\qquad
 E_B u=\frac1\pi\int_0^\pi
    \frac{1-q^2}{1+2q\cos\theta+q^2}\,u(\theta)d\theta.
$$
所有权在负角按偶性延拓。这是盘内点 $-q$ 的 Poisson 平均。允许 $H$ 有零点或整段消失，约定 $\log0=-\infty$、$\exp(-\infty)=0$。

**定理。** 对每个固定 $B,H$，
$$
 \boxed{\displaystyle
 \lim_{R\to\infty} D_R^H(0)/q^R
   = \pi\tan(B/4)\exp(E_B\log a).} \tag{1}
$$
因此任意满足上述条件的相位都给同一首常数。若改用 $0\le p\le1$，则无噪半径恰为上式半径的 $1/2$，因为减去常数物面的已知读数再乘 2 即回到单位球。结论涉及光学导数。若目标改为 $p'(0)$，下文的首个余弦漏项已不同。

## 1　先从可观测场提取正负两侧的极限

固定一个光滑紧支撑 Hermitian 延拓（用原定义域内部的偶截断），仍称 $H$，其卷积核 $K$ 满足 $H(\xi)=\int K(x)e^{-ix\xi}dx$，为实 Schwartz 函数。于是 $\|F\|_\infty\le\|K\|_1$。按零读数的相反输入和任意读数的半差，$D_R^H(0)$ 恰为 $\mathsf S_R F=0$ 时的 $|F'(0)|$ 上确界。非偶相位下一般不能把物面先取奇部。

设 $\mathcal F_R[e^{ix\xi}]=F_R(x)$，沿任意可行序列取
$$
 u_j=\mathcal F_R[i\sin\xi\,\mathcal T_j(s(\xi))],\qquad
 v_j=\mathcal F_R[\mathcal T_j(s(\xi))],\qquad
 s(\xi)=(\cos\xi-1+b^2)/b^2 .
$$
两者均实。奇样本约束给 $u_j=0$ 对 $j<R$，偶样本约束给 $v_j=0$ 对 $j\le R$。反向也成立。沿用 ba:moments 的二进延拓界，二者均为 $O_{B,H}(\sqrt{j+1})$。沿子列令
$$
 A(z)=\sum_{j\ge0}\left(\lim u_{R+j}/\sqrt R\right)z^j,\qquad
 C(z)=\sum_{j\ge0}\left(\lim v_{R+j}/\sqrt R\right)z^j .
$$
特别 $C(0)=0$。目标只用奇部，故由 ba:series
$$
 (-1)^R F_R'(0)/q^R\longrightarrow \sqrt{\pi/h}\,A(-q). \tag{2}
$$

定义 $U[\psi]=(2/\pi)\sum_{j\ge R}u_j\int_0^\pi\psi(\theta)\cos(j\theta)d\theta$，$V$ 用 $v_j$ 替换。对正频紧支撑的光滑测试 $f$，有
$$
 2\mathcal F_R[f]=V[f(\omega)]+U[f(\omega)/(i\sin\omega)].
$$
第一项是偶延拓，第二项是奇延拓，常数余弦矩消失。对 $F_R(-\cdot)$ 改加号为减号。按 ba:reconstruct 的 $C^3$ 延拓处理闭带边界，无须 $H$ 可逆。

沿更细子列，对 $P=p,F$ 及正负符号，取 $P_R(\pm Ry)$ 与相位 $R\varphi(y)$ 的联合弱极限，记其周期密度的第 m 个谐波为
$$
 \Gamma^{P}_{\pm,m}
    =\text{弱极限}\ \{P_R(\pm Ry)e^{-imR\varphi(y)}\},
 \qquad y>1/b .
$$
所有测试在开区间内光滑紧支撑。联合密度存在的理由同 ba:boundary，未加权相位等分布，带权推前总变差由一致实轴限幅控制。对光学场的两个余弦泛函分别执行 ba:mode 到 ba:gamma 的运算，得到
$$
 \Gamma^F_{-,1}
 =L(\theta)\left(C-\frac{iA}{\sin\omega}\right),\qquad
 \Gamma^F_{+,1}
 =L(\theta)\left(C+\frac{iA}{\sin\omega}\right),
 \qquad
 L(\theta)=\frac{e^{i\pi/4}}{\sqrt{2\pi r'\omega'}},
 \quad\theta=\theta_y . \tag{3}
$$
当 $m\ge2$ 时 $\Gamma^F_{\pm,m}=0$，因为两组低矩全消失，联合相位无驻点。由 (3) 先得 $|A|\le\|K\|_1 \sin\omega\sqrt{2\pi r'\omega'}$。其右侧可积，通过 ba:boundary 的端点论证（负频系数趋零）得到全圆 $A\in H^1$。在这里不需先除以 $H$。

## 2　载波的光学变换与零点

记 $\nu(y)=\omega(\theta_y)=-\varphi'(y)$。则逐谐波精确有
$$
 \Gamma^F_{-,m}(y)=H(m\nu(y))\Gamma^p_{-,m}(y),\qquad
 \Gamma^F_{+,m}(y)=\overline{H(m\nu(y))}\Gamma^p_{+,m}(y). \tag{4}
$$
验证负号时将 $F_R(-Ry)=\int K(x)p_R(-Ry-x)dx$ 代入测试，换至 $v=y+x/R$。对任一固定 x，振荡因子除去 $e^{-imR\varphi(v)}$ 后在支撑内一致趋 $e^{-im x\nu(v)}$，测试平移差趋零。积分模由 $\|p_R\|_\infty\|\chi\|_1$ 控制，可对 $K(x)dx$ 用支配收敛。正号换成 $v=y-x/R$ 即得。若 $m\nu(y)>B$，则 $\Gamma^p_{\pm,m}$ 在该开集本身为零，因为 ba:mode 中的频率测试在整个闭带非驻相。故 (4) 与 H 在带外如何延拓无关。

由 $|\Gamma^p_{\pm,1}|\le1$ 和 (3)、(4) 相减，
$$
 |A|\le 2a(\theta)W(\theta),\qquad
 W=\sin\omega\sqrt{\pi r'\omega'/2}
     =|\mathcal O_B(e^{i\theta})|,
$$
其中 $\mathcal O_B(z)=(\sqrt\pi\,bh/2)(1-z)^{3/2}(1+z)^{-1/2}$。若 $E_B\log a=-\infty$，该粗界已足以推出 $A(-q)=0$。事实上对任一 $\delta>0$，令 $J_\delta$ 为边界模 $a+\delta$ 的外函数，在原点取正，使用下节的积分式。其逆有界。按 ba:outer 的正则化在盘内估计 $A/(\mathcal O_B J_\delta)$，得
$$
 |A(-q)|\le2\,\mathcal O_B(-q)\,\exp(E_B\log(a+\delta)).
$$
令 $\delta\downarrow0$，即得结论。这个情形只断言 $o(q^R)$，未给更快尺度的首常数。

若 $E_B\log a>-\infty$，零点集为零测集。因 $\nu$ 在开区间内光滑且导数严格正，每个 $m\ge2$ 所对应的 $m\nu(y)\le B$ 的零点原像也为零测集。结合 (4) 得 $\Gamma^p_{\pm,m}=0$ 几乎处处。物面实值且限幅为 1，因此其一阶谐波模至多 $1/2$。上式的 2 由此可去。重做正则化再令 $\delta\downarrow0$，得
$$
 |A(-q)|\le\mathcal O_B(-q)\exp(E_B\log a).
$$
正则化中的 $1/J_\delta$ 有界，径向边界模几乎处处为 $1/(a+\delta)$，也可由 $a$ 的 Lipschitz 连续性直接用共轭核减常数得出。选取上极限子列和每窗距上确界 $q^R/R$ 以内的物面，代入 (2) 即得 (1) 的上界。

## 3　允许平坦零点的下界

仅需处理 $\log a\in L^1$ 的情形。对偶实可积函数 $w$ 定义
$$
 \mathscr E(w)(z)=\exp\left(
  \frac1{2\pi}\int_{-\pi}^{\pi}
  \frac{e^{i\theta}+z}{e^{i\theta}-z}w(\theta)d\theta\right).
$$
它有实 Taylor 系数，在 $-q$ 处为 $\exp(E_B w)$，若 w 上有界则盘内有界。上节的 $J_\delta=\mathscr E(\log(a+\delta))$。

有零点时不能直接假定按 $1/H$ 合成后的振幅光滑。固定 $\delta>0$，取
$$
 N=24,\qquad w_\delta=\log a+N\log\frac{a}{a+\delta},
 \qquad B_\delta=\mathscr E(w_\delta).
$$
当 $\delta\downarrow0$，$E_B w_\delta\to E_B\log a$，因为 $\log(a+\delta)-\log a$ 的可积控制来自 $\log a\in L^1$。非零点的边界模为 $a(a/(a+\delta))^N$。

**局部正则性。** 在正角开区间上，$B_\delta(e^{i\theta})/H(\omega)$ 与 $\overline{B_\delta(e^{i\theta})}/H(\omega)$ 在零集上补零后为 $C^6$ 函数，且各阶导数至 6 阶延至两端有界。这里常数可依赖固定 $\delta,H,B$。证明如下。

在 $a_0=a(\theta_0)>0$ 处，$a$ 是 Lipschitz 函数，故有半径 $c a_0$ 的小弧上 $a\asymp a_0$，c 取固定小常数。可在两端使用有符号局部角变量，$H$ 的 Hermitian 对称使模在零端按偶性一致，$\omega$ 在 $\pi$ 端本身偶延拓。在小弧内 $a$ 的 k 阶导数为 $O_k(a_0^{1-k})$ 对 $k\ge1$ 成立，由复模函数在非零点的齐次性及复合求导得到。因而 $w_\delta$ 的 k 阶导数为 $O_{\delta,k}(a_0^{-k})$，零阶模至多 $C_\delta(1+|\log a_0|)$。

将 $w_\delta$ 乘以缩放到该弧的光滑截断，在半径一半内取 1。局部部分圆周共轭函数的 j 阶导数可先对被积函数求 j 阶导，再在余切核中减去中心值，其绝对值由被积函数的 $j+1$ 阶导数上界乘绝对常数控制。远部对核直接求导，代价至多 $C_j a_0^{-j-1}\|w_\delta\|_1$。这些公式由 Schwarz 积分径向取极限得到，局部项有光滑 Fourier 级数，远部在中心的开邻域解析。故在 $\theta_0$ 处，边界对数的第 $j$ 阶导数至多 $C_{\delta,j}a_0^{-j-2}$，$1\le j\le6$。指数求导并使用 $|B_\delta|\le\delta^{-N}a_0^{N+1}$，得
$$
 |\partial_\theta^j B_\delta|\le C_{\delta,j}a_0^{N+1-3j},
 \qquad
 \left|\partial_\theta^j\frac{B_\delta}{H(\omega)}\right|
 \le C_{\delta,j}a_0^{N-3j}
 \quad (0\le j\le6),
$$
后一式因 $1/H(\omega)$ 的 k 阶导数为 $O_k(a_0^{-k-1})$，共轭情形相同。所有幂均严格为正。在零点 $\theta_*$ 附近有 $a_0\le C|\theta_0-\theta_*|$，各阶导补零后连续，逐次作差商得到所需 $C^6$ 延拓。此证不要求零集有限或每个零点的阶数有限。

## 4　逐窗合成并取下极限

固定 $0<\rho<1$，取
$$
 D_\rho(z)=\left(\frac{1+\rho}2\frac{1-z^2}{1-\rho z^2}\right)^6,\quad
 A_{\rho,\delta}=\mathcal O_B\,D_\rho\, B_\delta,\quad
 U_R(\theta)=\frac{2\sqrt R}\pi
            \Re(e^{iR\theta}A_{\rho,\delta}(e^{i\theta})).
$$
这些函数都具有实系数。$A_{\rho,\delta}$ 有界且在零集外有经典径向边界，故边界 Fourier 系数按支配收敛就是盘内 Taylor 系数。以下正频积分在零集上按上节连续延拓，
$$
 p_R(x)=\Re\int_0^\pi e^{ix\omega}
            \frac{U_R(\theta)}{i H(\omega)\sin\omega}\,d\theta .
$$
它是实带限物面，在固定 R 具有有限测度谱。因 $H$ Hermitian，作用 $T_H$ 恰得
$$
 F_R(x)=\int_0^\pi\frac{\sin(x\omega)}{\sin\omega}\,U_R(\theta)d\theta.
$$
这一次是**主动选择**奇光学场，不限制上界所允许的物面。光学场零样本对每窗精确成立，且 $u_{R+j}=\sqrt R[z^j]A_{\rho,\delta}$，见 ba:synthesis 的实正弦正交计算。

将 $p_R$ 展成 $\sqrt R/\pi$ 乘两条相位 $x\omega\pm R\theta$ 的积分再取实部。两振幅模均不超过 $W/\sin\omega=\sqrt{\pi r'\omega'/2}$。上节正则性使内段驻相及非驻相估计一致有效。正则因子 $D_\rho$ 给角端的振幅和片长乘一阶导数界仍分别为 $O_{\rho,\delta}(\theta^{13/2})$、$O_{\rho,\delta}((\pi-\theta)^{11/2})$。按 ba:amplitude 的内段驻相与两端二进估计得 $\limsup_R\|p_R\|_\infty\le1$。将每个物面除以 $\max(1,\|p_R\|_\infty)$ 后，所有光学零样本保持。(2) 对全序列给出下极限至少
$$
 \sqrt{\pi/h}\,\mathcal O_B(-q)\,D_\rho(-q)\exp(E_B w_\delta).
$$
先固定 $\rho,\delta$ 令 R 增大，随后才令 $\rho\uparrow1,\delta\downarrow0$，得到 (1)。

## 5　高斯与单位盒的例子，以及有噪接口

对 frames.tex 的一维核，$H(\xi)=e^{-9\xi^2/32}\sin(\xi/2)/(\xi/2)$。令 $\sigma=\tan(B/4)=\sqrt q$，$E=(2/\pi)\int_0^{\pi/2}(\cdot)d\psi$，$u=\arctan(\tan(B/2)\sin\psi)$。由 $\tan(\theta/2)=\tan\psi/h$，原 Poisson 权变为均匀平均且 $\omega=2u$。故
$$
 \lim_R D_R^H(0)/q^R
  =\pi\sigma\exp\!\left[-\frac98 E u^2 + E\log\!\left(\frac{\sin u}{u}\right)\right].
$$
高斯项也可取绝对收敛的正项级数。由
$$
 u=\arg\frac{1+\sigma e^{i\psi}}{1-\sigma e^{i\psi}}
   =2\sum_{n\ge1,\ n\ {\rm odd}}\frac{\sigma^n\sin(n\psi)}n
$$
及奇整数正弦在 $[0,\pi/2]$ 的正交性，得 $E u^2=2\sum_{n\ge1,\ n\ {\rm odd}}q^n/n^2$。单位盒的项保留积分，在 $\psi=0$ 的被积函数按连续值取 0。此光学首常数严格低于无滤波的 $\pi\sigma$。

若 $\min_{[-B,B]} |H|>0$，乘子及其逆在 $X_B$ 上均有界，由略宽的光滑频域截断可见。给定实线性规则 $L$，其物面残差范数恰为光学残差泛函与 $T_H$ 的复合范数。按范数等价，precision.tex 的 $\|\mathcal L_r\|_{X_B^*}$ 比值估计、零噪比较微分器的 $O(q^R)$ 算子误差仍有效，只改依赖于 $B,H$ 的常数。须注意相位非偶时泛函范数一般不对反射不变，不能未经证明就只对奇权取最小。对实偶非零 H（包括指定核），模型反射对称，此时 pr:stability 的原证明逐步给出
$$
 \frac{D_R^H(\epsilon)-D_R^H(0)}{\epsilon}
  = \|p_*\|_{\mathcal A}+O_{B,H}(1/R),\qquad
 0<\epsilon\le c_{B,H} Rq^R .
$$
对一般预算，$m\mathbb B\subset T_H\mathbb B\subset M\mathbb B$ 对某 $0<m\le M$ 成立，$\mathbb B$ 为 $X_B$ 单位球。零数据半径比较给 $mD_R(\epsilon/m)\le D_R^H(\epsilon)\le M D_R(\epsilon/M)$。当 $\epsilon\ge q^R$ 时除以 $\epsilon$ 并扣除无噪值仅付 $O_{B,H}(1)$，对应 $\ell$ 改变量有界，$\Phi$ 仅差有界项。结合小预算的比较规则（用 H 为 1 时的 pr:stability 和 sc:main 控制 $\|p_*\|_{\mathcal A}$），实偶非零 H 可获全预算的 $\Phi+O_{B,H}(1)$ 归一化增量。有限多个小 R 可用零噪最优权对增量的有界上侧吸收。

上述有噪结论要求非零条件。无噪公式 (1) 本身对带内有零点的传递也成立。它没有把双帧的 $M_R(0)$ 等同于单帧的 $D_R^H(0)$，更不把同像模型中的 $t=0$ 解释为零样本约束。

## 6　三个解析检查

- $H(\xi)=e^{i\alpha\xi}$，任意实 $\alpha$。首常数与 $\alpha$ 无关，且对任意 R 和预算，物面平移给出精确同一半径。这是相位不对称时直接先取物面奇部不安全的简单例子。
- $H(\xi)=1-\cos\xi$。有 $a(\theta)=b^2|1-e^{i\theta}|^2/2$，故 $\exp(E_B\log a)=b^2(1+q)^2/2=2q$。这是零端二阶零点，无须假设带内正下界。
- $H$ 在 $B'<|\xi|\le B$ 上为零，$0<B'<B$。右侧为零。直接对 $F$ 用较窄带宽的 ba:main 上界，得 $O_{B',H}(q_{B'}^R)=o(q^R)$，与 (1) 一致。
