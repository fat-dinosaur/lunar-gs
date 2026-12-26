# R080　极值物面的局部刚性与达到全极值的最小频谱预算

本篇加强 [双向转移](TRANSFER.md) 的弱极限。仍按 $\mathcal P[e^{ix\xi}]=p(x)$ 归一化频谱。若为有限测度，记其总变差 $\|\mathcal P\|_{\rm TV}$，其他分布记为 $+\infty$。对每个世界的**原物面**计费。是否先减半亮最多相差 $1/2$。

设参数沿 $B_R\to B_*\in(0,\pi)$，$0<t_R\le1/2$、$t_R\to t_*\in[0,1/2]$ 变化。一对可行场若满足 $|F_R'(0)|/q_R^R\to N(B_*,t_*)$，称渐近极优。则
$$
 \boxed{\quad
 \liminf_{R\to\infty}
 \frac{\|\widehat f_R\|_{\rm TV}+\|\widehat g_R\|_{\rm TV}}{2\sqrt R}
 \ \ge\ {\cal T}(B_*)=\frac4{\pi^2}\int_0^\pi k_*(\theta)d\theta .
 \quad} \tag{1}
$$
有一列渐近极优场使两个归一化总变差各自收敛到 $\mathcal T(B_*)$。因此同预算 $V_R$ 下，能达到完整极限常数的充要条件为
$\liminf V_R/\sqrt R\ge{\cal T}(B_*)$。这给出达到完整极值的门槛，不求更小预算的极值曲线。$k$ 只含带宽映射的导数，所以门槛与正步长无关。下文证明中，变参序列的载波取当期参数，其余不带 $R$ 的极限量均取极限参数。

## 1　局部最高频与实轴刚性

按 [双向转移](TRANSFER.md) 第 1、5 节取反射物面 $p_R$（减半亮），整体换号使 $(-1)^R P_R'(0)\ge0$。设
$$
 g(l)=\omega(\theta_l),\qquad l>1/b_*.
$$
$g$ 在此为局部频率函数，与第二世界 $g_R$ 分开。沿任一内紧区间 $I$，有
$$
 \int_I\left|p_R(\pm Rl)-2\Re\big(\Gamma_\pm(l)e^{iR\phi_R(l)}\big)\right|^2 dl
   \longrightarrow 0,\qquad |\Gamma_\pm(l)|=1/4. \tag{2}
$$
$\Gamma_\pm$ 由双向转移式 (4) 的唯一正定向极值对确定，因外函数分解而在内段光滑。这里给出从联合弱极限加强为 (2) 的证明。

**保留整个平移轨迹。** 定义 $H_{R,l}(s)=p_R(\pm(Rl+s))$。所有轨迹在实轴上模至多 $1/2$，且由统一频率截断，其导数在整条实轴一致有界。按局部一致拓扑，轨迹闭包是紧度量空间。对每个符号，从 $dl$ 经
$$
 l\mapsto(l,\ R\phi_R(l)\bmod 2\pi,\ H_{R,l})
$$
推前的测度取弱极限。前两维的边际为 $dl\,d\alpha/(2\pi)$。下文记任一极限测度为 $\nu$。

**极限轨迹频谱支撑在 $[-g(l),g(l)]$。** 固定 $l_0$，取光滑频率测试 $\chi$ 紧支撑于 $(g(l_0),\infty)$。在 $l_0$ 的充分小邻域，测试 $H_{R,l}$ 的正频谱相当于在双向转移式 (3) 中代入
$\varphi(\xi)=\chi(\xi)e^{-iRl\xi}$（对正号轨迹先反射）。凡 $\omega_R(\theta)$ 落入支撑，均有 $l|\omega_R'(\theta)|\le1-\delta$，因为正支 $\omega'$ 递减且支撑与 $g(l_0)$ 隔开。若没有交则测试为零。按偶性延到整圆后，余弦展开每项相位 $-Rl\omega_R(\theta)\pm j\theta$、$j\ge R$ 的一阶导数模至少 $c(R+j)$。振幅一致光滑，逐项分部积分任意次再乘 $O(\sqrt{j+1})$ 求和，得测试趋零且对邻域内的 $l$ 一致。负支由实性得到。固定测试对轨迹闭包连续，因逆变换可积及轨迹一致有界。故 $\nu$ 支撑上的任一点 $(l,\alpha,H)$ 都满足所述频谱支撑条件。此处使用全部窗内零矩，单用原带宽只能得到更宽的支撑。

**轨迹均值。** 对任意固定实 $s$，有关于 $l,\alpha$ 的条件均值恒等式
$$
 {\mathbb E}_\nu[H(s)\mid l,\alpha]
   =2\Re(\Gamma_\pm(l)e^{i(\alpha-sg(l))}). \tag{3}
$$
确实，用任意连续 $Q(l,\alpha)$ 测试，先换 $v=l+s/R$。在内紧区间上
$R\phi_R(v-s/R)=R\phi_R(v)+s g(v)+o(1)$，两端平移的长度趋零。套用双向转移第 3、5 节的联合弱极限，零次均值已由饱和性消去，得到 (3)。此等式也可纯粹理解为对全部连续测试的积分恒等式。

**由极值点确定整条轨迹。** 选 $\beta(l)=\arg\Gamma_\pm(l)$，规定 $\alpha\in[0,2\pi)$。对每个整数 $j$ 取 $s_j=(\alpha+\beta(l)-j\pi)/g(l)$。可将这个有界可测函数代入 (3)，因为对固定 $s$ 的恒等式先由连续测试延至可测集，再用简单函数逼近 $s_j$，轨迹有统一 Lipschitz 界。因此 $H(s_j)$ 的条件均值为 $(-1)^j/2$。由限幅，$\nu$ 几乎处处 $H(s_j)=(-1)^j/2$，所有 $j$ 同时成立，且 $H'(s_j)=0$。

固定这样的轨迹，令 $D=\alpha+\beta(l)$，$\gamma=g(l)>0$。整个函数
$$
 Q(z)=\frac{H(z)-\tfrac12\cos(D-\gamma z)}{\sin^2(D-\gamma z)}
$$
在所有表面极点均可去。确实，$H$ 在实轴有界、谱在 $[-\gamma,\gamma]$，乘任意稍宽的光滑谱截断可延拓成整函数，满足
$|H(x+iy)|\le C_\delta(1+|y|)^2e^{(\gamma+\delta)|y|}$，由截断乘 $e^{-y\xi}$ 的逆变换 $L^1$ 界得到。取 $0<\delta<\gamma$，则 $Q$ 随 $|y|\to\infty$ 一致趋零。余下水平带在所有实零点的等大小小圆外有界，圆内用最大模原理。故 $Q$ 有界整且恒零。$\nu$ 于是集中于 (3) 右侧给定的单一轨迹。取 $s=0$ 的平方差测试即得 (2)。这一步对任意子列极限成立，故不需择子列。它也给出任意固定有界 $s$ 范围内轨迹的局部均方逼近。

## 2　频谱解调

若 (1) 左侧有限，取实现下极限且两世界总变差均为 $O(\sqrt R)$ 的子列。则 $p_R$ 频谱 $\mathcal P_R$ 也有此界。对正频谱 $\mathcal P_R|_{(0,B_R)}$ 作角变量 $\xi=\omega_R(\theta)$ 的拉回，除以 $\sqrt R$，再经 $\theta\mapsto(\theta,R\theta\bmod 2\pi)$ 推前，记复测度为 $\mu_R$。总变差有界，在 $(0,\pi)\times\mathbb T$ 取任一弱星子列极限 $\mu$，允许在两端丢失质量。

**零次与高次谐波。** 零次在每个内段为零，由光滑谱测试的 $O(1)$ 界再除以 $\sqrt R$ 得到。对整数 $n\ge1$ 和内紧支撑测试 $\chi(l)$，考虑
$$
 I_{R,n}=\int \chi(l)p_R(-nRl)e^{-inR\phi_R(l)}\,dl .
$$
对 $n\ge2$，在 $nl$ 所在的紧段用 (2)。两项相位导数除以 $nR$ 后为 $g_R^{\rm loc}(l)\mp g_R^{\rm loc}(nl)$，其中 $g_R^{\rm loc}=-\phi_R'$。由极限 $g$ 严格递增及紧性，导数均与零隔开，故 $I_{R,n}\to0$。对 $n=1$，极限为 $\int\chi(l)\Gamma_-(l)dl$。

另一方面在谱上，对 $nR$ 作双向转移第 3 节的驻相，积分的正支首项为
$$
 \frac{e^{i\pi/4}}{\sqrt n}
 \int \chi(\ell_R(\theta))
       \sqrt{2\pi\ell_R'(\theta)/\omega_R'(\theta)}\,
       e^{-in\alpha}d\mu_R(\theta,\alpha).
$$
其余为 $o(1)$，因为原谱总变差 $O(\sqrt R)$，驻相余项 $O(R^{-3/2})$，避开内段后含两端均为快速衰减。$\chi$ 任取，首项中的光滑权为正，故 $\mu$ 的所有 $n\ge2$ 次谐波都为零。对 $n=1$，用双向转移式 (4) 及 $dl=\ell'd\theta$ 得
$$
 \int_{\mathbb T} e^{-i\alpha}d\mu(\theta,\alpha)
    =\frac{L_t^-(\omega) A-Y}{2\pi m_t}\,d\theta .
$$
反射物面的正频谱是原正频谱的共轭，按正号版本重做得到负谐波。故
$$
 d\mu=\frac{(L_t^- A-Y)e^{i\alpha}
              +(L_t^- \bar A-\bar Y)e^{-i\alpha}}{2\pi m_t}
           \,d\theta\,\frac{d\alpha}{2\pi}, \tag{4}
$$
由圆周 Fourier 系数唯一性确定。这里 $A,Y$ 取正定向极值对，$L_t^-$ 在 $\omega$ 处取值。

## 3　总变差与等号

(4) 中两系数除以 $m_t$ 的模均为 $k$。任意两个等模 $k$ 的系数在 $e^{\pm i\alpha}$ 上叠加，模的平均值为 $4k/\pi$。故 $\|\mu\|_{\rm TV}=2\int k/\pi^2$。总变差对弱星极限下半连续，由支撑于开区间内的连续测试取上确界即可。正负频支总变差相同，因而
$$
 \liminf \frac{\|\mathcal P_R\|_{\rm TV}}{\sqrt R}
   \ge 2\|\mu\|_{\rm TV}
   =\frac4{\pi^2}\int_0^\pi k\,d\theta .
$$
反射平均至多花费两个原物面总变差的平均值加 $1/2$。选取进一步子列时以上估计沿相应子列理解，故 (1) 成立。

反向取双向转移式 (6)，固定 $\rho$。其正频谱的密度除以 $\sqrt R$ 后恰为 (4) 中圆周密度系数乘相位 $e^{\pm iR\theta}$ 的和，使用当期参数及正则化后的 $A_\rho,Y_\rho$。沿紧段一致收敛的振幅可在极限前换为极限振幅，模的积分由圆周均匀平均得到。两端由 $k_R$ 的一致可积上界控制，归一化因子趋 1。两个物面的总变差分别除以 $\sqrt R$ 后均趋于
$$
 \frac4{\pi^2}\int_0^\pi |D_\rho(e^{i\theta})| k(\theta)\,d\theta .
$$
先 $R\to\infty$ 后 $\rho\uparrow1$，取对角序列即得等号，导数也同时趋于完整极值。若给定预算 $V_R$ 满足前述下极限条件，则 $V_R\to\infty$。保留半亮的 $1/2$，其余两反射增量同步乘不大于 1 的最小必要缩放因子（即取 1 与可用余量除以增量总变差的较小者），此因子仍趋 1。因此同预算断言成立。

积分有限，亦可按下式数值复核
$$
 {\cal T}(B)=\frac{2\sqrt\pi h}{\pi^2}
 \int_0^\infty\frac{\sqrt v}{\sqrt{(1+v^2)(1+h^2v^2)}}\,dv,
 \qquad v=\tan(\theta/2).
$$
统一定值的总变差预算低于该门槛。这个结论不涉及有噪数据成本。
