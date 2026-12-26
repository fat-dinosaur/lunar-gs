# R103　从临界窗抽取半轴 Airy 分布

接 [第二阶段登记](BLOWUP_PLAN.md)。本页用 R102 在 `a8b9308` 修订的 `HARMONICS.md` 式 (13) 为输入。除该局部估计外，下文给出独立的缩放、半轴支撑与积分极限论证。傅里叶约定为
\[
 \widehat g(t)=\int_{\mathbb R}e^{-itc}g(c)\,dc,\qquad
 g(c)=\int_{\mathbb R}e^{itc}\widehat g(t)\,\frac{dt}{2\pi}.
\]
保留 [GLOBAL](GLOBAL.md) 的 $k=(Rh^2/8)^{1/3}$。本页 $t_R$ 始终为归一插值半径，$T_R$ 为交替插值半径，两者已除以 $Rq^R$，$t_R\le T_R$。固定 $0<B<\pi$。

## 通用的半轴问题

定义与 B 无关的类 $\mathcal F$。实函数 $f\in L^\infty(\mathbb R)$ 满足 $\|f\|_\infty\le1$，并且
\[
 \widehat W(t)=\pi^{-1/2} e^{it^3/3}\widehat f(t),\qquad
 \operatorname{supp}W\subset[0,\infty).
 \tag{1}
\]
相位乘法及其逆均在温和分布上成立。令
\[
 H_f(s)=s^{-1/2}\langle W(u),e^{-su}\rangle,\qquad s>0 .
 \tag{2}
\]
测试取指数在正半轴的任意光滑快速衰减延拓，包含零点全部导数。

**命题。** 对某个 $f\in\mathcal F$ 有
\[
 \limsup_{R\to\infty}\frac{R^{1/3}}{h^{1/3}}(T_R/T-1)
 \le\liminf_{s\to+\infty}s(H_f(s)-1). \tag{3}
\]
因此用右端在 $\mathcal F$ 上的上确界可同时约束所有带宽。下文不假定 $W$ 为函数、测度或零点无原子。反向可达性见 [LIMIT](LIMIT.md)。

## 低矩迫使半轴支撑

取交替数据 $g_R(n)=(-1)^{n-1}Rq^R T_R$ 的实奇单位球实现。存在性由有限样本像紧性，且 $T_R\to T$，见 [R088](../R088/WINDOW.md)。在取得左端上极限的子列进一步抽取
\[
 f_R(c)=(-1)^{R+1}g_R((R+kc)/b)
      \ \mathop{\longrightarrow}^{*}\ f(c)
 \quad\text{于 }L^\infty(\mathbb R).
 \tag{4}
\]
可用 $L^1$ 可分性。令 $\mathcal P_R[e^{ix\xi}]=g_R(x)$ 为闭带分布谱。于是
\[
 \int \widehat f_R(t)m(t)\frac{dt}{2\pi}
 =(-1)^{R+1}\mathcal P_R[e^{iR\xi/b}m(k\xi/b)] . \tag{5}
\]
左侧绝对值总以 $m$ 反变换的一范数控制。以下反复用到
\[
 \|\mathcal F^{-1}m\|_1\le C(\|m\|_2+\|m'\|_2).
 \tag{6}
\]
其左侧在调制与频率变量缩放下不变。该式由带权 Cauchy–Schwarz 及 Plancherel 得到，适用于本页所有局部测试及极限。

对 $\varphi\in C_c^\infty((-\infty,0))$，取 $m(t)=e^{it^3/3}\widehat\varphi(-t)$。它是 Schwartz 函数。令 $\theta=\omega^{-1}(\xi)$ 在 $\xi=0$ 附近取奇解析逆，取很小的偶光滑截断 $\chi_0(\theta)$，近零为 1。则 (5) 右侧的测试可替换为
\[
 \chi_0(\theta)e^{iR\theta}\widehat\varphi(-k\theta) .
 \tag{7}
\]
误差趋零。确实，去线性调制并置 $\xi=bt/k$ 后有 $k\theta\to t$、$R(\theta-\xi/b)\to t^3/3$，连同一阶 t 导数在固定紧集收敛。在截断支撑内 $|k\theta|\asymp |t|$，后一相位及导数至多 $C_B(1+|t|)^3$，故余尾也由 (6) 控制。这一步只在零点附近作角度变换，全带原测试的遗漏由 Schwartz 尾控制。

取 (7) 的奇部，除以 $i\sin\xi$，所得为偶角测试
\[
 F_R(\theta)=D(\theta)\int\varphi(u)
             \int_0^{R+ku}\cos(v\theta)\,dv\,du,\qquad
 D(\theta)=\chi_0(\theta)\frac{\theta}{\sin\omega(\theta)} .
\]
$D$ 在零处按极限取值，光滑且在 $(-\pi,\pi)$ 紧支。设 $\operatorname{supp}\varphi\subset[-A,-a]$，$A>a>0$。当 R 大时，内积分的上限介于 0 和 $R-ka$。其第 j 个余弦系数绝对值至多
\[
 C_N\int_0^{R-ka}(1+|j-v|)^{-N}\,dv,\qquad j\ge0.
\]
因此 $j<R-ka/2$ 的系数有界，所配的矩 $u_j$ 按 [R088 式 (7)](../R088/PROFILE.md) 有指数小总和。其余系数至多 $C_N(1+ka/2+j-(R-ka/2))^{1-N}$，乘 $|u_j|\le C_B\sqrt{j+1}$ 后亦有总和趋零。配对合法性同 [英文基线](../../../01_基础知识/sampling_manuscript/baseline.tex) 的闭带余弦重构，固定 R 的角测试光滑，在 $\theta=0$ 偶延拓而在 $\pi$ 附近为零。故 (5) 趋零。由 (4)，这正给 $\langle W,\varphi\rangle=0$，证明 (1)。

## 一个有限载波均值

用 $z=e^{i\theta},\ w=B_q(z),\ P=(1-q^2)/|1+qz|^2$，$[V]=\int_{-\pi}^{\pi}V\,d\theta/(2\pi)$。本页 $\mathscr A_R$ 是输入的有限载波分布，区别于 GLOBAL 中人为指定的 Laurent 振幅，
\[
 \mathscr A_R(\theta)=\frac{(-1)^R}{\sqrt R}e^{-iR\theta}
                       \sum_{j\in\mathbb Z}u_{|j|}e^{ij\theta}.
\]
令
\[
 C(z)=\frac{1-z}{1+z},\quad J(s)=\left(\frac{s}{1+s}\right)^6,\quad
 \eta=R^{-1/2},\quad D_R(z)=\frac{J(2k C(z))}{(1+\eta C(z))^6},
 \qquad \Phi_R=-\frac{Pw D_R}{O}.
\]
$O$ 是 [GLOBAL 式 (1)](GLOBAL.md) 的外函数。特别 $P|_{z=1}=h$，$C(-q)=1/h$，$[P]=1$，$|D_R|\le1$ 在闭盘成立。设 $\sigma_R=T_R\sum_{n\le R}\pi_n/T$。则
\[
 [\Phi_R\mathscr A_R]=\sigma_R D_R(-q)+o_B(k^{-1}),\qquad
 D_R(-q)=1-\frac{6h}{2k}+o_B(k^{-1}).
 \tag{8}
\]
为核查首式，把非负频系数保持不变，负频系数换成 $c_* T\sigma_R(-q)^j$（指标 $-j$）。理想化后的 A 只有主部 $-q c_* T\sigma_R/(z+q)$。于是 $-wD_R A/O$ 在盘内解析，换到 w 坐标积分，均值为 $w=0$ 即 $z=-q$ 的值。可先对 A 的非负幂作径向平滑再取极限，此时正则化保证 $D_R/O$ 在闭盘连续。$1\le j\le R$ 的替换误差按 [RADIUS 式 (2)](RADIUS.md) 总计 $O_B(R^{-1})$，乘 $\|\Phi_R\|_1=O_B(k^{1/2})$ 后足够小。对 $j>R$ 的反射项，用
\[
 \|\Phi_R^{(4)}\|_1\le C_B(k^{9/2}+\eta^{-5/2})
\]
乘 $\sum_{j>R}j^{-4}\sqrt{1+j/R}=O(R^{-3})$ 即可。导数界来自两端片上的模分别为
$O_B(u^{-3/2}\min(1,(ku)^6))$、
$O_B(u^{1/2}\min(1,(u/\eta)^6))$，每阶导数至多多损一个 $u^{-1}$，$u$ 指离相应端点的距离。余项因此均为 $o_B(k^{-1})$。此处 $2k/h=R^{1/3}h^{-1/3}$。

## 以 Poisson 权分开转折层和远弧

固定 $L\ge2$，取
\[
 \chi_L(t)=\frac{L^2}{L^2+t^2},\qquad
 \gamma_R(\theta)=\chi_L(2k\tan(\theta/2)).
\]
由 R102 的局部界 `HARMONICS.md` 式 (13)，
\[
 \limsup_R\frac{2k}{h}
  \bigl([(1-\gamma_R)\Phi_R\mathscr A_R]-[(1-\gamma_R)P]\bigr)
 \le C_B\frac{1+\log L}{L^2}. \tag{9}
\]
具体地，取非负光滑二进单位分解，各零端片再细分至 $u\le\theta\le1.1u$，满足 R112 `c15e966` 的窄片条件。零端 $\theta\asymp u$ 记 $t_0=ku$，大参数 $\lambda=Ru^3\asymp_B t_0^3$，局部界中的 D 至多
\[
 C_B u\min(1,t_0^6)\min(1,(t_0/L)^2).
\]
这包括截断和相位的一致缩放导数界。因 $|D_R|\le1$，大参数片首项总和由 $[(1-\gamma_R)P]$ 控制。乘 k 后大参数片的余项至多 $C_B t_0^{-2}\min(1,(t_0/L)^2)$，在 $t_0\gtrsim_B1$ 求和得所示界。小参数片用 $D/\sqrt\lambda$，乘 k 后总计 $O_B(L^{-2})$（只需 L 足够大）。另一端 $D\le C_Bu,\lambda=Ru$，余项总计 $O_B(\log R/R)$，固定内段 $O_B(R^{-1})$。这证明 (9)。所有分片可在有限 R 先删极端小角再恢复，因固定 R 和 L 时振幅两端分别至少有 $9/2$ 和 $13/2$ 阶消失，去除宽度 $\zeta$ 的端角时，截断误差的 $W^{4,1}$ 范数为 $O_{R,L}(\zeta^{3/2}+\zeta^{7/2})$，故分布配对收敛。

现在证明固定 L 下
\[
 \begin{split}
 \frac{2k}{h}[\gamma_R P]&\longrightarrow L,\\
 \frac{2k}{h}[\gamma_R\Phi_R\mathscr A_R]
 &\longrightarrow
 2\int_\mathbb R \widehat W(t)\,\frac{J(it)}{\sqrt{it}}\chi_L(t)
                                          \,\frac{dt}{2\pi}.
 \end{split}\tag{10}
\]
首式直接按 $t=2k\tan(\theta/2)$ 换元。次式右端按光滑截断极限理解。先乘一个偶光滑截断，在 $|2k\tan(\theta/2)|\le M$ 等于 1，在大于 $2M$ 处为 0。记带截断的测试为 $\Psi$。角度余弦展开给出
\[
 [\Psi\mathscr A_R]
 =\frac{(-1)^R}{\sqrt R}\mathcal P_R
 [i\sin\xi\,\operatorname{Re}(\Psi(\theta)e^{-iR\theta})].
\]
实部是偶函数，按奇性可把它替换为 $\overline{\Psi(\theta)}e^{iR\theta}$，$\theta$ 取带符号角。这里截断后支撑在零点附近，测试在零点的前四阶导数连续，余弦配对可直接由光滑逼近得到。详言之，贴零再删一个宽度 $\delta_0$ 的光滑片，误差的角四阶导数一范数为 $O_{R,L,M}(\delta_0^{3/2})$，带上乘 $\sin\xi$ 后二阶导数一致趋零，故等式两边都收敛。

使用 (5)，去调制并设 $\xi=bt/k$。除最外层的 $\widehat f_R$ 外，带 $2k/h$ 的测试因子为
\[
 -\frac{2k}{h\sqrt R}\,
 i\sin\xi\,\overline{\Psi(\theta)} e^{iR(\theta-\xi/b)}
 \ \longrightarrow\
 \frac{2}{\sqrt\pi}\,e^{it^3/3}\,
           \frac{J(it)}{\sqrt{it}} \chi_L(t)
\]
乘同一 M 截断。确实 $O(e^{-i\theta})\sim\sqrt\pi b h(i\theta)^{3/2}/(2\sqrt2)$，$w(1)=1$，$C(e^{-i\theta})=i\tan(\theta/2)$。在固定支撑上函数与一阶导数收敛于 $L^2$，零端的 $J$ 留下 $|t|^{11/2}$ 阶，故 (6)、(4) 给带 M 截断的 (10)。

最后令 $M\to\infty$。左侧零端 $ku\gtrsim M$ 的部分按同一局部界，乘 k 后总模至多
$C_B\sum_{t_0\gtrsim M} t_0(L/t_0)^2=O_B(L^2/M)$（二进和）。固定内段和末端的 $\gamma_R=O_B(L^2/k^2)$，缩放导数有同阶界，故该部分趋零。右侧 $|t|\asymp A\gtrsim M$，乘相位的测试在片上模为 $O(L^2 A^{-5/2})$，一阶导数模为 $O(L^2 A^{-1/2})$，含光滑片截断。用
$\|\mathcal F^{-1}m\|_1\le C\sqrt{\|m\|_2\|m'\|_2}$（缩放 (6)），每片至多 $C L^2/A$，亦可求和。这同时证明右端定义无歧义。

## 半轴上的留数计算

记
\[
 m(t)=\frac{J(it)}{\sqrt{it}}\chi_L(t),\qquad
 m_N(t)=m(t)(1+it/N)^{-6}.
\]
(10) 右端可先用 $m_N$ 再令 $N\to\infty$，因上述二进尾界对 N 一致，紧段用 (6)。设
$\psi_N(u)=\int e^{-itu}m_N(t)\,dt/(2\pi)$，则
\[
 \int\widehat W(t)m_N(t)\,\frac{dt}{2\pi}
 =\langle W,\psi_N\rangle .
\]
严格说，W 的作用由 (6) 与三次相位求导给
\[
 |\langle W,\psi\rangle|
 \le C\bigl(\|\psi\|_2+\|\psi''\|_2+\|u\psi\|_2\bigr). \tag{11}
\]
$\psi_N$ 满足该界所需的有限范数，等式由稠密性成立。对 $u\ge0$ 向下半平面闭合，$s=it$ 的实部非负，唯一极点是 $t=-iL$。可先绕开原点的小半圆，其贡献按 $|t|^{11/2}$ 消失。因此
\[
 \psi_N(u)=\frac L2\frac{J(L)}{\sqrt L}(1+L/N)^{-6}e^{-Lu},
 \qquad u\ge0 .
\]
这足以与 W 配对。事实上若 (11) 所示空间中的函数在 $[0,\infty)$ 消失，可先稍向左平移，再截远端、光滑化，得到支撑严格为负的光滑紧支测试并在该范数逼近。故 (1) 与 (11) 自动保留零点的分布作用，无需删掉零点。于是 (10) 第二行的极限恰为 $LJ(L)H_f(L)$。

将 (8)–(10) 合并，因 $\sum\pi_n=1+O_B(R^{-1})$，得到 (3) 左侧至多
\[
 6+L(J(L)H_f(L)-1)+O_B((1+\log L)/L^2).
\]
又 $J(L)=1-6/L+O(L^{-2})$，所列主项等于
$J(L)L(H_f(L)-1)+O(L^{-1})$。令 $L\to\infty$ 即得 (3)，包括右端取扩充实数值的情形。
