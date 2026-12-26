# R087 · 对 R082 任意噪声律的独立审稿

[登记](PLAN.md) · [R086 无噪首常数复审](R086.md) · [整数及积分复算](check87.py) · [数值证据](evidence.json) · [镜像插值测试](mirror.py) · [镜像结果](mirror.json)

**裁定。** 对固定 $0<B<\pi$、整数 $R\ge1$、全轴限幅 1、闭分布谱及逐样本确定性误差，接受 [R082](../R082/README.md) 的一维式 (A)、(B)。在 `d057fde` 给定的 R086 证明中也未发现阻断首常数的漏洞。支持的结论是最坏绝对误差的加法估计。余项允许依赖 B。未复审 PAIR 的饱和拼接、实际数据或优先权。审稿基准 `068b611`，下文行号均指该版，登记 `88be9ee` 先于读证明及计算。

**另外得到一个加强。** 用带外反射的半整数矩，可把 (B) 的单列近临界区间从 $c_B\sqrt R\,q^R$ 扩到 $c'_B Rq^R$，归一增量的余项从 $O_B(R^{-1/2})$ 减至 $O_B(R^{-1})$。证明在第 4 节，独立于 R086 首常数。它只涉及这里的标量单位球，不自动给出二帧结论。

## 1　量词和尺度

令 $b=\sin(B/2),\ h=\cos(B/2),\ q=(1-h)/(1+h),\ \gamma=-\log q$。取实值连续代表，$D_R(\epsilon)$ 是估计中心一阶导数的全局最小最大半径。两个可行场的半差仍在球内、满足窗内幅度 $\le\epsilon$，故同一读数的导数直径至多为零读数半径的两倍。取上下确界中点即够，无需假设取到。零读数下正负一对给下界。取奇部还保留导数与样本界。这排除了“两场各有误差，所以半径再乘二”的误读。

沿用 $\ell=\log_+(\epsilon/q^R)$，$\epsilon=0$ 时约定为 0。令
$$
a=\min(\ell,R),\quad d=1+\log_+(R/(1+a)),\quad
L=1+a/d,\quad V=\log(1+R/L).
$$
若 $\ell\ge R$，$V$ 与原式 $\Phi=W+\log(1+\min(\ell,W))$ 均有界，$W=\log(1+R/(1+\ell))$。否则令 $x=R/(1+\ell)\ge1/2$。因 $R/L=xd(1+\ell)/(d+\ell)$，第二因子介于 $\min(d,1+\ell)$ 的一半及其本身之间，且 $d\asymp 1+W$。因此 $V=\Phi+O(1)$。这里的常数可绝对取定。举例，$\ell=R^\beta,\ 0<\beta<1$ 时，$V-W=\log\log R+O_\beta(1)$，降为 $W+O_B(1)$ 会改变定理。

## 2　FILTER 上界

对应 [FILTER](../R082/FILTER.md) 19–55 行。令 $z=1+\cos x$，$Y=(1+h^2-z)/b^2$，$F(z)=\gamma-\operatorname{arcosh}Y$。在 $0\le z<2h^2$，
$$
F'(z)=\big[(2h^2-z)(2-z)\big]^{-1/2},\quad F'(0)=1/(2h).
$$
取 $0\le K\le R/4$，$n=R-K$，$P_K$ 为 $\exp(nF)$ 在零的 K 次截断，$U=q^nP_K(2)$。$P_K$ 可在 2 求值，并不要求原级数收敛到 2。$K=0$ 时 $U=q^R$，无需写含 $1/K$ 的式子。

**展宽代价有双侧界。** 对 $K\ge1$，
$$
\left(\frac{n}{h q K}\right)^K
\le\frac{U}{q^R}\le
\left(\frac{6n}{h^2 q K}\right)^K. \tag{1}
$$
左侧仅取最高次中的线性指数贡献 $2^K(n/(2h))^K/K!$ 并用 $K!\le K^K$。右侧在 $u=h^2 K/n\le h^2/3$ 取幂级数，$F'(z)\le1/h$ 于 $[0,u]$。非负性给 $P_K(2)\le(2/u)^K e^{nF(u)}\le(2e^h n/(h^2 K))^K$。因而对这个构造，$\log(U/q^R)=K\log(R/K)+O_B(K)$。特别 $K=1$ 时比值恰为 $(1+(R-1)/h)/q$，不可能一致只付 $O_B(K)$。这个反例针对删去对数的简化，对其他构造没有最优性含义。

可取 $C=6/(h^2q),\ \delta=\min(1,\gamma)/2,\ M=2+\log(2C/\delta),\ \alpha=\delta/(4M)$。$K=\lfloor\alpha a/d\rfloor$ 有 $K+1\asymp_B L$。函数 $k\log(CR/k)$ 在 $0<k\le R$ 递增，故可用未取整值上界。$K\ge1$ 时 $a\ge1$，$\log(R/a)\le d-1+\log2$，故 (1) 的对数至多 $\alpha a[2+\log(2C/\alpha)]\le\delta a$，最后用 $M+\log(4M)\le4M$。于是
$$
U\le q^R e^{\delta a}\le \min(q^R+\epsilon,e^{-\gamma R/2}).
$$
这覆盖 $\epsilon=0$、$0<\epsilon<q^R$ 和 $a=R$。向上取整会在极小预算意外产生 $K=1$，因此原文的向下取整有用。

**均值与绝对权。** 对应 57–82 行。记 $H_0=q^nT_n(Y)P_K(z)$，$\sigma^2=(K+1)/n\le1$，$\mu$ 为 $H_0$ 的整周期均值。带外双曲表示给 $\frac12 e^{-nF}P_K\le H_0\le1$，$z=2h^2$ 仅用连续极限。在 $\pi-|x|\le h\sigma$ 有 $z\le h^2\sigma^2/2$，次数均值 $nzF'(z)\le (K+1)/2$，Markov 界给 $H_0\ge1/4$。故
$$
\mu\ge h\sigma/(4\pi)-U\ge h\sigma/(8\pi)
$$
对充分大 R 成立，因 $\sigma\ge R^{-1/2}$。有限小 R 可取零估计和带内光滑截断，不能无条件删去 $-U$。负部均值至多 U，归一 $H=H_0/\mu$ 后每个复 Fourier 系数模至多 $1+2U/\mu$，整周期均方 $\lesssim_B1/\sigma$。$p'=1-H,\ p(0)=0$ 的正弦权为 $-2\widehat H_j/j$。分在 $J=\lceil1/\sigma\rceil$，低频代价至多 $2\log J+O_B(1)$，尾部由 Cauchy–Schwarz 至多 $C_B/\sqrt{\sigma J}$。$2\log J=V+O_B(1)$。两侧样本各付半权，总噪声代价正是 $\epsilon\sum |b_j|$。

**闭谱残差。** 对应 84–99 行。令 $\omega(\theta)=2\arcsin(b\sin(\theta/2))$。带内 $Y=-\cos\theta$，$\omega'$ 与 $P_K(1+\cos\omega)$ 同为非负递减，分部积分给每个前缀 $|x-p(x)|\le C_BU/(n\sigma)$，导数界 $C_BU/\sigma$。在两端外接长 $1/n$ 的直线至零，得到连续分段光滑的 $u$，取值为带内 $i(x-p(x))$。一阶弱导数无跳跃点质量。用权 $1+(t/n)^2$，
$$
\|\check u\|_1\le C\sqrt n(\|u\|_2+\|u'\|_2/n)
\le C_B U/\sqrt{K+1}.
$$
先对 $g(\lambda\,\cdot)$ 插入开带内光滑截断，卷积结合律可在 $L^1,L^\infty$ 间使用。此时乘子的折点不接触谱。再由支配收敛及导数连续性令 $\lambda\uparrow1$。闭端分布无需乘以折点处不可微的函数。结论为
$D_R(\epsilon)\le\epsilon(V+C_B)+C_B(q^R+\epsilon)$，尤其 $D_R(0)\le C_B q^R$。


## 3　TAIL 下界

对应 [TAIL](../R082/TAIL.md) 5–55 行。为避开 h 重名，以 $H$ 表示该文积分下限，$\delta_0>0$ 表示固定测度预算。$P=\sum a_\nu\sin(\nu\cdot\xi)$，$A=\sum (1-\tau_\nu)|a_\nu|,\ \epsilon Z=\|v\cdot\xi-P\|_\infty,\ w=\|v\|_1$，球上取上确界。实和范数 $\delta_0\|f\|_\infty+\epsilon\sum (1-\tau_\nu)|a_\nu|$ 的对偶单位球是两个约束的交。消去图空间 $(P_a,-a)$ 得实测度总变差 $\le\delta_0$ 及各正弦矩模 $\le\epsilon(1-\tau_\nu)$。最小距离为 $\epsilon\inf(A+\delta_0 Z)$。保留正负指标只重复约束。取一维、$\delta_0=1,\tau=0$ 即给所需子类，无须把一般有界函数的谱视作测度。

二维取反射后非负方向分量，$Q_u(x)=P_1(x,u)+P_2(u,x)$，其中 $P_j$ 为对第 j 轴取奇部。带宽 $B_u=\sqrt{B^2-u^2}$，两次投影均不增上确界，故 $|Q_u(x)-wx|\le2\epsilon Z$。一维取 $Q_u=P,\ B_u=B$。令 $\nu=(n,m)$，$m'=(-1)^{n+m}m,\ k=n+m'$。在 $\pi-s$ 处两部分去掉 $(-1)^{n+1}$ 后为 $\sin(ns)\cos(m'u)+\cos(nu)\sin(m's)$。当 $s=u$ 化为 $\sin(ku)$。当 $|s|\le u$，将 $m'$ 当实参从 $-n$ 积分，模至多 $2\min(1,|k|u)$。这也覆盖 $k=0$ 与负指标，不能各自为两轴单独花一份成本。

**保留的余量可以给显式常数。** 令 $X=|k|u_0,\ Y=|k|H$，$0<H\le u_0/2$，$T_H=(2/\pi)\int_H^{u_0}(1-u/u_0)\sin(ku)\,du/u$。先取 $k\ge0$。有
$$
1-|T_H|\ge\frac1{8\pi}\left(\frac1{1+X}+\min(1,Y)\right). \tag{2}
$$
对 $k=0$ 直接成立。其余情形，$1-T_0=(2/\pi)\int_X^\infty(1-\cos z)z^{-2}dz$。取 $M=\max(1,X)$，积在 $[M,4M]$ 的贡献至少 $2(3M-2)/(16\pi M^2)$。$Y\le\pi/2$ 时删去的首段至少 $2Y/\pi^2$，至多 $1-\pi^2/96$，上界用 $\sin z/z\le1-z^2/8$ 于该段。若 $T_H<0$，因 $T_0\ge0$，仍有 $1-|T_H|\ge\pi^2/96$。若 $Y>\pi/2$，递减振幅和正弦原函数给 $|T_H|\le4/(\pi Y)\le8/\pi^2$。负 k 由奇性得证。

取 $u_0\le1$，大指标的固定 $\tau_\nu=O((1+|\nu|)^{-2})$ 可由 (2) 第一项的一半吸收，因 $|k|\le\sqrt2|\nu|$。对剩余有限非零指标，缩小 $u_0$ 使 $|T_H|\le(1-\tau_\nu)/2$。因此 $S=\sum |a_\nu|(1-\tau_\nu-|T_H|)$ 非负，且控制 $\sum |a_\nu|\min(1,H|k|)$。从而
$$
A\ge S+\frac2\pi\int_H^{u_0}(1-u/u_0)Q_u(\pi-u)\,\frac{du}u,\quad
|Q_u(\pi-s)|\le C(u/H)S.
$$
后一式要求 $H\le u\le u_0,\ |s|\le u$。常数不能任意独立于 $\tau$ 或 $\delta_0$。

**外推尾项。** 对应 58–96 行。取第 2 节带宽 $B_u$ 的 $K=0$ 比较多项式 $p_*$。令 $\gamma_u=-2\log\tan(B_u/4)$。对小 $u_0$，$B_u$ 留在 $(0,\pi)$ 紧集，$\gamma_u-\gamma\in[0,Du^2]$。归一核带外距 $\pi$ 为 s 时至多 $C_B\sqrt R e^{-c_B R s^2}$，因 $F(1-\cos s)\gtrsim_B s^2$。从带端积分得 $|p_*(\pi-u)-(\pi-u)|\le C_Be^{-c_B Ru^2}$，且整周期有界。

把 $(Q_u(x)-wp_*(x))\sin x$ 写成 $\cos x$ 的至多 $N=R+1$ 次多项式。一次正弦因子既消掉奇性也引入后面的 $1/\sin u$。令
$$
G_u(s)=\operatorname{arcosh}\frac{\cos s+1-\sin^2(B_u/2)}{\sin^2(B_u/2)},\quad
f(s)=(Q_u-wp_*)(\pi-s)\sin s\,e^{-N G_u(s)}.
$$
在统一小复盘 $|s|\le r_0$ 取 $\Re G_u>0$ 分支，$G_u(0)=\gamma_u$，二阶下降系数为 $1/(4\cos(B_u/2))$。于是小实 s 有 $a_0s^2\le\gamma_u-G_u(s)\le d_0s^2$。仿射化带内区间后代入 $-(\zeta+\zeta^{-1})/2$，乘 $\zeta^N$ 在零可去，单位圆上只用实带内界。取 $\zeta=e^{-G_u(s)}$ 得全盘界 $Cq^R(1+Z)e^\ell$。另一方面 $|s|\le\theta u$ 实段上有 $Cu[1+(u/H)S]e^{-N\gamma_u+Nd_0\theta^2u^2}$。

取 $d_0\theta^2<a_0/4,\ J=2/\theta,\ \lambda\log J<a_0/4$，$M=\lceil\lambda Nu^2\rceil$。Taylor 余项在半径 u 至多 $Cq^R(1+Z)e^\ell(u/r_0)^{M+1}$，其中 $u\le r_0/2$。实多项式从 $[-\theta u,\theta u]$ 外推到 u 成本至多 $T_M(1/\theta)\le J^M$。还原时，实段部分余下 $\exp(-cNu^2)$，向上取整只多常数 J。余项多出的一次 u 付清 $1/\sin u$，并有
$$
q^Re^{N\gamma_u}=e^{\gamma+N(\gamma_u-\gamma)},\qquad
(Ju/r_0)^M e^{DNu^2}\le e^{-(\lambda/2)Nu^2\log(1/u)}
$$
只要 $\log(1/u_0)\ge2D/\lambda+2\log(J/r_0)$ 且 $Ju_0<r_0$。这一步解释了强化对数的来源。若遗漏余项的一次 u 或先将 $\log(1/u)$ 换为常数，不能按原式闭合。

**积分和边界。** 对应 98–116 行。$\ell\ge R$ 或 $H=\sqrt{K_0 L/R}>u_0/2$ 时 $V=O(1)$，以非负性结束。否则 $RH^2\ge K_0\ge1$，可用上式，$R/L>1$。由 $L\le1+\ell$ 得
$\ell\le Ld\le L[1+\log K_0+2\log(1/H)]$。
先固定 $u_0<e^{-1}$ 和上述常数，再取足够大的 $K_0$，使右侧至多 $(c/2)RH^2\log(1/H)$。因 $u^2\log(1/u)$ 递增，尾项在积分区间被 $C(1+Z)e^{-c'Ru^2}$ 控制。置 $s=u/H$，总误差至多 $C(1+Z+S)e^{-c'K_0}/(2c'K_0)$，这里用 $s\ge1,\ s^2\ge1+2(s-1)$。再次增大固定 $K_0$ 即可吸收 $\delta_0 Z/2+S/2$，且先前条件仍满足。主积分为 $2w\log(1/H)+O(1)=wV+O(1)$。这验证 $A+\delta_0 Z\ge wV-C$，未将 R 或 $\epsilon$ 塞进常数。


## 4　BASE 独立证明及加强

对应 [BASE](../R082/BASE.md) 13–63 行。原文用有限测度插值，其 $\|\mu\|_{\rm TV}$ 足以推出 (B)。下面给出无需外引权和渐近式的另一条证明。第 2 节的零展宽核即可用。为避免符号混淆，现将整周期均值记为 $\langle\cdot\rangle$。

**绝对权和。** 取 $y=\pi-x$，
$$
M_j(y)=T_j((h^2+\cos y)/b^2)
      =T_j(\cos y+(h^2/b^2)(1+\cos y)).
$$
$M_j$ 的全部余弦系数非负。Taylor 展开中的导数由 $T'_n(\cos y)=n\sin(ny)/\sin y$ 展开为非负余弦组合，可反复求多项式导数，乘 $(1+\cos y)^a$ 仍保持非负。故 $K=0$ 的权和恰为
$$
S_R=\frac{\langle M_R(y)\,[-2\log(2|\sin(y/2)|)]\rangle}{\langle M_R\rangle}. \tag{3}
$$
理由是 $H(\pi-y)=M_R/\langle M_R\rangle$，第 j 个正弦权模为其第 j 个复系数乘 $2/j$。对数核的第 j 个非零复系数为 $1/|j|$，可先径向阻尼再取极限。分子分母必须使用相同归一化。$M_R$ 允许有负值。

令 $\eta(y)=\operatorname{arcosh}((h^2+\cos y)/b^2)$ 于零附近，展开
$$
\eta(y)=\gamma-\frac{y^2}{4h}+\frac{h^2-3}{192h^3}y^4+O_B(y^6).
$$
零邻域之外 $q^R|M_R|$ 指数小，邻域内保留双曲余弦正指数一支。置 $y=2\sqrt{h/R}\,t$，在半轴按 $e^{-t^2}$ 归一。分子先精确减 $\log(R/(4h))$ 倍分母，避免将 $\log R$ 带进余项。此后核为 $-2\log t+ht^2/(3R)+O_B(t^4/R^2)$，密度乘子为 $1+(h^2-3)t^4/(12hR)+O_B((t^6+t^8)/R^2)$。可先在 $t\le R^{1/12}$ 展开，再用高斯尾控制其余积分，$|\log t|$ 在零可积。由半高斯矩 $\mathbb E t^p=\Gamma((p+1)/2)/\sqrt\pi$ 和倍角公式，
$$
\mathbb E(-2\log t)=\gamma_E+2\log 2,\quad
\mathbb E t^2=1/2,\quad
\operatorname{Cov}(t^4,-2\log t)=-2.
$$
所以
$$
S_R=\log R+\gamma_E-\log h+\frac1{2hR}+O_B(R^{-2}). \tag{4}
$$
这里 $1/(2hR)$ 只属本微分器，不能直接视为最优半径增量的下一项。

**插值系数。** 令 $\mathcal V(\sin(jx))=v_j,\ |v_j|\le\epsilon$。沿用 $s=(\cos x-1+b^2)/b^2,\ W_k=1+2\sum_{j=1}^kT_j$ 及 $\beta_k=\mathcal V(\sin x\,W_k(s))$。在 y 坐标单项只差符号。$\sin y\,M_j$ 的 Taylor 零阶项 $\sin y\cos(jy)$ 正弦绝对权和至多 1。正阶项在最后求导时用 $\sin y\,T'_n(\cos y)=n\sin(ny)$，再乘 $(1+\cos y)^a$ 仍为非负正弦组合，因每次乘 $\cos y$ 只平移一次，零频正弦消失。因此总绝对权和至多
$$
2+\left|\frac1\pi\int_0^\pi (1+\cos y)M_j(y)\,dy\right|
\le C_B q^{-j}/\sqrt{j+1}.
$$
这里用 $\int_0^\pi\sin(ny)\cot(y/2)\,dy=\pi$ 对正整数 n 成立及第 2 节高斯包络。求几何前缀和即得 $|\beta_k|\le C_B\epsilon q^{-k}/\sqrt{k+1}$。更具体地，
$$
\sum_{k<R}(R-k)|\beta_k|\le C_B\epsilon q^{-R}/\sqrt R=:E_R, \tag{5}
$$
因为令 $j=R-k$ 后 $\sqrt{R/(k+1)}\le\sqrt j$，而 $\sum_{j\ge1}j^{3/2}q^j$ 收敛。

**给每个矩加一项反射。** 对 $0\le\theta\le\pi$，定义
$$
\begin{aligned}
d\mu&=\frac{\sum_{k<R}\beta_k[\sin((k+1/2)\theta)-\sin((2R-k-1/2)\theta)]}
{\pi b\sqrt{1-b^2\sin^2(\theta/2)}}\,d\theta,\\
J(z)&=\int_0^\pi\sin(z\omega(\theta))\,d\mu(\theta).
\end{aligned}
$$
反射项对应半整数基的序号 $2R-k-1\ge R$。测试 $\sin x\,W_j(s)$，代 $x=\omega(\theta)$ 后消去分母得 $2\sin((j+1/2)\theta)/\pi$。半整数正交性故给 $\beta_j$，$j<R$。三角可逆得 $J(j)=v_j$。$J$ 为奇实带限场，且 $\|\mu\|_{\rm TV}\le C_BE_R$。这里的测度在角域，推前到 $[0,B]$ 后总变差不增。

两正弦之差等于 $-2\cos(R\theta)\sin((R-k-1/2)\theta)$。写 $d\mu=-2\cos(R\theta)A(\theta)d\theta$，则 (5) 和分母有正下界给
$$
|A(\theta)|\le C_BE_R\theta,\qquad |A'(\theta)|\le C_BE_R .
$$
展开 $\sin(z\omega)\cos(R\theta)$。当 $|z|\le R/2$，两相位导数单调且模 $\ge R/2$，分部积分得 $O_B(E_R/R)$。否则在 $[t,2t]$，$t=\pi/2,\pi/4,\ldots$，由
$$
-\omega''(\theta)=\frac{b h^2\sin(\theta/2)}{2(1-b^2\sin^2(\theta/2))^{3/2}}
\ge c_B\theta
$$
得相位二阶导模至少 $c_B Rt$。振幅上确界加片内总变差至多 $C_B E_Rt$。分出一阶导模小于 $\sqrt{c_B Rt}$ 的区间，其长至多 $2/\sqrt{c_B Rt}$，其余单调分部积分。每片贡献至多 $C_BE_R\sqrt{t/R}$，可和。于是
$$
\boxed{\|J\|_{\infty,\mathbb R}\le C_B E_R/\sqrt R\le C'_B\epsilon q^{-R}/R=:\eta_R.} \tag{6}
$$
此处抑制零端的线性因子来自反射，单用总变差不能推出 (6)。

**插入与抽离。** 以第 2 节 $K=0$ 的 p 为见证，带内原函数误差至多 $C_B q^R/\sqrt R$。因此用总变差界得 $|J'(0)-\sum b_jv_j|\le C_B\epsilon/R$，取上确界后为 $\epsilon S_R+O_B(\epsilon/R)$。取 $0<\epsilon\le c'_B Rq^R$ 保证 $\eta_R\le1$。任一可行场减去相同样本的 J 后除以 $1+\eta_R$ 即无噪可行。反向将无噪场乘 $1-\eta_R$ 再加 J。两侧距离 $D_R(0)+\sup_vJ'(0)$ 均至多 $\eta_R D_R(0)\lesssim_B\epsilon/R$。结合 (4) 得
$$
\boxed{\frac{D_R(\epsilon)-D_R(0)}{\epsilon}
=\log R+\gamma_E-\log h+O_B(R^{-1}),\qquad
0<\epsilon\le c'_B Rq^R.} \tag{7}
$$
这一加强只需 $D_R(0)\lesssim_Bq^R$。不能在除以任意小噪声前以首项渐近值替代精确基线。

## 5　任意噪声拼合和压力测试

当 $\epsilon\ge q^R$，第 2、3 节夹住 $D_R(\epsilon)/\epsilon$ 于 $V+O_B(1)$，再扣基线代价有界。当 $0<\epsilon<q^R$，$V=\log(1+R)$，充分大 R 用 (7)，有限多个小 R 中未被 (7) 覆盖的预算仍有 $q^R/\epsilon\le1/(c'_BR)$。故原式 (A) 对任意正噪声成立。$\epsilon=0$ 本身不作除法。$\epsilon\ge1$ 已饱和，此时 $\ell\ge\gamma R$，$\Phi=O_B(1)$，加法式不能解释为相对等价。

- $R=1,K=0$ 给 $H(\pi-y)=1+\cos y/h^2$，非零复系数模为 $1/(2h^2)$。$h=1/16$ 时达 128。它反驳“有限窗归一后系数必不超过 1”，未反驳带负部保护的原式 (4)。
- 不能把 (A) 的常数改成对所有 B 统一。取 $h=R^{-2}$、$R\ge2,\ \epsilon=q^R\to1$。用一个覆盖 $[-\pi,\pi]$ 的固定光滑截断，导数一致有界，左侧有界，$\Phi=\log(1+R)$ 却发散。
- 式 (7) 不能不加条件延至所有 $\epsilon$。即使固定 B，取 $\epsilon=1$ 也与饱和矛盾。这里只给充分区间，不断言 $Rq^R$ 是必要分界。


## 6　复算与未查范围

[check87.py](check87.py) 仅用标准库与 mpmath 1.4.1，工作精度 85 位。取 $h\in\{1/16,1/5,1/2,4/5,15/16\}$。不导入被审程序。

- **FILTER。** 取 $R=1,4,16,64,256$ 及去重的 $K=0,\min(1,\lfloor R/4\rfloor),\lfloor R/4\rfloor$，共 60 例。正 K 为压力测试，不声称是所选保守 $\alpha$ 产生的次数。直接以 $(1+h^2-z-\sqrt{(2h^2-z)(2-z)})/(1-h)^2$ 作 $e^F$，截断平方乘幂。用 Laurent 整数组成 $M_n$，乘 $(1-\cos y)^j$ 的二项式系数，不取傅里叶采样。式 (1)、两端值、负部保护、余弦非负与单项正弦质量均由精确分数或整数通过。$R=256,K=0$ 时，$R(S_R-\log R-\gamma_E+\log h)$ 依序为 8.12720、2.51148、1.00114、0.62495、0.53308，式 (4) 预测极限为 8、2.5、1、0.625、$8/15$。
- **TAIL。** 18 个积分含 $|k|H=\pi/2$ 的切换点，直接分段积分与正弦积分公式最大差小于 $10^{-83}$。式 (2) 左侧除括号最小 0.63210 以上。578 个含负指标和零和指标的切片恒等式误差小于 $10^{-83}$。强化外推和吸收步骤依赖第 3 节解析论证。
- **R086。** [正积分](R086.md) 取 $R=16,256,4096$，$\rho=3/4,999/1000$ 共 30 例。有限误差除以所给上界最大 0.722 以下。另对 $R=16,\rho=3/4$ 的五个带宽以原角积分检验，缩放导数相对差低于 $10^{-67}$，零窗最末样本残差低于 $10^{-90}$，首个漏样本相对差低于 $10^{-42}$。结果未除以全轴范数。
- **镜像。** [mirror.py](mirror.py) 另取 $h=1/5,1/2,4/5$，$R=1,4,12$ 及两套奇样本，共 18 例。精确正弦行算 $\beta_k$，整数样本角被积函数为次数至多 $3R-1$ 的偶三角多项式，$2R$ 个中点在精确算术下足够。最大样本残差小于 $4.2\times10^{-76}$。中心导数及五个实轴探针另比较 384、768 中点，差小于 $3.9\times10^{-76}$。探针含 $R/b$ 的退化驻点，所得 $Rq^R|J|$ 最大约 1.22412。有限采样不证明全轴界，也未用探针确定 $c'_B$。

PowerShell 7 从仓库根目录执行下列命令。两份程序各运行两次，第二次结果均与首次保存的 JSON 字节相同。脚本默认只读，传 `--write` 才可创建缺少的本次证据。浮点探针只作诊断，版本变化应先查差异。

```powershell
Set-Location -LiteralPath '06_实验与结果/reviews/R087'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
foreach ($script in 'check87.py','mirror.py') {
    & $conda run --no-capture-output -n py312 python -I -B -X utf8 -W error $script
    if ($LASTEXITCODE) { throw "复核失败 $script" }
}
```
