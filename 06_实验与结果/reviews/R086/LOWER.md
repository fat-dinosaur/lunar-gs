# R086　高维下界、任意预算与饱和余量

复核 [R081 LOWER](../R081/LOWER.md)、[ALL](../R081/ALL.md) 与 [R082 TAIL](../R082/TAIL.md)、[PAIR](../R082/PAIR.md)。以下用 $d$ 表示固定维数。$q=\tan^2(B/4)$，$\epsilon>0$，$0<t\le1/2$。写
$$
 \ell=\log_+(\epsilon/q^R),\quad a=\min(R,\ell),\quad
 D=1+\log_+\frac{R}{1+a},\quad L=1+a/D,\quad
 V=\log(1+R/L),\quad w=\|v\|_1,\quad r=2\epsilon/t .
$$
先核同一份格点预算的下界，其后再考虑相位校正和饱和。

## 1　加权距离、最大坐标与次大坐标

反射坐标使 $v_j\ge0$。取窗内非中心权 $0\le\tau_n\le1-\delta'$，$\tau_n\le C'(1+\|n\|_\infty)^{-2}$。选取正弦频率的正负指标时可全保留。令
$$
 P(\xi)=\sum_n a_n\sin(n\cdot\xi),\quad
 A=\sum_n(1-\tau_n)|a_n|,\quad
 Z=\|v\cdot\xi-P\|_{\infty,\mathcal B}/\epsilon ,
$$
$\mathcal B$ 为闭球。对每个固定 $\lambda>0$ 要证
$$
 A+\lambda Z\ge w V-C_{B,d,\lambda,\delta',C'}. \tag{1}
$$
其实数对偶为物理空间中实正弦场 $J(z)=\int\sin(\xi\cdot z)d\mu$，$\|\mu\|_{\rm TV}\le\lambda$，$|J(n)|\le\epsilon(1-\tau_n)$ 的 $\partial_vJ(0)$ 上确界至少 $\epsilon(wV-C)$。理由是把 $(v\cdot\xi,0)$ 到 $(P,-a)$ 子空间的距离取在 $\lambda\|\cdot\|_\infty+\epsilon\sum(1-\tau_n)|\cdot|$ 中。消去子空间的单位泛函第一部分为测度，第二部分由正弦矩决定。非中心权严格正，正负重复不影响全保留时的对偶。中心恒为零，须删去。

取 $0<h\le u_0/2$，$0<u_0\le1$，令
$$
 T(k)=\frac2\pi\int_h^{u_0}(1-u/u_0)\sin(ku)\frac{du}u .
$$
对实 $k$，
$$
 1-|T(k)|\ge c\big[(1+u_0|k|)^{-1}+\min(1,h|k|)\big]. \tag{2}
$$
验证时先取 $k\ge0$。$h=0$ 的 $T_0$ 满足 $1-T_0=(2/\pi)\int_{ku_0}^\infty(1-\cos x)x^{-2}dx\asymp(1+ku_0)^{-1}$，且 $0\le T_0\le1$。若 $kh\le\pi/2$，删去首段介于 $2kh/\pi^2$ 和固定常数 $(2/\pi)\int_0^{\pi/2}\sin x\,dx/x<1$ 之间。变号后保留固定余量，否则加上原余量。若 $kh>\pi/2$，分部积分用递减权给 $|T(k)|\le4/(\pi kh)<8/\pi^2$。这特别允许下文的横频组合不是整数。

取固定偶光滑概率密度，支撑在 $1\le|Y|\le2$，设 $Y_i$ 独立同分布，$\psi$ 为其特征函数。对大常数 M 定义
$$
 W_j(n)=\mathbb E T(n_j+M\sum_{i\ne j}n_iY_i).
$$
它等于积分中除去权后的因子换成 $\sin(n_j u)\prod_{i\ne j}\psi(M n_iu)$ 所得的值。把单个 n 坐标重排至 $|n_1|=N\ge|n_2|=pN\ge\cdots$。下述估计不依赖方向 v，因而也覆盖 $v_j=0$、近轴和等坐标的情况。

* 若 $N'_j=\max_{i\ne j}|n_i|>0$，仅保留一个衰减因子，用 $\psi\in L^1$ 得 $|W_j|\le C|n_j|/(M N'_j)$。当 $p\ge p_0>0$，取 $M$ 充分大使总和不超过 $1/2$。
* 当 $p\le p_0\le1/(8d)$，置 $H=1+u_0(1+2dMp)N$、$m=\min(1,hN)$。主轴由 (2) 得 $1-|W_1|\ge c(H^{-1}+m/2)$，因为横频绝对值至多 $2dMpN$ 且对称，至少一半概率不会减少主轴频率的绝对值。对 $j>1$，$X=M\sum_{i\ne j}n_iY_i$ 满足 $|X|\ge3MN/4$。若 $M\ge4$，$X+n_j$ 仍与 X 同号且模至少 $MN/2$，符号平均为零。故 $T_0$ 的期望模至多 $C/(1+u_0 MN)$。删去的首段对 Y 平均后模至多 $C hpN$，由正弦乘特征函数可见。合并前一个直接界，得
$$
 |W_j|\le C\min\{p/M,(1+u_0MN)^{-1}+hpN\}
 \le C\left[\frac{1/M+(1+2d)p}{H}+p m\right].
$$
最后一步可用 $\min(x,y+z)\le\min(x,y)+\min(x,z)$，并把第一项乘 $H=1+(1/M+2dp)u_0 MN$。先取 $p_0$ 小、再取 M 大，所有次轴之和可由主轴两种缺额各支付一半。$p=0$ 时次轴全零。
* 因为 $H\le(1+2dM)(1+u_0N)$，两种情形共同给 $\sum_j|W_j|\le1-\eta_0[(1+u_0N)^{-1}+m]$。先在所有大 N 上用 $(1+N)^{-2}$ 衰减支付 $\tau_n$。再对余下有限 N 缩小 $u_0$，用 $|W_j|\le 2u_0|n_j|/\pi$ 使总和至多 $\delta'/2$。于是
$$
 \sum_j|W_j|\le 1-\tau_n-\eta\min(1,hN) \tag{3}
$$
对某个固定 $\eta>0$ 成立。$d=1$ 直接用 (2) 及相同加权步骤。

## 2　横频切片与次对数

令 $P_j$ 为对第 j 轴奇、其他轴偶的投影。每项变成 $\sin(n_j\xi_j)\prod_{i\ne j}\cos(n_i\xi_i)$。坐标反射在球上保范数，故 $\|P_j-v_j\xi_j\|_{\infty,\mathcal B}\le\epsilon Z$。取横频 $\xi_i=MuY_i$，以 $Q(x)$ 记 $P_j$ 在纵坐标 $\xi_j=x$ 的切片。令 $S_h=\sum |a_n|\min(1,h\|n\|_\infty)$，则
$$
 I:=\frac2\pi\sum_j\int_h^{u_0}(1-u/u_0)\mathbb E Q(\pi-u)\frac{du}u
 \le A-\eta S_h,\quad
 |Q(\pi-s)|\le (u/h)S_h\quad (|s|\le u).
$$
首式逐项用 $(-1)^{n_j+1}W_j$ 和 (3)，次式用 $|\sin(n_js)|\le\min(1,u\|n\|_\infty)$。投影虽然做了 d 次，$I$ 从始至终只消耗一个 A。

取 $b=(B^2-M^2u^2\sum_{i\ne j}Y_i^2)^{1/2}$，缩小 $u_0$ 后 $B/2\le b\le B$。记 $q_b=\tan^2(b/4)$，$\gamma_b=-\log q_b$、$\gamma=-\log q$，故 $0\le\gamma_b-\gamma\le C_{B,d}u^2$。带内 $Q$ 距 $v_j x$ 至多 $\epsilon Z$。取 R082 零展宽比较多项式 $P_{R,b}$，全周期有界，带内残差 $O(q_b^R/\sqrt R)$，在 $\pi-u$ 距 $\pi-u$ 不超过 $Ce^{-cRu^2}$。后一项由其带外归一峰核 $\le C\sqrt R e^{-cR(\pi-|x|)^2}$ 从 b 积至 $\pi-u$ 即得。为直接使用该比较，$u_0$ 另取小于 $\pi-B$。

记 $N'=R+1$，
$$
 G_b(s)=\operatorname{arcosh}\frac{\cos s+1-\sin^2(b/2)}{\sin^2(b/2)},\quad
 f(s)=[Q(\pi-s)-v_jP_{R,b}(\pi-s)]\sin s\, e^{-N' G_b(s)} .
$$
在 $|s|\le r_0$ 的统一小复盘取 $G_b(0)=\gamma_b$ 的解析支。小实 s 有 $c_1s^2\le\gamma_b-G_b(s)\le c_2s^2$。正弦多项式之差乘正弦是关于余弦的次数 $\le N'$ 的多项式，故在该盘
$$
 |f|\le C q^R (1+Z)e^\ell .
$$
用从 $[\cos b,1]$ 到 $[-1,1]$ 的线性映射，再以 $-(\zeta+\zeta^{-1})/2$ 代入、乘 $\zeta^{N'}$，单位圆上界为带内误差，取 $\zeta=e^{-G_b(s)}$ 即得。实段 $|s|\le\theta u$ 的界另有 $Cu[1+(u/h)S_h]e^{-N'\gamma_b+N' c_2\theta^2 u^2}$。

先取 $\theta$ 小，使 $c_2\theta^2<c_1/4$。再取 $\alpha>0$ 小使 $\alpha\log(2/\theta)<c_1/4$。Taylor 截到 $K=\lceil\alpha N'u^2\rceil$，在 $|s|\le u\le r_0/2$ 的余项为 $O(q^R(1+Z)e^\ell(u/r_0)^{K+1})$。从实段到 u 的多项式外推至多放大 $(2/\theta)^K$。乘回 $e^{N'G_b(u)}/\sin u$ 时，实段和 Taylor 项各自多出的一次 u 抵销分母。第一项指数仍至少衰减 $c_1N'u^2/2$。第二项指数至多
$$
 \ell+N'u^2\left[C_{B,d}-\alpha\log\!\frac{r_0\theta}{2u}\right].
$$
最后缩小 $u_0$，括号可压到 $-(\alpha/2)\log(1/u)$。这验证了原稿最关键的加强，即
$$
 |Q(\pi-u)-v_j(\pi-u)|
 \le C[1+(u/h)S_h]e^{-cRu^2}
       +C(1+Z)e^{\ell-cRu^2\log(1/u)}. \tag{4}
$$
所有常数在 Y、方向、窗宽上统一。若把最后一个对数换成常数，R081 LOWER 中的较弱尺度仍成立，却不能推出 ALL 的次对数。

令 $Rh^2=K_0 L$。若 $\ell\ge R$ 或 $h>u_0/2$，V 有界，(1) 已成立。其余情形有 $u_0<e^{-1}$ 且
$\ell\le LD\le L(1+\log K_0+2\log(1/h))$。$K_0$ 足够大即使 $\ell\le(c/2)Rh^2\log(1/h)$。利用 $u^2\log(1/u)$ 在所取区间递增，(4) 的第二项可压为 $C(1+Z)e^{-c'Ru^2}$。以 $u/h$ 换元，所付积分可由增大 $K_0$ 限在 $1+\eta S_h/2+\lambda Z/2$ 内，而目标积分为 $2w\log(1/h)+O_d(1)=wV+O(1)$。结合 I 的上界，得 (1)。

## 3　中心项与饱和

记 $D_*=D_*(v)$ 为合法物面的最大光学方向导数模（按上确界）。全局任一点可平移到中心。故将任一近极值场关于半亮缩放 $\min(1,r/D_*)$，另一世界取其 $+tv$ 平移，首帧差和次帧差互为相反数、模不超 $t\min(D_*,r)\le 2\epsilon$。得 $M_R(\epsilon)\ge\min(D_*,r)$。若 $r\ge D_*$ 则恰饱和。

若 $r\le(1-\delta)D_*$ 且固定 $0<\delta<1$，复核 R082 PAIR 的近极值局部化后，高维依赖只有固定 d 的积分和紧性。

1. 有方向一致的 $D_*\ge (B/4)\min_{\mathcal B}\widehat K>0$，用频率 $Bv/2$ 的正弦实现。减半亮后，任一近极值物面 $f$ 可换成 $f((1-\eta)z)c(\eta z)$，其中 c 为内球半径 $B/2$ 光滑径向概率密度的 Fourier 变换。频带按 Minkowski 和严格内缩，限幅不增。通过变量替换，作用于 f 的光学核导数在 $L^1$ 中趋原核，按 d 个坐标统一，故可选固定小 $\eta$，中心损失任意小且得一致快速衰减。
2. 以同一密度乘 $(v\cdot\xi)/\widehat K(\xi)$ 作正弦场，再整体缩小到半幅。其光学方向导数为正权余弦积分，中心值 $d_h>0$ 与方向无关。半径 $1/2$ 外导数模至多 $d_h-\Delta$，$\Delta>0$ 由严格点态比较、快速衰减和方向紧性得到。将其按 $\rho=\delta/8$ 混入前一场。若前一场损失 $\le\min(\rho\Delta/4,\delta D_*/8)$，则混合场中心 $d_0\ge(1-\delta/4)D_*$，半径 $1/2$ 外的导数模至多 $d_0-\rho\Delta/2$。
3. 令 $C_2=\sup_v\|\partial_v^2K\|_1$。把该场按 $r/(d_0+t C_2)\le1-3\delta/4$ 缩放并与其 $+tv$ 平移配对。导数至少 $r-2\epsilon C_2/d_0$，中心差模至多 $2\epsilon$。非中心格点 n 至 $n+tv$ 的全段满足 $|z|\ge|n|/2\ge1/2$，故两帧差模至多 $2\epsilon\tau_n$，其中 $\tau_n$ 具有第 1 节要求的统一间隔与衰减。
4. 用 (1) 的 J，给两个世界叠加 $E\pm J$，其中 $E(z)=-\int\tan(tv\cdot\xi/2)\cos(\xi\cdot z)d\mu$。$\cos u+\sin u\tan(u/2)=1$ 保证两帧差均为 $2J$。中心 J 为零，非中心占用余量，E 在原点的导数为零。反滤波后幅度至多 $\lambda(1+\tan(B/4))/\min\widehat K$，选 $\lambda$ 使其不超过 $3\delta/8$。因此物面和两帧预算同时合法，得到 $M_R(\epsilon)\ge r+\epsilon w V-C_{B,d,\delta}\epsilon$。

若只要求 $C_0\epsilon\le t$，R081 LOWER 的避零双团也可用。支撑上 $|v\cdot\xi|\ge B/4$，$\cot(tv\cdot\xi/2)$ 与 $\sin(tv\cdot\xi)$ 相乘为 $1+\cos(tv\cdot\xi)$，故光学扰动 $S\mp\epsilon c$ 正好使两帧差依次为 $\mp2\epsilon c$。其物面 TV 为 $O_{B,d}(\epsilon/t)$，中心导数 $r+O_B(t\epsilon)$。非中心 $|c(n)|$ 的统一间隔来自固定光滑团 Fourier 变换与相位余弦的乘积。取 $C_0$ 大、$\lambda$ 小可满足任意固定正的扰动 TV 预算。这一附加性质不从近饱和构造自动得到。
