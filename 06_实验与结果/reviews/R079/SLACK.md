# 用同一份样本权和抵销两条轨道的外推损失

此推导在读完 [R075 全带宽证明](../R075/ALL_B.md) 后、查阅 94b7b7a 与 7149981 之前独立写出。沿用其全部记号，$0<B<\pi$ 固定，$q=\tan^2(B/4)$，$A=\sum|a_{nm}|$。轴反射后 $w=v_1+v_2=\|v\|_1$。将 R075 下界加强至
$$
\boxed{M_R(q^R)\ge q^R(w\log R-C_B).}
\tag{1}
$$
对方向、$0<t\le1/2$ 一致。并可将下界推广至所有 $\epsilon\ge q^R$，
$$
M_R(\epsilon)\ \ge\
\epsilon\left[w\log\left(1+\frac{R}{1+\log(\epsilon/q^R)}\right)-C_B\right].
\tag{2}
$$
这里只证明 (2) 的下侧，不宣称大噪声区有匹配加法余项。微小噪声 $0<\epsilon<q^R$ 也可使用 $\epsilon(w\log R-C_B)$。以下用 R075 的审定测度子类。将固定变差界记为 $\delta_B>0$，即光学正弦测度的总变差预算。

## 一　余切积分未用尽的成本

记 $\epsilon>0$，$z=\|v_1x+v_2y-P\|_{\mathcal B}/\epsilon$。对偶目标除以 $\epsilon$ 就是 $A+\delta_B z$。取 $u_0>0$ 足够小，$0<h\le u_0/2$，
$$
\phi(u)=(1-|u|/u_0)_+,\qquad
A_h(k)=\frac1\pi\int_h^{u_0}\phi(u)\sin(ku)\cot(u/2)\,du .
$$
存在绝对常数 $c_*>0$ 使
$$
1-|A_h(k)|\ \ge\ c_*\min(1,|k|h),\qquad k\in\mathbb Z .
\tag{3}
$$
只需考虑 $k>0$。由帐篷函数非负 Fourier 系数及其系数和为 1，有 $A_0(k)\in[0,1]$。当 $kh\le\pi/2$ 时，去掉的 $[0,h]$ 积分至少为 $c kh$，因为 $\phi\ge1/2$、$\cot(u/2)\ge 1/u$ 且 $\sin(ku)\ge2ku/\pi$。它至多为 $2\int_0^{\pi/2}(\sin s)/s\,ds\,/\,\pi<1$，故正负两侧都有所需间隙。当 $kh\ge\pi/2$ 时由递减权的 Dirichlet 界，$|A_h(k)|\le4/(\pi kh)\le8/\pi^2<1$。

令 $P_1,P_2$ 为原文两种奇偶投影。把两条待外推轨道先相加，固定横频 u 定义
$$
Q_u(x)=P_1(x,u)+P_2(u,x),\qquad
k_{nm}=n+(-1)^{n+m}m .
$$
单项对 $Q_u(\pi-s)$ 的贡献除去系数及符号 $(-1)^{n+1}$ 后为
$$
\sin(ns)\cos(m'u)+\cos(nu)\sin(m's),\quad m'=(-1)^{n+m}m.
$$
$s=u$ 时等于 $\sin(k_{nm}u)$。更重要的是，对所有 $|s|\le u$，其模不超过 $2\min(1,|k_{nm}|u)$。将 $m'$ 暂作实数，取 $m'=-n$ 时表达式为零，对 $m'$ 的导数模至多 $u+|s|$ 即证。因而以下两个估计同时成立，
$$
\begin{aligned}
S&=\sum |a_{nm}|(1-|A_h(k_{nm})|),\\
A&\ge S+\frac1\pi\int_h^{u_0}\phi(u)\cot(u/2)Q_u(\pi-u)\,du,\\
|Q_u(\pi-s)|&\le (2/c_*)(u/h)S
\quad(h\le u\le u_0,\ |s|\le u).
\end{aligned}
\tag{4}
$$
对角线上 $k_{nm}=0$ 时单项恒消，负指标也成立。**需要联合外推。** 对 $P_1$ 和 $P_2$ 逐项取绝对值后，靠近 $m'=-n$ 的消去会丢失。

## 二　把余量送回外推引理

写 $\ell=\log_+(\epsilon/q^R)$，$b=\sqrt{B^2-u^2}$，$\gamma=-\log q$。$Q_u$ 是 R 次以内的正弦多项式，$|Q_u(x)-wx|\le 2\epsilon z$ 对 $|x|\le b$ 成立。由 R075 第 2 节的比较多项式 $P_*^b$ 和 $g_b$，可取只依赖 B 的 $c,C$ 使
$$
|Q_u(\pi-u)-w(\pi-u)|
\le C[1+(u/h)S+(1+z)e^\ell]e^{-cRu^2},
\quad h\le u\le u_0,\ Ru^2\ge1 .
\tag{5}
$$
给出对原引理的完整常数替换。令 $N=R+1$，
$$
F(s)=[Q_u(\pi-s)-wP_*^b(\pi-s)]\sin s\,e^{-Ng_b(s)}.
$$
在 $|s|\le r_0$ 上，由复多项式外推得 $\|F\|_\infty\le Cq^R(1+z)e^\ell$。这里用的是 $[-b,b]$ 上的误差和 $\sin(nx)\sin x$ 的次数，未用任何全周期界。实区间 $|s|\le\theta u$ 上由 (4) 与 $\|P_*^b\|_\infty\le C$ 得
$$
|F(s)|\le Cu[1+(u/h)S]e^{-N\gamma_b+Nd\theta^2u^2}.
$$
如原文取 $a,d,D>0$ 使 $a s^2\le\gamma_b-g_b(s)\le d s^2$ 对小实 s 成立，$0\le\gamma_b-\gamma\le D u^2$。定 $J=2/\theta,\ d\theta^2<a/4$，选 $\lambda\log J<a/4$，再选择 $u_0$ 使 $\lambda\log(r_0/(J u_0))>D+1$。取 $K=\lceil\lambda Nu^2\rceil$ 阶 Taylor 多项式，$|s|\le u$ 上尾项至多 $Cq^R(1+z)e^\ell (u/r_0)^{K+1}$，实段外推到 u 放大至多 $J^K$。最后乘回 $e^{Ng_b(u)}/\sin u$。实段项剩 $C[1+(u/h)S]e^{-aNu^2/2}$，Taylor 尾项剩 $C(1+z)e^\ell e^{-Nu^2}$。额外一次 $u/r_0$ 正好抵销除以 $\sin u$。加回普通截断尾 $O_B(e^{-cRu^2}/(\sqrt R\,u))$ 即得 (5)。

## 三　吸收

选 $Rh^2=L_B(1+\ell)$，其中 $L_B$ 为足够大的固定常数。若 $h>u_0/2$，则式 (2) 对数项已被仅依赖 B 的常数控制。否则由 (4)、(5)，换元 $s=u/h\ge1$ 得
$$
\begin{aligned}
A&\ge S+2w\log(1/h)-C_B\\
&\quad-C_B\int_1^\infty[1+sS+(1+z)e^\ell]
  e^{-cL_B(1+\ell)s^2}\,\frac{ds}{s}.
\end{aligned}
$$
增大 $L_B$ 使积分连同外系数至多 $1+S/2+\delta_B z/2$，这是对全部 $\ell\ge0$ 的统一选择。于是 $A+\delta_B z\ge w\log(R/(1+\ell))-C_B$。此时 $R/(1+\ell)\ge4L_B/u_0^2$，将对数自变量加一只损常数。对任意 P 都成立，取下确界后即得 (1)、(2)。
