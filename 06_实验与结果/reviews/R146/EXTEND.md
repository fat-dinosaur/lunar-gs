# 从割平面核回到精确插值

[问题](README.md) · [乘积](PRODUCT.md)

本页给两个上界共用的步骤。$B=\pi-\delta$，$\delta=t/R=o(1)$。输入为实数组 $f_n$，$|n|\le R$，$|f_n|\le1$。置 $a_n=(-1)^nf_n$，$G(x)=\sum f_n\,\operatorname{sinc}(\pi(x-n))$，本目录 $\operatorname{sinc}(s)=\sin s/s$。固定 $\epsilon>0$，$A=(1+\epsilon)R$。

给每个 n 一个在割域 $u=\operatorname{artanh}(z/A)$ 内解析的 $H_n(z)$，在 $(-A,A)$ 实值，$H_n(n)=1$。要求有窗外两岸边值（割点本身无须指定），且
$$
|H_n(z)|\le K e^{-\delta|\Im z|},\qquad 1\le K=o(\log R).
\tag{9}
$$
下文的乘积即使删去单个零因子仍满足所需边界存在性。则存在统一实线性精确扩展 E，满足

- 输出属于闭带 $[-B,B]$，全轴范数 $O(\log R)$。
- 在 $|x|\le (1+\epsilon/2)R$ 上一致地有
  $$
  Ef(x)=\sum_{|n|\le R} f_n\,\operatorname{sinc}(\pi(x-n))H_n(x)+o(1).
  \tag{10}
  $$
- 在其余实轴上 $Ef=o(\log R)$。

**证明。** 取
$$
Q(z)=\frac1\pi\sum_{|n|\le R}a_n\frac{1-H_n(z)}{z-n}.
$$
各处极点可去。对 $|\Re z|\le (1+3\epsilon/4)R$，从 n 到 z 的线段各点可用半径 $\epsilon R/8$ 的圆，故 $H_n$ 的一、二阶导数分别为 $O_\epsilon(K/R)$、$O_\epsilon(K/R^2)$。用线段积分得 $Q=O_\epsilon(K)$、$Q'=O_\epsilon(K/R)$。对其余实部直接用分母得到同一 Q 界。

取实偶 Schwartz 核 $\psi$，其光滑变换支撑在 $[-1,1]$ 并在 $[-1/2,1/2]$ 等于一。记 $Q_-$ 为下侧边值，令
$$
W=\Im\{ e^{i\pi x}(\psi*Q_-)(x)\},\qquad E_0 f=G-W.
$$
使用平顶截止是为了在整个缺口上精确消去原始频谱。按 $\widehat f(\xi)=\int f(x)e^{-ix\xi}dx$，
$$
Q_-= \sum_n\frac{a_n}{\pi(x-n-i0)}
-\left(\sum_n\frac{a_n H_n(z)}{\pi(z-n)}\right)_{\!-}.
$$
第一项的变换为 $2i\,{\bf1}_{\xi<0}\sum a_n e^{-in\xi}$，由 $1/(x-i\eta)=i\int_{-\infty}^0 e^{i\xi x+\eta\xi}d\xi$ 直接得到。第二项的变换支撑在 $\xi\le-\delta$。事实上对紧支在 $(-\delta,\infty)$ 的光滑测试，移到下方高度 $-Y$ 时，测试变换的一范数至多 $C(1+Y)^2 e^{(\delta-\eta_0)Y}$，其中 $\eta_0>0$ 由支撑距离给定。另一因子由 (9) 有 $O_R(e^{-\delta Y}/Y)$ 界。先从固定负高度移线，再让起始高度趋零，边值存在也由第一项和有界 Q 的差保证。

故正频端 $\xi>\pi-\delta$ 上 W 的变换与 G 的 $\mathbf1_{|\xi|<\pi}\sum f_n e^{-in\xi}$ 完全一致，调制把 $a_n$ 变回 $f_n$，取虚部除掉 $2i$。反射谱在负端，结论对称。这里对开集取分布相等，包含 $\xi=\pm\pi$ 的邻域，未把截断端点当作可以忽略的原子。故 $E_0 f$ 已在目标闭带。

内段距离导数估计的边界有 $\epsilon R/4$，所以 $\psi*Q_-=Q+O_\epsilon(K/R)=Q+o(1)$，给出 (10)。窗外所需区间内 $G=O_\epsilon(1)$ 且 $W=O_\epsilon(K)$。在各样点，卷积的近段全为实数，因而 $|W(n)|=O_{\epsilon,j}(KR^{-j})$ 对任意固定 j 成立。若 T 表示取样，则 $\|TE_0-I\|=O_\epsilon(KR^{-2})$。取 $E=E_0(TE_0)^{-1}$，由 Neumann 级数和 $\|E_0\|=O(\log R)$ 知改动在全轴为 $o(1)$，并精确插值。此步骤不借助带宽更大的补样项。
