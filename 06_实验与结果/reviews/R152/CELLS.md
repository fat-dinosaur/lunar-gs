# 等质量格与中心尺度

[结论](README.md) · [线性扩展](UPPER.md) · [奇数组障碍](LOWER.md)

以下估计对每个固定 $T>0$ 一致。令
$$
\ell=\log\log R,\quad r=\ell^{-1/3},\quad L=\pi/2,\quad\kappa=1/L,\quad
0\le t\le\kappa\ell+T/r,\quad q=\kappa\ell-t,\quad Q=1/r+\max(q,0).
$$
取固定 $K>T+10$。上界取 $A=(1+1/\ell)R,\ \alpha=\kappa-Kr^2$，下界取 $A=R+1/2,\ \alpha=\kappa+Kr^2$。两者均记
$$
d=\frac{tA}{R\ell},\quad D=L\alpha,\quad u=\operatorname{artanh}(z/A),\qquad
z=A\tanh u,\quad |\Im u|<L .
$$
沿用 [R146 的割域和核](../R146/PRODUCT.md)。注意 $D\ell=\ell\mp LK/r$。本页的密度 m **已含** 因子 $\ell$。记局部长度为
$$
h(x)=(Q+\ell\tanh^2 x)^{-1},\qquad 1/(C\ell)\le h(x)\le 1/Q\le r.
$$
凡 $|v-x|\le C_0 r$ 都有 $h(v)\asymp_{C_0} h(x)$，因为 $\tanh$ 为 1-Lipschitz 且 $\ell r^2=1/r\le Q$。

## 一、把带符号密度修成正密度

先置
$$
m_0(x)=\frac{\ell}{\pi}(\alpha-d\operatorname{sech}^2x),\qquad
g_y(x)=-\log|\tanh((x+iy)/2)|.
$$
下界直接用 $m=m_0$。上界若 $\pi m_0(0)\ge Q/4$ 也直接用它。这些情况下 $m\asymp 1/h$。确实 $\pi m_0(0)=q\mp K/r+O(1)$，而增加量为 $\ell d\tanh^2x$。当 $d$ 很小时 $Q\asymp\ell$，其余情况 d 有正下界。

余下只可能是上界且 $|q|=O_T(1/r)$。这时 $d=\kappa+O_T(r^2)$。取足够大的固定 B，将 $|x|\le Br$ 内的密度替换成该段平均值
$$
m(x)=\frac{\ell}{\pi}\left(\alpha-d\frac{\tanh(Br)}{Br}\right),
$$
其余保留。因 $1-\tanh(Br)/(Br)=B^2r^2/3+O_B(r^4)$，该常数与 $1/r$ 同阶且为正，外侧的 $\ell d\tanh^2 x$ 足以支配中心可能的负值。因此总有 $m\asymp1/h$，并且 $\Delta=m-m_0$ 支撑在 $[-Br,Br]$、积分为零、模长 $O_T(1/r)$。

对 $|y|\le r$，$\int g_y(x-v)\Delta(v)\,dv=O_T(1)$ 一致成立。先取 $y=0$，若 $|x|\le2Br$ 则从核中减去 $\log(1/r)$，换元 $v=rs$，余下对数奇性在固定长度区间上一致可积。外部减去 $g_0(x)$，用 $|g_0'(w)|\le1/|w|$。从零移至 y 再用 $\|g_y-g_0\|_1=\pi |y|$。质量相等使这里没有 $\log(1/r)$ 损失。

由 [R146 式 (5)](../R146/PRODUCT.md) 的积分恒等式，在线性分解 $m_0=\ell(\alpha-d)/\pi+\ell d\tanh^2x/\pi$ 下即使 $\alpha<d$ 仍成立。故对 $0\le y\le r$，
$$
d\ell\Re\operatorname{sech}(x+iy)+\int g_y(x-v)m(v)\,dv
=D\ell-\ell\{\alpha y-d\Im\tanh(x+iy)\}+O_T(1).
\tag{1}
$$
对下界或未修补的上界无此余项，且恒等式在整个上半条带成立。因 $\Im\tanh(x+iy)=y\operatorname{sech}^2x+O(y^3)$ 一致成立，$0\le y\le h(x)$ 时花括号乘 $\ell$ 为 $O_T(1)$。直接用指数因子在窄带上的二阶变化 $O(\ell h(x)^2)$ 则不够。

## 二、质心布点与一致误差

令 $X$ 为 $v\mapsto\int_0^v m$ 的反函数。任取实平移参数 s，令
$$
I_j=[X(s+j),X(s+j+1)],\qquad
v_j=\int_{I_j} v m(v)\,dv=\int_{s+j}^{s+j+1}X(w)\,dw .
$$
每格质量一。上界若要某个 v 恰为质心，只需选 s 使 $v_0=v$，因为这个平均值连续严格递增，值域为整条实轴。下界取 $s=-1/2$，使 $v_0=0,\ v_{-j}=-v_j$。格长至多 $C/Q$。在一格内对任一 x 有 $|I_j|\asymp h(x)$，密度比有界，质心距两端至少固定比例的格长。因此 $v_{j+1}-v_j\asymp h(v_j)$。点数和质量在任意区间相差至多 2。

记
$$
J(u)=e^{-d\ell\operatorname{sech}u}\prod_j \pm\tanh((u-v_j)/2).
$$
各尾部取趋于一的符号，收敛、实性、简单零点和非割点边值同 [R146 第二节](../R146/PRODUCT.md)。对任意实 x，令 $h_0=h(x)$。有如下估计，常数不依赖 s。

1. 对 $0\le y<L$，$\sum_j g_y(x-v_j)\ge\int g_y(x-v)m(v)\,dv-O_T(1)$。若 $y\ge h_0$，还有反向界。
2. 当 $x=v_i$、$y=0$，删去自身后的和为 $\int g_0(x-v)m(v)\,dv-\log(1/h_0)+O_T(1)$。

证明时先取距 x 至多 $h_0$ 的近格。它们的长度均与 $h_0$ 同阶，数目有界。在 $0\le y\le h_0$ 时，每格的核积分为 $\log(1/h_0)+O(1)$，由缩放后密度有界及对数奇性可积得到。点值至少为这个数减常数。若 x 为质心，其他近格质心均距它至少常数乘 $h_0$，故删掉自身后有双向控制。若 $y\ge h_0$，核在每个近格上的振幅有界，由 $|g_y'|\le C/y$ 即得。

远格用质心使一次项精确消失。核对实变量的二阶导数不超过 $C/|x-v|^2$，可由 $g_y=-\Re\log\tanh((x+iy)/2)$ 微分得到。远格内距离最大值与最小值之比有界。确实，若最近距离小于 r 则格长 $O(h_0)$，否则用格长 $O(r)$。故总误差至多
$$
C\int_{|v-x|>h_0}\frac{h(v)}{|v-x|^2}\,dv=O(1).
$$
在距离至多 r 用 $h(v)\asymp h_0$，更远用 $h(v)\le r$。这证明了两项估计。

于是有
$$
|J(x+iy)|\le C_T e^{-D\ell}\quad(|y|\le h(x)),\qquad
|J'(v_i)|\asymp_T e^{-D\ell}/h(v_i).
\tag{2}
$$
第二式用了删点因子的导数模长 $1/2$。第一式也在 $|y|\le C_0 h(x)$ 成立，常数可依赖固定 $C_0$，由 (1) 的同一积分差证明把 r 换为 $C_0r$ 即可。

## 三、远离退化中心时的极限

仅在 $q r\to+\infty$ 使用本节。这时上下界都无需修补，$m=m_0$，$\sup h=o(r)$。在任一选中的质心 v，令 $\rho=1/m(v)\asymp h(v)$。对每个固定 M，
$$
\sup_{|x-v|\le M\rho}\left|\frac{m(x)}{m(v)}-1\right|=o(1)
$$
一致成立，因为 $\ell\rho^2/Q=O(\ell/Q^3)=o(1)$，而 $\sqrt{\ell}|\tanh v|/\sqrt{m(v)}=O(1)$。因此按比例 $\rho$ 放大后，各固定序号的相邻质心与 v 的有向距离趋于该相对序号，单位质量格也趋于等长格。

考察 $P(\zeta)=e^{D\ell}J(v+\rho\zeta)$。它在任一固定复圆盘上最终解析。由 (1) 和二节第一项，局部一致地
$$
|P(\zeta)|\le C_T \exp\{\pi|\Im\zeta|+o(1)\}.
$$
这里 $C_T$ 不依赖圆盘，因二节的点和下界对一切高度成立，(1) 无密度修补误差，而 $\ell\rho^3=o(1)$。由 (2) 得 $|P'(0)|\asymp1$。任取一列，由 Cauchy 估计和对角选列可得局部一致收敛的子列，极限为非零整函数，在全部整数处为零，增长不超过 $C_T e^{\pi|\Im\zeta|}$。除以 $\sin\pi\zeta$ 后在距整数至少 $1/4$ 的部分有界，圆盘内由最大模原理也有界。故由 Liouville 定理极限是非零常数乘 $\sin\pi\zeta$。特别地
$$
\frac{J(v+\rho\zeta)}{2J'(v)\tanh(\rho\zeta/2)}
\longrightarrow \operatorname{sinc}(\pi\zeta),\qquad
\operatorname{sinc}(s)=\sin s/s .
\tag{3}
$$
取零点可去值。所有子列的归一化极限一致，因此对任意选点 v 都局部一致成立，并且两边之差在 $|\zeta|\le M$ 上为 $o_M(1)|\zeta|$，由导数收敛和零点处相等即得。这个因子避免绝对行和中的对数放大。
