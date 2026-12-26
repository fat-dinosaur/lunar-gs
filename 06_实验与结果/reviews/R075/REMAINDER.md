# 用一束斜线把下界余项控制到常数

[全带宽证明](ALL_B.md) 只用一条固定斜率时，以整个系数成本作为局部幅度，损失一个极慢增长的余项。下面改用斜率平均，得到对任意方向一致的

$$
\epsilon(\|v\|_1\log R-C_B)\ \le\ M_R
\ \le\ \epsilon(\|v\|_1\log R+C_B+2/t),\qquad \epsilon=q^R .
\tag{1}
$$

上界见 [DISK](DISK.md)。沿用 [ALL_B](ALL_B.md) 第 1 节的实对偶、$P_1,P_2$，但暂不限制目标值大小。记

$$
A=\sum |a_{nm}|,\qquad Z=q^{-R}\|v_1x+v_2y-P\|_{\mathcal B},\qquad
D_h=\sum |a_{nm}|\min(1,h(|n|+|m|)).
$$

目标是证明 $A+c_B Z\ge\|v\|_1\log R-C_B$，其中 $c_B$ 是第 1 节选定的固定正测度预算。

## 1　斜率平均产生与频率有关的余量

取 $\lambda\in[1,2]$ 均匀平均，角度参数与上页 Taylor 阶数无关。取小常数 $u_0$，令 $\phi(u)=(1-|u|/u_0)_+$，在整个实轴使用此函数。对 $0<h<u_0/2$ 定义

$$
\mathcal L_h(P)=
\int_1^2\frac2\pi\int_h^{u_0}
\big[P_1(\pi-u,\lambda u)+P_2(u,\pi-\lambda u)\big]\phi(u)\frac{du}{u}\,d\lambda.
$$

每对 $(n,m)$ 的两项精确相加为 $(-1)^{n+1}\sin((n+\sigma m\lambda)u)$，其中 $\sigma=(-1)^{m-n}$。对任意实频率 k，令
$T_h(k)=(2/\pi)\int_h^{u_0}\phi(u)\sin(ku)\,du/u$。有绝对常数 $c>0$ 使

$$
|T_h(k)|\le1-c\min(1,h|k|).
\tag{2}
$$

只证 k 非负。$T_0$ 从零单调增加到 1。直接微分得
$T_0'(k)=2(1-\cos(k u_0))/(\pi u_0 k^2)\ge0$，极限由标准的 $\int_0^\infty\sin x\,dx/x=\pi/2$ 得到，也可先加 $e^{-s x}$ 得反正切再令 s 降零。若 $kh\le\pi/2$，去掉的首段因 $\phi\ge1/2$、$\sin x\ge 2x/\pi$ 至少为 $2kh/\pi^2$，又至多 $(2/\pi)\int_0^{\pi/2}\sin x\,dx/x<1$。后者是与 k、h 无关的严格界，因此即使余项变负也符合 (2)。若 $kh>\pi/2$，递减权的 Dirichlet 界给 $|T_h(k)|\le4/(\pi kh)<8/\pi^2<1$。

沿 $\lambda$ 平均后，
$$
\int_1^2\min(1,h|n+\sigma m\lambda|)\,d\lambda
\ge c'\min(1,h(|n|+|m|))
$$
对绝对常数 $c'>0$ 成立。将 $(n,m)$ 按一范数归一，积分 $\int_1^2\min(1,|a+b\lambda|)\,d\lambda$ 在紧集 $|a|+|b|=1$ 上处处正，其最小值即够。故存在绝对常数 $c_*>0$ 使

$$
\mathcal L_h(P)\le A-c_*D_h.
\tag{3}
$$

单条斜线上两大频率可能相消。角度平均恰好使这种相消不能同时发生在一段角度上。

## 2　按局部幅度重算切片外推

固定 $1\le\lambda\le2$，$h\le u\le u_0$，$Rh^2\ge1$。对两条轨道统一记表中参数。

| 切片 $Q(x)$ | 目标 $v_j x$ | 评价位置 $\pi-s$ | 纵向可用带宽 b |
|---|---|---|---|
| $P_1(x,\lambda u)$ | $v_1 x$ | $s=u$ | $\sqrt{B^2-\lambda^2u^2}$ |
| $P_2(u,x)$ | $v_2 x$ | $s=\lambda u$ | $\sqrt{B^2-u^2}$ |

缩小 $u_0$，则 $u\le s\le2u$，$B-b=O_B(u^2)$，且 [ALL_B 的式 (4)](ALL_B.md) 以相同的 $a,d,D$ 对所有这些参数成立。关键的局部估计为

$$
|Q(\pi-z)|\le D_h(2u/h),\qquad z\text{ 实},\quad |z|\le 2u .
$$

第一行用 $|\sin(n(\pi-z))|\le\min(1,|n||z|)$，第二行换成 m，剩余余弦因子模至多一。

为明确余项控制，重列外推的两个输入。用相同的
$F(z)=(Q(\pi-z)-v_j P_*^b(\pi-z))\sin z\,e^{-(R+1)g_b(z)}$。
其固定复盘上界现在是 $C_B\epsilon(1+Z)$。在小实区间 $|z|\le\theta u$ 上，上界则为
$C_B u(1+(u/h)D_h)e^{-(R+1)\gamma_b+(R+1)d\theta^2u^2}$。取 $\theta$ 使 $d\theta^2<a/4$，取 $J=4/\theta$，对应外推到至多 $2u$。Taylor 阶 $K=\lceil\tau(R+1)u^2\rceil$，$\tau\log J<a/4$。再缩小 $u_0$ 使 $\tau\log(r_0/(2J u_0))>D+1$。Taylor 余项不超过 $C_B\epsilon(1+Z)(2u/r_0)^{K+1}$。将两界分别乘 $J^K e^{(R+1)g_b(s)}/\sin s$，由 $s\ge u$、$g_b(s)\le\gamma_b-au^2$ 和 $\gamma_b-\gamma\le Du^2$，两项分别被

$$
C_B(1+(u/h)D_h)e^{-a R u^2/2},
\qquad C_B(1+Z)e^{-R u^2}
$$

控制。普通截断尾项由 $Ru^2\ge1$ 也被同型指数控制。于是

$$
|Q(\pi-s)-v_j(\pi-s)|\le C_B[1+Z+(u/h)D_h]e^{-c'_B Ru^2}.
\tag{4}
$$

常数全都与 P、方向、$\lambda$ 及 h 无关。

## 3　利用同一份余量吸收误差

取 $h=K_0/\sqrt R$，其中 $K_0\ge1$ 为足够大的固定常数。对充分大的 R 有 $h<u_0/2$。把 (4) 代回 $\mathcal L_h$，以 $u/h$ 换元，积分误差至多

$$
C_B e^{-c''_BK_0^2}(1+Z+D_h).
$$

选 $K_0$ 使系数小于 $\min(c_*,c_B)/2$。而线性目标本身代入得

$$
\int_1^2\frac2\pi\int_h^{u_0}
[v_1(\pi-u)+v_2(\pi-\lambda u)]\phi(u)\frac{du}{u}\,d\lambda
=2\|v\|_1\log(1/h)+O_B(1)
=\|v\|_1\log R+O_B(1).
$$

由 (3) 得 $A+c_B Z\ge\|v\|_1\log R-O_B(1)$，取对偶下确界即证 (1)。有限多个较小的 R 可扩大常数覆盖。下界实际上对任意固定正的充分小测度预算成立，所需的加法常数允许依赖此预算。没有得出有限加法项的极限值。
