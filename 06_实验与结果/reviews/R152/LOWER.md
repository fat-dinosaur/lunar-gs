# 奇数据与全轴下界

[总览](README.md) · [质心格记号](CELLS.md) · [上界](UPPER.md)

取下界参数 $A=R+1/2,\ \alpha=\kappa+Kr^2$，$m=m_0=\ell(\alpha-d\operatorname{sech}^2 v)/\pi$，质量格关于零对称。令 $v_j$ 为实际质心，$x_j=A\tanh v_j$。记 $D_0=R/Q$，这里不以 $D_0$ 表示精确块长。以下所有常数允许依赖 T。

## 1. 同一份奇数组

在 $0<n\le R$ 上，当 $x_j\le n<x_{j+1}$ 时置 $a_n=(-1)^j$。令 $a_0=0$，负侧奇延拓，待插值数据为 $f_n=(-1)^n a_n$。取
$$
b_j=\lceil x_j\rceil-1/2\quad(j>0),\qquad b_{-j}=-b_j,\qquad b_0=1/2 .
$$
临时把 $a_0$ 改为 $-1$，跳点即为这些半整数。在后文用到的范围，块宽趋于无穷，零点取整不会合并相邻跳点。

任意整数段的 $a_n$ 部分和绝对值为 $O(D_0)$。为看清质心位置的影响，记 $X=(\int_0^\cdot m)^{-1}$。正半轴上 m 递增，故 X 递增且凹，$v_j=\int_{-1/2}^{1/2} X(j+s)ds$ 对 $j\ge1$ 仍递增且凹。再复合 $\tanh$，故 $x_{j+1}-x_j$ 在 $j\ge1$ 递减，各宽度均为 $O(D_0)$，首块也满足此界。对连续块长的交替和用首项控制。截取一段至多额外留下两段不完整的块，负侧同理。向整数取整的误差按块为 $O(1)$，而 $|x|\le R$ 只涉及 $O(1+\ell\log R)=o(D_0)$ 个块，因 $\operatorname{artanh}(R/A)=O(\log R)$。这也处理贴近端点时的空块。

设 G 为这份数据的基数和，
$$
C(z)=\frac{G(z)}{\sin\pi z}=\frac1\pi\sum_{n=-R}^R\frac{a_n}{z-n}.
$$
对 $\Im z\ne0$，分部求和用倒距离函数的总变差得
$$
|C(z)|\le C_1D_0/|\Im z|.
\tag{11}
$$
例如连续导数的绝对积分至多 $\pi/|\Im z|$。按绝对值直接累加在下面的内水平边会多付对数代价。

## 2. 把测试权集中到中心宽度 r

取
$$
W(u)=e^{-u^2}\operatorname{sinc}(u/r)^4,\qquad
p_j=W(v_j)/|J'(v_j)|,\qquad P=\sum_{|v_j|<U}p_j.
$$
取 $U\in[\ell-1,\ell]$ 为一格边界，故 $\pm U$ 距全部质心至少常数乘 $1/\ell$。这些权非负，由 [式 (2)](CELLS.md) 得
$$
P\asymp r e^{D\ell},\quad p_0/P=O(1/(Qr)),\quad
\frac1P\sum_{|v_j|<U}p_j(1+|v_j|/r)^2=O(1).
\tag{12}
$$
确实，$1/|J'(v_j)|\asymp e^{D\ell}|I_j|$。格长至多 $C/Q\le Cr$。用 $(1+|v|/r)^{-4}$ 控制实轴 W，按每格积分比较可得上界。若 $Qr$ 大于足够大的常数，$[-r/2,r/2]$ 内完整格的总长度至少常数乘 r，此段 W 有正下界。否则仅中心一格就有足够权重。

任取实插值 g，只需考虑 $\|g\|\le2\log R$。设 $V=(g-G)/\sin\pi z$。由 [R146 的增长与半整数矩形估计](../R146/POSITIVE.md)，V 在割域解析，$|\Re z|\le A$ 时 $|V|\le C_2\log R$，在 $|\Im z|\ge1$ 时
$$
|g(z)/\sin\pi z|\le C_3\exp(\ell-\delta|\Im z|).
$$
沿 $|\Re u|\le U,\ |\Im u|\le L-1/\ell$ 积分
$$
\frac{W(u)}{J(u)}V(A\tanh u).
$$

**竖边。** 用 [R146 的截平估计](../R146/PRODUCT.md) 或直接计数，$|1/J|\le e^{O(\ell)}$。因为在距所有质心至少常数乘 $1/\ell$ 的实部，截平 $g_0$ 至高度 $\log\ell+O(1)$ 后点和与积分之差 $O(\log\ell)$，$g_y\le g_0$。当 $|y|\le\pi/4$ 时 $|\Re z|\le A$，更高处 $|\Im z|\gtrsim A e^{-2\ell}/\ell>1$。故 W 中 $e^{-U^2+O(1/r)}$ 使竖边可忽略。

**外水平边。** 分开处理 $g/\sin$ 和 C。在 $|y|=L-1/\ell$，点数误差有界及 $\int g_y=\pi/\ell$ 给 $\sum_jg_y(x-v_j)=O(1)$。又
$\Re\operatorname{sech}u-|\Im\tanh u|=\cos y/(\cosh x+|\sin y|)=O(1/\ell)$。
故 $g/\sin$ 部分的积分至多
$$
C_4\exp(\ell+4L/r)=o(P),
$$
因为 $D\ell=\ell+LK/r$ 且 $K>4$。实轴上使用的尖权在外边有明确成本，不能把这个 K 直接取成零。

**内水平边。** 只把 C 项移到同侧 $|y|=r$。中间无极点，短竖边同样可略。沿新边 $|\Im z|\gtrsim Ar/\cosh^2 x$，由 (11) 得 $|C|\le C_5\cosh^2 x/(Qr)$。因 $r\ge h(x)$，质心和的双向界及 [式 (1)](CELLS.md) 给
$$
|1/J(x+ir)|\le C_6\exp\{D\ell-\ell(\alpha r-d\tan r)\}
\le C_7 e^{D\ell-qr}.
$$
这里 $\ell d(\tan r-r)=O(1)$，且 $(\alpha-d)\ell r=qr+K+o(1)$。另一侧相同。$|W(x+ir)|\le C_8 e^{-x^2}(1+|x|/r)^{-4}$，故总内边积分为 $O(P e^{-qr}/(Qr))$。这在整个参数区为 $O_T(P)$，在 $qr\to+\infty$ 时为 $o(P)$。

J 的实根简单且导数符号交替。用留数定理得到
$$
\frac1P\sum_{|v_j|<U}p_j(-1)^j V(b_j)
= O_T\big(e^{-qr}/(Qr)\big)+o(1).
\tag{13}
$$
原留数先给出 $V(x_j)$。到 $b_j$ 的移动至多一，最近割点距离至少常数乘 $R e^{-2\ell}$。用半径为该量小比例的圆作 Cauchy 估计，移动误差 $O(e^{3\ell}/R)=o(1)$。

## 3. 评价加权的基数峰

记 $H_j=(-1)^{j+1} C(b_j)$，先临时恢复 $a_0=-1$。两侧紧邻的块均贡献正项，各至少有常数乘
$$
L_j=A\operatorname{sech}^2 v_j\,h(v_j)
$$
个样本。相邻质心间距可比于 $h(v_j)$，故此估计在 $|v_j|<U$ 一致，因最小的 $L_j\gtrsim R e^{-2\ell}/\ell$ 仍趋于无穷，邻块也在窗内。每侧至这个长度的半整数调和和是 $\log L_j+O(1)$，其后至常数乘 $D_0$ 的最坏损失至多 $\log^+(D_0/L_j)+O(1)$。更远处用部分和 $O(D_0)$ 分部求和只花 $O(1)$。把原点恢复成零至多再损失 $O(1)$。因 $D_0/L_j\le C\cosh^2 v_j(1+|v_j/r|^2)$，有
$$
H_j\ge\kappa\log D_0-C_9(1+|v_j|+\log(1+|v_j|/r)).
\tag{14}
$$
用 (12)、(13) 得
$$
\|g\|\ge \frac1P\sum_{|v_j|<U}
 p_j(-1)^{j+1}\frac{g(b_j)}{\sin\pi b_j}
\ge \kappa\log(R/Q)-O_T(1).
\tag{15}
$$
该下界对实奇数据成立，无须 g 为奇函数或依赖于线性规则。

## 4. 从较小缺口一侧取得常数

若 $qr\to+\infty$，固定 B 大于一，先取 $|v_j|\le Br$。在此段及固定个相邻格上，$m(v)=(q/\pi)(1+o_B(1))$，因 $\ell r^2=1/r=o(q)$。各相邻质心间距为 $(\pi/q)(1+o_B(1))$，故对固定正整数 M 及 $1\le i\le M$，
$$
|b_{j\pm i}-b_j|=i D_*(1+o_{B,M}(1)),\qquad D_*=\pi R/q .
$$
暂将 $a_0=-1$。每侧前 M 个交替块对 $\pi H_j$ 的贡献为
$$
\log D_*+\gamma+2\log2+
\sum_{i=1}^{M-1}(-1)^i\log\frac{i+1}{i}+o_{B,M}(1),
$$
由 $\sum_{k=0}^{N-1}(k+1/2)^{-1}=\log N+\gamma+2\log2+O(1/N)$ 得到。其余由部分和给出 $O(1/M)$。先令 R 再令 M 趋于无穷，Wallis 乘积把最后的对数和化为 $\log(2/\pi)$。恢复 $a_0=0$ 时，$j=0$ 的有界损失乘 $p_0/P=o(1)$，其余为 $O(1/D_*)$。

在 $|v_j|>Br$ 用 (14) 控制相对目标的损失，因 $\log D_*-\log D_0=O(1)$，由 (12) 加权后损失至多 $O(1/B)$。令 B 趋于无穷，(13) 的误差也趋零，得到
$$
\|g\|\ge\kappa\{\log(R/q)+\gamma+\log8\}-o(1).
\tag{16}
$$
这是对同一份随参数变化的奇数据所作的估计，没有把正半窗单独截出。
