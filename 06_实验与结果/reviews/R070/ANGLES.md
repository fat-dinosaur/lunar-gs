# R070　朝特殊方向逼近时的差分类别

沿用[补充推导](UNIFORM.md)的第一个模型，二维，$a=tv,b=-tv$。令 $D_R$ 为同样允许的解释中 $|v\cdot D^c F(0)|$ 的上确界，$D^c$ 只指单位格中心差分。设
$$
v=(\cos\theta,\sin\theta),\qquad
\kappa(v)=|v_1v_2(v_1^2-v_2^2)|=\tfrac14|\sin4\theta|.
$$
则对所有单位 v，$0<t<1/2$，$\varepsilon\ge0$，
$$
D_R^{1/R}-
\max\left\{q,\ \kappa(v)^{1/R},\ \min(1,\varepsilon/t)^{1/R}\right\}
\longrightarrow0
$$
且一致收敛。强制同场也成立。带宽 B 固定。

**上界。** 取最近的坐标轴或对角线单位方向 w。夹角 $\Delta\in[0,\pi/8]$，故
$\|v-w\|_2\le\Delta\le\pi\kappa(v)/2$。
轴向的 $w\cdot D^cF$ 为一段的真实方向导数平均。正对角线时将四个端点配为 $-e_2\to e_1$ 与 $-e_1\to e_2$，两条平行线段的等权平均给出同一结论。其余符号靠反射。两个误差分别为
$$
|(v-w)\cdot D^cF(0)|\le \Delta/\sqrt2,\qquad
|(\partial_w-\partial_v)F(x)|\le L_0\Delta.
$$
其中 $L_0=1/(0.75\sqrt{2\pi})$。按[第一行的统一估计](UNIFORM.md)在 $[-1,1]^2$ 上控制 $\partial_v F(x)$，得
$$
D_R\le C_B\min\left(1,\kappa(v)+(R+1)q^R+R^2\varepsilon/t\right).
$$
这里控制的是原方向 v 的导数，未把两种位移换成沿 w 的位移。

**三个下界都可使用同一个场作两种解释。**

1. 原 [LOWER](../../../01_基础知识/bandlimited_upper/LOWER.md) 中的轴上正弦构造可用于所有 v，挑最大绝对坐标 j。它对中心差分投影给出的下界为
$|v_j|H(B)Q((1-1/N)L)^N/(320N^4)$，$N=R+2$。因 $|v_j|\ge1/\sqrt2$ 且 $Q((1-1/N)L)^N\ge 4^{-1/\cos(B/2)}q^N$，这给出 $c_B q^R/(R+2)^4$。构造本身与第二行同场真实导数的 $t^2$ 衰减相容。差分是线段上的平均，不能用一个点的导数替代。
2. 取 $s=B/2$，用分量横贯 v 的辐射 $1/2+(1/2)\sin(s(v_2x_1-v_1x_2))$。它给出了所有窗上的同像。去掉幅值和光学频响，投影绝对值为 $|v_1\sin(sv_2)-v_2\sin(sv_1)|$。写 $g(x)=\operatorname{sinc}(\sqrt{x})=\int_0^1\cos(y\sqrt x)\,dy$。当 $0\le x\le(\pi/2)^2$ 时，
$$
\frac{1}{3\pi}\le-g'(x)=\frac12\int_0^1y^2\operatorname{sinc}(y\sqrt x)\,dy\le\frac16 .
$$
用中值定理得到上述投影介于 $s^3\kappa(v)/(3\pi)$ 和 $s^3\kappa(v)/6$ 之间。乘回频响及幅值后仍有 $c_B\kappa(v)$ 的下界。此式避免仅用点态 Taylor 展开而失去逼近斜率的量词。
3. 对噪声，沿 v 用 [UNIFORM](UNIFORM.md) 最后一段的单频。投影为 $\alpha\sum_jv_j\sin(Bv_j)\ge \alpha\sin B$，因为 sinc 在 $[0,B]$ 正且递减。得到 $c_B\min(1,\varepsilon/t)$。

合并并取 R 次方根即证。因而无噪固定的非特殊方向根率为 1，轴线和对角线为 q。若与最近特殊方向的夹角为 $2^{-R}/8$，根率则为 $\max(q,1/2)$。文中 $\kappa$ 只描述方向，非张量条件数。附 [20 个方向逼近例](waves.json)。
