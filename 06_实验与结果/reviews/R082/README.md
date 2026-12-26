# R082 · 任意噪声下中心导数恢复的次对数修正

[预登记](PLAN.md) 96efa40 · [微分器](FILTER.md) · [外推下界](TAIL.md) · [无噪基线](BASE.md) · [双帧与饱和](PAIR.md)

**结论。** 在一维固定严格过采样的限幅类中，任意逐点噪声预算下，最小最大误差增量除以噪声幅值可以确定到加法常数。相对原来的同阶式，多出一个可能无界的次对数项。二维闭盘的可换场正反位移问题，在离亮度饱和有固定余量时，也能同时加入这个方向项和小位移项。下述为待独立审查的解析推导，不作首创性认定。

## 一　主文可用的一维陈述

固定 $0<B<\pi$，频率单位为弧度每格。实函数 g 在全实轴上 $|g|\le1$，分布谱在闭区间 $[-B,B]$，取连续代表。在整数 $-R,\dots,R$ 测量 g，$R\ge1$ 为整数，每个读数的任意确定性误差模至多 $\epsilon$。记 $D_R(\epsilon)$ 为估计 $g'(0)$ 的全局最小最大绝对误差，单位为幅值每格。设
$$
q=\tan^2(B/4),\qquad \ell=\log_+(\epsilon/q^R),\qquad
W=\log\!\left(1+\frac R{1+\ell}\right),\qquad
\Phi=W+\log(1+\min\{\ell,W\}).
$$
自然对数，$\log_+x=\max(0,\log x)$，约定 $\log_+0=0$。对全部 $\epsilon>0$ 一致有
$$
\boxed{\displaystyle
\frac{D_R(\epsilon)-D_R(0)}{\epsilon}
=\Phi+O_B(1).}
\tag{A}
$$
其中 $D_R(0)\asymp_B q^R$ 的旧结论见[文献复核第 4 节](../../../03_参考文献/有噪局部恢复/独立复核.md)。本式只需其上侧。这里 W 比 [R071](../R071/README.md) 的 H 少常数 1。仅将原同阶界换成 $\epsilon W$ 加 $O_B(\epsilon)$ 会漏掉第二项。

**为何针对所有算法。** 对任一共同观测，两个可行函数之差的一半仍属单位球，窗内模至多 $\epsilon$。故两导数之差的一半至多是零读数下最大可行导数模。对给定读数取导数可行区间两端的中点，即给出这个全局上界。反过来，零读数下可行的任一函数及其相反数迫使任意算法的最坏误差至少为该值。因此 $D_R$ 精确等于 [BASE](BASE.md) 使用的零样本约束半径。标量最优恢复对偶本身已有先例，见下文。

**近临界的额外常数。** 对 $0<\epsilon\le c_B\sqrt R q^R$，同一函数球还有
$$
\frac{D_R(\epsilon)-D_R(0)}{\epsilon}
=\log R+\gamma_E-\log\cos(B/2)+O_B(R^{-1/2}).
\tag{B}
$$
$\gamma_E$ 为 Euler 常数。此式直接沿用 R073 的权和、R076 的插值思路，作用对象换成一维有界函数单位球。未算出 $D_R(0)/q^R$ 的极限。

## 二　哪些噪声区间能看到差别

下表给出式 (A) 左侧，省略加法 $O(1)$，其常数允许依赖 B 以及表中的固定指数或比例。R 充分大。

| 噪声预算 $\epsilon$ | 归一误差增量 |
|---|---|
| $0<\epsilon\le q^R R^s$，$s>0$ 固定 | $\log R$ |
| $q^R\exp((\log R)^s)$，$s>1$ 固定 | $\log R-(s-1)\log\log R$ |
| $q^R\exp(R^\beta)$，$0<\beta<1$ 固定 | $(1-\beta)\log R+\log\log R$ |
| $q^R\exp(R/\log R)$ | $\log\log R+\log\log\log R$ |
| $\rho^R$，$q<\rho<1$ 固定 | 仅给有界性 |

当 $\Phi$ 有界时，(A) 不能分辨有界区内部的精确常数，若 $\epsilon\ge1$ 甚至所有真实读数均可用零读数覆盖。若 $\Phi$ 发散，(A) 才比原来的同阶比较更有区分力。特别在第三、四行，扣除 W 后余项仍发散。

## 三　闭合尺度的两个方向

证明中使用与 $\Phi$ 差绝对常数的
$$
a=\min(R,\ell),\quad d=1+\log_+\!\frac R{1+a},\quad
L=1+a/d,\qquad V=\log(1+R/L).
$$
若 $\ell\ge R$，V、$\Phi$ 都有界。否则令 $x=R/(1+\ell)\ge1/2$，有
$$
R/L=x\frac{d(1+\ell)}{d+\ell},\qquad
\tfrac12\min(d,1+\ell)\le\frac{d(1+\ell)}{d+\ell}\le\min(d,1+\ell).
$$
又 $d\asymp1+\log(1+x)$，故 $V=\Phi+O(1)$。

1. [上界](FILTER.md) 采用[组内已有的带外展宽构造](../../../03_参考文献/有噪局部恢复/独立复核.md)，把额外次数改为 $K=\lfloor\alpha_B a/d\rfloor$。带内指数损失只需付 $K\log(C_B R/K)$，由此可得到带外宽度 $\sigma\asymp_B\sqrt{L/R}$。归一多项式的负部指数小，故每个低频系数绝对值至多 $1+o(1/\log R)$。转回微分权后绝对和至多 $2\log(1/\sigma)+O_B(1)=V+O_B(1)$。连同闭谱卷积估计得到 $D_R(\epsilon)\le\epsilon V+O_B(q^R+\epsilon)$。
2. [下界](TAIL.md) 沿用 [R079 联合切片](../R079/SLACK.md) 和 [R075 复盘外推](../R075/ALL_B.md)，保留 Taylor 余项随端点距离 u 的完整指数 $\ell-c_B Ru^2\log(1/u)$。这一步使带外锯齿能被强制维持到 $u\asymp_B\sqrt{L/R}$。用格点成本中尚未用尽的部分吸收外推误差，得 $D_R(\epsilon)\ge\epsilon(V-C_B)$。没有要求一般输入谱是有限测度。
3. [扣除基线](BASE.md) 处理 $\epsilon<q^R$，用小幅插值场插入与抽离任意奇样本，改变无噪最优值的代价至多 $C_B\epsilon/\sqrt R$。这一步避免把上界中 $q^R$ 除以任意微小的 $\epsilon$。合并即得 (A)、(B)。

## 四　两帧推广

沿用 [R071 光学模型](../R071/README.md)，物面在 $[0,1]$，闭谱球半径 B，经过标准差 $3/4$ 格的高斯及轴对齐单位方箱。维度为 1 或 2，两世界可选择不同物面，位移分别为 $+tv,-tv$，$|v|_2=1,\ 0<t\le1/2$。$M_R(\epsilon)$ 为能在整数方窗产生同一对读数时第一世界中心光学方向导数绝对值的上确界，每个世界、每帧、每个样本各有 $\epsilon$ 的误差预算。令 $D_*(v)$ 为无观测约束的最大光学方向导数模，按上确界理解。记 $r=2\epsilon/t$。

[双帧证明](PAIR.md) 对全部参数给出
$$
\min(D_*,r)\le M_R(\epsilon)
\le\min\{D_*,\,r+\epsilon\|v\|_1\Phi+C_B(q^R+\epsilon)\}.
\tag{C}
$$
$r\ge D_*$ 时恰等于 $D_*$。对任意固定 $0<\delta<1$，当 $r\le(1-\delta)D_*$ 时，
$$
\boxed{M_R(\epsilon)=r+\epsilon\|v\|_1\Phi+O_{B,\delta}(q^R+\epsilon).}
\tag{D}
$$
一维及格轴若还满足 $t\sqrt R\ge c>0$，则 $\epsilon>0$ 时可以细化为
$$
[M_R(\epsilon)-M_R(0)]/\epsilon=2/t+\Phi+O_{B,\delta,c}(1).
\tag{E}
$$
主要新步骤是对接近无观测极值的物面先压缩带宽并局部化，再混入原点方向导数有严格峰值的光滑场。如此保留了非中心格点上的噪声余量，可与最优方向项共用预算。饱和附近若 $r/D_*\uparrow1$，只有 (C) 无需固定间隔。一般斜向且 $\epsilon\ll q^R$ 的精确基线增量上侧也未闭合。这里的导数上限并非给定纹理、固定估计器或实际高程的误差。

## 五　出处、复核与有限诊断

[有噪局部恢复文献记录](../../../03_参考文献/有噪局部恢复/README.md) 已列 Ettehad–Foucart 的标量恢复对偶、Chen 的微分 Shannon 核反例、局部过采样点值及 Fourier extension 的相关结果。此次未重新查阅外文资料，仅根据组内记录区分量词。R071 和文献复核已有可变预算同阶律，R073、R076 已有一维双帧小噪声加法常数。此处供复核的差别在于任意噪声的次对数项、微分器绝对权的加法精度、闭盘斜向与亮度饱和的联立处理。所列旧材料只作既有推导依赖，不支持文献优先权判断。

[check.py](check.py) 在已有 mpmath 中用 145 位工作精度进行 [45 组人工核账](check.json)，取 $B/\pi=1/4,1/2,7/8$，$R=16,32,64$，$\ell=0,\log R,\sqrt R,R/\log R,R$。为使短窗也能检验正的展宽次数，在 $0\le K\le R/4$ 中选使 $\log(U/q^R)\le\min(1,\gamma)\ell/2$ 的最大 K。由 FILTER 第一节它至少等于证明中的保守选择，后续上界只需该成本条件及宽度下界。给出了 0 至 6 间的次数，部分小窗仍为零。

脚本用两组逆平方根系数卷积得到 $F'$，再递推 $e^{nF}$。用 $R+1$ 个中点计算偶多项式 Fourier 系数，乘单个余弦后的次数至多 $2R$，求积在精确算术中精确。独立在带内、带宽端点和带外检查 $p'=1-H$。最大同式残差低于 $7\cdot10^{-143}$，通过预设 $10^{-15}$。scaled_residual_on_probes 为所测带内点的原函数误差乘 $n\sigma/U$，不是整个频段的一致上界。abs_cost_minus_V 为权重绝对和减 V。这些数值均非最优半径，也不代替渐近证明。

~~~powershell
$d='06_实验与结果/reviews/R082'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$d/check.py"
if ($LASTEXITCODE -ne 0) { throw 'R082 diagnostics failed' }
~~~
