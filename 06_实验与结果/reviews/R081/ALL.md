# 全噪声、任意固定维数与亮度饱和

以下是 R082（`73c5a0f` 的 `FILTER.md`、`TAIL.md`、`BASE.md` 及 `f97865c` 的 `PAIR.md`）的高维延伸与独立核验。R082 用 d 表示对数因子，这里 d 专指空间维数，另记该因子为 D。核与谱球模型同 [LOWER](LOWER.md)，$0<t\le1/2$，$B\in(0,\pi)$、$d\ge1$ 固定。令
$$
\ell=\log_+(\epsilon/q^R),\quad a=\min(R,\ell),\quad
D=1+\log_+\frac R{1+a},\quad L=1+\frac aD,\quad
V=\log(1+R/L),\quad r=\frac{2\epsilon}t,\quad w=\|v\|_1 .
$$
$\epsilon=0$ 时取 $\ell=0$。记 $D_*(v)$ 为合法物面的中心光学方向导数绝对值上确界，不附加同像条件。则对所有参数
$$
\boxed{\min(D_*,r)\le M_R(\epsilon)\le
\min\{D_*,r+\epsilon w V+C_{B,d}(q^R+\epsilon)\}.}
\tag{1}
$$
给定 $0<\delta<1$，在 $r\le(1-\delta)D_*$ 内有
$$
\boxed{r+\epsilon w V-C_{B,d,\delta}\epsilon\le M_R(\epsilon)
\le r+\epsilon w V+C_{B,d}(\epsilon+q^R).}
\tag{2}
$$
不要求 $t\|v\|_1<1$。若 $r\ge D_*$，精确饱和。这里既未断言饱和最早发生的阈值，也未使 (2) 的常数对 $\delta\downarrow0$ 一致。

## 一　上界只替换线性奇部

在 [高维上界最后一节](UPPER.md) 的 $\partial_v D_{\rm field}/2$ 项（$D_{\rm field}=F-G$），将逐轴临界滤波器改为 R082 `FILTER.md` 式 (1) 的全预算滤波器。轴限制仍为有界带限一维函数，谱支撑由闭球投影得到。每轴的系数成本不超过 $V+C_B$，乘窗内差值 $2\epsilon$ 和前因子 $|v_j|/2$，得 $\epsilon w V+C_{B,d}\epsilon$。每轴真场的近似误差 $O_B(q^R+\epsilon)$，乘 $w\le\sqrt d$ 仍合要求。两个偶乘子独立地由 [虚平移估计](UPPER.md) 控制，不用更改其取样半径、精度或噪声预算。$W/2$ 的中心项保留 r。这给 (1) 右式。

## 二　高维下界所需的新拼接

**改进 [LOWER 式 (8)](LOWER.md)。** 使用趋零的格点占用 $\tau_n$ 替代该文的 $|c(n)|$，只须 $0\le\tau_n\le1-\delta'$（非中心）及 $\tau_n\le C(1+\|n\|_\infty)^{-2}$。原文选取主、次轴比例门槛、横频分布、M 与 $u_0$ 的过程不变。仍有
$$
I\le A-\eta D_h,\qquad D_h=\sum|a_n|\min(1,h\|n\|_\infty),\qquad
|Q(\pi-s)|\le(u/h)D_h\ \ (|s|\le u).
$$
这里 A 是带权成本。R082 原来在两条轨道相加后以 $k=n+(-1)^{n+m}m$ 衡量余量。高维中不直接把 k 改成坐标和，改由 [横频平均](LOWER.md) 获得每一条切片都能使用的 $D_h$。

逐条切片应用 R082 `TAIL.md` 第三节的传播法。对每组横坐标，$b=(B^2-M^2u^2\sum_{i\ne j}Y_i^2)^{1/2}$ 使 $0\le\gamma_b-\gamma\le C_{B,d}u^2$。选定 M 后该常数固定。比较多项式可取原文的普通临界截断或 R082 的零展宽微分器。实段的振幅界取 $C u(1+(u/h)D_h)$ 乘原指数，复盘界取 $C q^R(1+Z)e^\ell$。在 Taylor 阶数 $K'=\lceil\lambda(R+1)u^2\rceil$ 的余项保留 $(u/r_0)^{K'+1}$。乘回 $e^{(R+1)g_b(u)}/\sin u$ 并计入实段外推放大 $J^{K'}$ 后，第二项至多
$$
C(1+Z)\exp\{\ell+(R+1)u^2[C_{B,d}-\lambda\log(r_0/(Ju))]\}.
$$
先取 $\lambda$ 使第一项指数保留固定衰减，再缩小 $u_0$ 使中括号至多 $-(\lambda/2)\log(1/u)$，不依赖各次横频。得到
$$
|Q(\pi-u)-v_j(\pi-u)|\le
C[1+(u/h)D_h]e^{-cRu^2}+C(1+Z)e^{\ell-cRu^2\log(1/u)}.
$$
取 $Rh^2=K_0 L$。当 $\ell\ge R$ 或 $h>u_0/2$，V 由固定常数控制，下界只用零奇场。否则 $u_0<e^{-1}$，$\ell\le LD\le L(1+\log K_0+2\log(1/h))$。$K_0$ 充分大就有 $\ell\le(c/2)Rh^2\log(1/h)$。由 $u^2\log(1/u)$ 在所用区间递增，第二项降至 $C(1+Z)e^{-c'Ru^2}$。对横频取期望、d 轴求和、积分，放大 $K_0$ 使总误差至多 $1+\eta D_h/2+\lambda_0 Z/2$，其中 $\lambda_0>0$ 是固定测度预算，另有 d 倍已并入常数。于是
$$
A+\lambda_0 Z\ge w V-C_{B,d,\lambda_0,\tau}.
\tag{3}
$$
只作上述更改就可得到高维的加权奇场下界。$d=1$ 时不需要横频平均，直接用 R082。

## 三　亮度余量与统一性

(1) 左式由将任意近极值场关于半亮缩放 $\min(1,r/D_*)$，再取第二世界为其 $+tv$ 平移得到。各点差不超过 $t\min(D_*,r)$。注意 $D_*$ 控制整个实域，因每个平移后的物面同样合法。

R082 `PAIR.md` 第 2、3 节的局部化对任意固定 d 保持有效。复核所需条件如下。

- $\min_{\|\xi\|_2\le B}\widehat K(\xi)>0$。取沿 v 的单频 $B/2$，得 $D_*\ge (B/4)\min\widehat K$。$\|\partial_v^j K\|_1$ 对方向一致有界，$j=1,2$。
- 将减半亮后的近极值物面换成 $f((1-\eta)z)c(\eta z)$，其中 c 是内盘径向光滑概率密度的 Fourier 变换。谱半径至多 $(1-\eta)B+\eta B/2$，亮度不增。中心导数损失由伸缩后的核导数一范数连续性控制，Jacobian 为 $(1-\eta)^{-d}$，按坐标分开可对方向统一。固定 $\eta$ 后有空间快速衰减。
- 混入 $\delta/8$ 份严格峰值的场。以该内盘密度乘 $(v\cdot\xi)$ 再除以 $\widehat K$ 作正弦调制，中心导数为正常数，半径 $1/2$ 外有正间隔。对所有方向一致是由于单位球面紧和统一快速衰减。在近极值及伸缩损失充分小后，混合场的中心导数 $d_0\ge(1-\delta/4)D_*$，半径 $1/2$ 外的导数模除以 $d_0$ 可由 $\min(\rho_0,C(1+|z|)^{-2})$ 控制，$\rho_0<1$。
- 按 $r/(d_0+t C_2)$ 缩放，$C_2=\sup_v\|\partial_v^2K\|_1$。中心方向导数至少 $r-2\epsilon C_2/d_0$。两世界取这对平移场，中心差不超 $2\epsilon$，非中心格点的整段均在半径 $1/2$ 外且距原点至少 $|n|/2$，故可取统一的 $\tau_n=\min(\rho_0,C'(1+|n|)^{-2})$。缩放系数至多 $(1-\delta)/(1-\delta/4)\le1-3\delta/4$。余出的 $3\delta/8$ 是减半亮后的物面振幅预算，足够给 (3) 选固定 $\lambda_0$。此处局部化后的物面属于原有界类，不把所有近极值场都假设为固定总变差的谱测度。

两帧差的符号分别相反，再加上奇场在两帧相同的差 $2J$。这一逐点限制正是 (3) 使用的加权预算。两个中心方向导数相加得 (2)。

## 四　低端的量词

- 当 $\epsilon\ge q^R$ 且 $r\le(1-\delta)D_*$，(2) 除以 $\epsilon$ 后有统一的 $O_{B,d,\delta}(1)$。当 $\ell=R^\alpha$、$0<\alpha<1$ 时，$V=(1-\alpha)\log R+\log\log R+O_\alpha(1)$。若 $\ell=O(\log R)$，仍是 $V=\log R+O(1)$，此处常数允许依赖该 O 的系数。
- 若 $0<\epsilon<q^R$，(2) 上侧的 $q^R$ 余量不能直接除以 $\epsilon$ 并删去。在 $2q^R/t\le(1-\delta)D_*$ 时，用相同 t、v 下预算为 0 和 $q^R$ 的近极值对，取同号导数，再按比例 $\epsilon/q^R$ 混合。由 $M_R(0)\le C_{B,d}q^R$，得到 $[M_R(\epsilon)-M_R(0)]/\epsilon\ge wV+2/t-C_{B,d,\delta}$。这项证明需检查较大预算 $q^R$ 的余量条件。一般斜向尚未由此得到相反的统一增量界。
- 沿格轴，可将其他轴先用对应正归一的核平均再限制到中心轴，反向用常值延拓。因此极值与一维相同。R082 `PAIR.md` 式 (5) 用 [R076 的一维增量](../R076/INCREMENT.md) 与 (2) 拼接。只要 $t\sqrt R\ge c>0$ 且 $r\le(1-\delta)D_*$，对全部 $\epsilon>0$ 就有 $[M_R(\epsilon)-M_R(0)]/\epsilon=V+2/t+O_{B,\delta,c}(1)$。否则在保留亮度余量下，误差为 $O_{B,\delta}(1+1/(t\sqrt R))$。小预算分支用 $\epsilon\le c_B t\sqrt R q^R$，此时 $\ell\le\frac12\log R+O_B(1)$。大预算分支由 $q^R/\epsilon\le C_B/(t\sqrt R)$ 控制。有限个小 R 若原插值公式只按充分大 R 陈述，直接用同一反射插值的有限权界。插值引起的幅度至多 $C_{B,R}\epsilon/t$，小扰动时抽入抽出，大扰动时 $1/\epsilon\le C_{B,R}/t$，均可吸收。
- $\epsilon=0$ 时 (1)、(2) 仅给绝对界。此时下界 $c_{B,d}q^R$ 可沿 v 的最大分量嵌入 [R071 无噪奇相位](../R071/LOWER.md)，只损 $\|v\|_\infty\ge1/\sqrt d$。沿轴的同一构造也给所有预算这一无噪下界，不能由小噪声增量直接替代。

## 五　独立检查 R082 的一维构造

动笔时先由高维 Taylor 余量预见 $K\asymp\ell/\log(R/\ell)$ 的展宽，再获知 R082 已有相同尺度。核对后沿用其论证。写 $z=(1+\cos x)/2$，则展宽函数为 $\gamma-2\operatorname{arcosh}\sqrt{(1-z)/\sin^2(B/2)}$。求导为 $1/\sqrt{(1-z)(\cos^2(B/2)-z)}$，换回原文的 $2z$ 后恰为该文导数，无二倍差异。取 $\alpha$ 足够小使 $K\log(C_B R/K)\le\min(\gamma/2,1/2)a$，既保证带内高度不超 $q^R+\epsilon$，又使归一化后的负部指数小。由正项级数的次数均值控制半峰宽，Parseval 拆频后低频项是 $2\log(1/\sigma)$，$\sigma^2\asymp L/R$，故系数为 V 前的 1。闭带误差使用单调振幅对余弦积分的一次降阶，带外线性延拓加缩带极限合法。`BASE.md` 的单列插值无需除以 $\sin(t\xi)$，所以没有反射项仍可直接由总变差控制。以上未将单列恢复半径等同于双场极值。
