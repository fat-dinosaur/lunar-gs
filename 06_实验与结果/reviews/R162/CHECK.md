# R162 · 两翼离散化和上下界逐项核算

基线 `ddeb1ee`，沿用 [R156 的变量](../R156/SCALE.md)。令 $h=a/X,\ w_c=a/\sqrt X,\ h_e=a X^{-2/3}$，$X=\ell a^3$。以下 $a\to0,\ X\to\infty$。两侧预算不同，[参数复推](SCALE.md)已核实 $X/X_0\to1$ 及 $e^{\ell\Lambda}X^{-\nu}\asymp\mathcal E_p$。

## 一、[MESH 第 5–83 行](../R156/MESH.md)

**格长与首格。** $v=\beta+y,\ 0\le y\le1$ 时，$\tanh v-a\asymp y$，$\tanh v+a\asymp a+y$。因此累计质量在 $y\le a$ 时可比于 $\ell a^{3/2}y^{3/2}$，在 $a\le y\le1$ 时可比于 $\ell y^3$。设 $V$ 为正翼累计质量的反函数。首格直接取 $V(1)-\beta$，其余由 $\int_{i-1}^i 1/m(V(s))\,ds$ 得
$$
 w_i\asymp
 \begin{cases}
 h_e i^{-1/3},& i\le X,\\
 r i^{-2/3},& X<i\le\ell,\\
 \ell^{-1},&i>\ell .
 \end{cases}
$$
两个接合点的相邻表达式同阶，无需分界恰在整数。密度单增，$\sup_{I_i}m\lesssim1/w_i$。例如从任一端取长度 $w_i/(2C)$，其中 $C$ 为上界常数，这段质量至多一半，故质心距该端至少 $w_i/(4C)$。移动量远小于 $\min w_i$。

**式 (7)。** $x$ 在当前格内，该格积分为 $\log(1/w_i)+O(1)$，相邻格即使共端点也可由缩放和密度上界取得相同精度。外翼第一格在 $x$ 距端点不超过其宽度时亦如此，距离更大时用核振幅。其余格中实核二阶导数绝对值至多 $C/\operatorname{dist}(x,I_j)^2$，且未移动质心消去一次项。相对于第 $i$ 格，
$$
 \sum_{j\le i-2}\frac{w_j^2}{\operatorname{dist}(x,I_j)^2}
 \lesssim\sum_{j\le i/2,\ j\le i-2}\frac{(i/j)^{4/3}}{(i-j-1)^2}
        +\sum_{i/2<j\le i-2}\frac{C}{(i-j-1)^2}=O(1).
$$
第一和为 $O(i^{-2/3})$（小 $i$ 单列）。向外格、另一翼均按倒平方和控制。移动后不再有精确质心，先做以上估计，再对 $O(\ell^2)$ 个移动点用核斜率 $O(\ell)$，总损失 $O(\ell^3e^{4\ell}/R)=o(1)$。本格只在删掉该因子后取双侧界。缺口闭区间无节点，近首格的比较包括 $x=\pm\beta$。因此 $Q_i$ 在 $I_i$ 上模可比于 $e^{-D\ell}/w_i$，$Q_i(v_i)=2J'(v_i)$ 取可去值，未删的 $J$ 在缺口内模可比于 $e^{-D\ell-E(x)}$。全实轴只需上界。

**式 (8) 的端点。** 首格满足 $w_1^{3/2}\asymp1/(\ell a^{3/2})$。在端点两侧 $O(w_1)$ 邻域，把 $m$ 向缺口内延为零。由平方根的 $1/2$ 阶连续性得
$$
 |m(x+z)-m(x)|\lesssim \ell a^{3/2}|z|^{1/2}
 \asymp w_1^{-3/2}|z|^{1/2}.
$$
其余格由相邻尺度和对数导数界得 $O(|z|/w_i^2)$。删本格后无其他节点进入固定小倍格宽，局部主值用奇性消掉 $m(x)$，最坏积分是 $Cw_i^{-3/2}\int_0^{c w_i}z^{-1/2}dz=O(1/w_i)$。远段导核变差及端值为 $O(1/w_i)$，与区间计数差配对即可。伸入缺口的首格附近 $|E'|\lesssim\ell a^{3/2}\sqrt{w_1}\asymp1/w_1$。更深处用 $|E'|\lesssim1/h$。未删首节点离端点至少 $c w_1$。这给式 (8)，也允许上界中的近点跨越 $\beta$。

**式 (9) 对照。** 单位质量格内的线性插值在位置 $\theta$ 相对均值的偏差为 $(\theta-1/2)(f(j+1)-f(j))$。凸函数的余项绝对值按每格导数变差控制，自 $j=1$ 开始求和至多 $C|f'(1)|=O(1)$。第零格用 $V(s)-\beta\asymp h_e s^{2/3}$ 单独处理，固定 $0<\theta<1$ 时偏差有界。两翼的首项之差给 $(1/2-\theta)\log(a/h_e)+O_\theta(1)$，即文中的 $2/3$ 系数。$\theta\to0$ 时无统一常数，$\theta=0$ 在端点会产生真零点，不能纳入该式。

## 二、[UPPER 第 5–110 行](../R156/UPPER.md)

**第 5–38 行。** 样点在格公共端点时预先选对称归属，恰在 $\pm\beta$ 时用缺口列，翼质心处用可去值。删翼因子后余因子在开条带内模至多 1，乘指数因子后按 $\Re\operatorname{sech}u\ge|\Im\tanh u|$ 得 (10)。上界的 $A>R$，整数 $\pm R$ 仍为内点。$K_0=e^{F\ell}$ 是粗界，在半径 $R/(8\ell)$ 圆盘取一二阶导数再沿 $n$ 到 $z$ 的线段积分，除以 $z-n$ 后逐列至多 $O(K_0\ell/R)$，对导数至多 $O(K_0\ell^2/R^2)$。域外段另用分母。特别地
$$
 \log(e^{D\ell}/e^\ell)=\nu\log X_0-K/a_0-\ell\Lambda,\qquad
 \log\ell=\log X+3\log(1/a).
$$
$X$ 支配 $\log X$，$1/a_0$ 支配 $\log(1/a)$，所以翼项可以多付任意固定次幂的 $\ell$。此论据不适用于全列粗界 $K_0$。

**第 40–65 行。** 缺口列有 $H_n=H_{-n}$。奇数据的 $a_{-n}=-a_n$，只有在同时保留正负两项时可用
$$
 \frac1{x-n}-\frac1{x+n}=\frac{2n}{x^2-n^2}.
$$
外段分母绝对值 $\gtrsim A^2$。用 $|\sigma|=|n|/A\asymp|v|$ 和式 (2)，步长 $1/A=o(w_c)$，分层 $j w_c\le|\sigma|<(j+1) w_c$ 得
$$
 A^{-1}\sum_{|\sigma|\le a}|\sigma|^p e^{E(v)}
 \lesssim e^{\ell\Lambda}w_c^{p+1}
 \sum_{j\ge0}(1+j)^p e^{-c j^2}.
$$
于是外段缺口项至多 $C e^\ell a^{p+1}(X_0/X)^\nu e^{-K/a_0}$。外段和内段的界取最大，未将外段的 $o(\log R)$ 当成内段的可加误差。

谱修复只需 [R146 第 32–39 行](../R146/EXTEND.md) 的移线部分。令 $V=\sum_n a_nH_n(z)/[\pi(z-n)]$。固定 $R$，测试频率与 $-\delta$ 间有正间隙 $\epsilon$ 时，在 $-iY$ 高度的配对绝对值为 $O_R((1+Y)^2e^{-\epsilon Y}/Y)$。边界由裸极点之和减去有界的 $Z_-$ 存在。故 $\widehat V_-$ 在 $(-\delta,\infty)$ 为零。由 $1/(x-i\epsilon)=i\int_{-\infty}^0 e^{\epsilon s+ixs}\,ds$，调制后的裸极点项取虚部恰消去 $\xi>\pi-\delta$ 的 $G$ 谱，包含旧端点。固定平顶核在该缺口为 1，负端由实性得到。内段卷积近区误差 $O(\ell^2 K_0/R)$，整数处仅有远尾。由 $K_0\le e^\ell X_0^\nu$ 得 $\log R\cdot\ell K_0(\ell/R)^2=o(1)$，可在奇投影之后对相应取样矩阵作 Neumann 逆。此处无需每列预算都小于 $\log R$。

**第 68–94 行。** 近段 $\Delta\le c_0 e b_\tau$ 有 $b_\tau\le h=o(a)$，故 $b_\sigma\asymp b_\tau$，$|u-v|\lesssim\Delta/e$。局部对数导数控制窗口误差为 $O(\Delta/(e b_\tau))$，乘 sinc 后每项只付 $O(1/(A e b_\tau))$。最近项只对裸 sinc 用 1，两侧倒距离给出系数 $2/\pi$。

远段翼项需区分样点坐标 $v$ 和删去的质心 $v_i$。若 $|u-v|\ge2w_i$，则
$$
 |\tanh((u-v_i)/2)|\ge\tfrac14|\tanh(u-v)|\ge\frac{\Delta}{4(e+\Delta)} .
$$
若 $|u-v|<2w_i$，由 $\Delta/e=|\tanh(u-v)|/|1-\tau\tanh(u-v)|\le4w_i$ 得 $w_i(1+e/\Delta)\gtrsim1$。在近质心处用删点局部界，其余用 $J$ 的实轴上界即可。因 $w_i\le C h_e$，倒距离部分为 $O(h_e\log\ell)=o(1)$。倒平方部分在 $\Delta>a$ 为 $O(h_e/a)$，在 $\Delta\le a$ 时 $w_i\lesssim X^{1/3}b_\tau$，求和至多 $O(X^{1/3})$。后一比较在 $|\tau|>3a$ 使用的是 MESH 第 37 行的双侧比较，单用 (6) 的下界不够。

**第 96–110 行。** 对 $|\tau|\le a/4$ 或 $|\sigma|>a/8$，间隙样点的远项有 $E(v)-E(u)\le\ell\Lambda-cX$。若 $|\tau|\le2a$，倒距离和从 $c h$ 至 $3a$，成本 $O(1+\log X)$，更远则只需常数。剩下的 $|\sigma|\le a/8,\ |\tau|>a/4$ 完整成对，奇版本分母差至多 $C|\sigma|/(Aa^2)$。两种口径由同一高斯和给 $Ce^{\ell\Lambda}(w_c/a)^{p+1}$。因此所有额外误差均可吸入 $C\mathcal E_p$。其中 $\log(Rh)=\log(Rr)-(2/3)\log X$，并未丢失 $\log\ell$ 项。

## 三、[LOWER 第 5–104 行](../R156/LOWER.md)

**第 5–40 行。** $A=R$ 时规定整数 $\pm R$ 的 $\operatorname{artanh}$ 没有有限值，构造只在 $|n|<R\tanh U$ 定义 $u_n$，其余样本直接赋零，故不触及此问题。$F_1(u)=R\tanh u$ 的实导数为 $R\operatorname{sech}^2u$，对数导数模至多 2，$|v_i|\le2\ell$ 时半格移动对应 $O(e^{4\ell}/R)$，其像到两端仍有 $\gtrsim R e^{-4\ell}$ 余量。可在 $[\ell-3/4,\ell-1/4]$ 删节点半径 $2\epsilon/\ell$ 的邻域，余下正长度，再将一点映到最近半整数并取逆，移动 $o(1/\ell)$。对称配对保住偶乘积，$W(-u)=(-1)^p W(u)$，选出的 $f$ 符合口径。

对整个闭带模型的任意实插值，$|g(x+iy)|\le M e^{B|y|}$ 的前系数确为 1。先与光滑频带截断的逆变换卷积得 $C_\eta M(1+|y|)^2 e^{(B+\eta)|y|}$。上半圆用 $g(z)e^{i(B+2\eta)z}/(1-i\epsilon z)$ 的最大模，先放大半径再取 $\epsilon,\eta\downarrow0$，下半面反射即可。这避免任意带宽依赖常数乘上主权。

水平边 $|y|=L-1/\ell$ 上，$g_y$ 的总变差 $2g_y(0)=O(1/\ell)$，积分 $\pi/\ell$ 与密度上界 $O(\ell)$ 相抵。$|\Im F_1|\gtrsim R e^{-2\ell}/\ell$，增长与正弦之商抵消乘积指数后剩余的指数为 $t\cos y/(\cosh x+|\sin y|)=O(1)$。复权由 sinc 的积分表示给
$$
 |W(x+iy)|\le C a^{-p}(1+|x|)^p e^{-x^2+y^2+4|y|/a}.
$$
因此得式 (17)。竖边到各节点有 $\epsilon/\ell$ 的实距，截平 $g_0$ 后取计数差得 $1/|J|\le e^{O(\ell)}$。若 $|\Im F_1|<1$，则 $|\sin(2y)|\lesssim e^{2U}/R=o(1/\ell)$，故 $|y|\lesssim e^{2U}/R$，实部与半整数之差 $O(e^{2U}/R)$。正弦有固定下界。余段直接用增长界。均由 $e^{-U^2}$ 压下。

**第 42–78 行。** 整数样点的极点导数为 $\pi(-1)^n F_1'(u_n)$，故样本留数非负。$p=0,n=0$ 为正，$p=1,n=0$ 可去。节点留数模至多 $M P_i$，因为 $|\sin(\pi b_i)|=1$。全部保留移动之后的真实权 $P_i$。由实轴公式
$$
 |W(x)|=(|x|/a)^p e^{-x^2}
 \frac{(\sin^2(x/a)+\sinh^2 1)^2}{(1+x^2/a^2)^2}
$$
知翼上 $|(\log|W|)'|\lesssim1/a+|x|$，乘一格宽度后有界。$[2a,3a]$ 至多损失两个非完整格，$h_e=o(a)$，完整格总长 $\gtrsim a$。另一侧以 $x=az$ 换元，$\int_1^\infty z^p(1+z)^{-4}(1+z+\log(1+z))\,dz<\infty$，故得 (19)。这个求积只用于权重总量及带权损失，不替代精确主权。

取 $c_0$ 使 $|u-v_i|\le2c_0 w_i$ 都留在原格内且不跨过 $\pm U$。端点格由质心到边沿的正比例距离保证，侧边处再用 $w_i\asymp1/\ell$。这些区间的 $F_1$ 像覆盖相应整数窗，因 $\log F_1'$ 的导数有界。令 $A_n$ 为样本留数、$k=|n-b_i|$，有
$$
 \frac{A_n}{P_i/(\pi k)}=
 \frac{|W(u_n)|}{|W(v_i)|}
 \left|\frac{(u_n-v_i)J'(v_i)}{J(u_n)}\right|
 \frac{k}{F_1'(u_n)|u_n-v_i|}.
$$
每因子的对数模误差为 $O(k/T_i)$，其中第二项由 (8) 及双曲正切的线性展开给出。故每窗的余差求和为 $O(P_i)$。两侧半格倒数和的系数正是 $2/\pi$。$\log T_i$ 换为 $\log(Rh)$ 的单侧损失由 (6)、$\operatorname{sech}v\ge e^{-|v|}$ 及 (19) 控制，合计为 $O(P)$。若漏掉固定比例的翼节点，或把 $P_i$ 换成仅与之可比的量再乘 $\log R$，主结论将失去依据。原稿两处都未作这种替换。

**第 80–104 行。** $2w_c<\beta$ 最终成立。$[w_c,2w_c]$ 与所有翼窗分离，有 $\asymp Rw_c$ 个正整数样本，且 $Rw_c=R/\sqrt{\ell a}\to\infty$。中心势距峰值 $O(1)$，样本留数总量至少
$$
 cR w_c\frac{e^{F\ell}}{R}(w_c/a)^p
 =c a e^{F\ell}X^{-\nu}.
$$
这些项与翼项来自同一积分和同一份样本，在 $p=1$ 的负半轴符号也不翻转。水平边界除以此批正留数，上界为
$$
 C a^{-p-1}(X/X_0)^\nu\exp(4L/a-K/a_0)=o(1)
$$
因为 $a/a_0\to1$ 且 $K>4L$。此处不能随意要求边界为 $o(P)$。例如 $a_0=(\log\ell)^{-1/2}$ 时，下界的 $D\ell=\ell+\nu\log X_0+K/a_0-\ell\Lambda$，而 $\ell\Lambda\asymp\ell/(\log\ell)^{3/2}$，式 (17) 的控制量除以 $P$ 反会发散。与中心正留数作比较正是必要的精度管理。

逆时针留数和取绝对值并用三角不等式，得到 $M\ge\kappa\log(Rh)-O(1)+c\mathcal E_p$。最后只用 $\log(r/h)=(2/3)\log X=o(\mathcal E_p)$。若 $M>2\log R$，由 $G_0=o(\ell)$ 直接满足同一下界。式 (22) 因此成立。
