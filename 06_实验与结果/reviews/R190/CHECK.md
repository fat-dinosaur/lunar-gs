# 证明审查 · 从连续势到同一数组的两笔贡献

本页复核 [R166](../R166/main.tex) 第 3–6 节。参数和适用路径见 [CROSSING](CROSSING.md)。每次计算都用本侧实际根 $a$。记 $d=\delta A/\ell,\ \beta=\operatorname{artanh}a,\ D=Ld\sqrt{1-a^2},\ F=D+\Lambda$，沿用原稿 $X=\ell a^3,\ h=a/X,\ h_e=aX^{-2/3},\ w_c=a/\sqrt X$。下文常数跨路径有效。比较两端时须把实际的 $X,\Lambda$ 分别换回名义尺度。

## 1. 两端共同使用的势和乘积

**主值及端点。** [scale.tex 89–152](../R166/scale.tex) 中
$\Re\operatorname{sech}u-|\Im\tanh u|=\cos y/(\cosh x+|\sin y|)$。正负射线配对后，以 $w=\operatorname{sech}x,\ \rho=\operatorname{sech}v$ 代换，核为 $\log|(w+\rho)/(w-\rho)|$，密度元为 $(d\ell/\pi)\sqrt{b^2-\rho^2}\,d\rho/\rho$，这里 $b=\sqrt{1-a^2}$。两项已配对，不能再乘二。在 $w$ 的内部极点处，扣掉密度的局部常数后微分，余下常数项直接积分。换元后的两侧截距比趋一，故简单极点的主值不变。代 $\rho=b\sin\theta,\ q=\tan\theta$，余下的积分
$$
 \operatorname{pv}\int_0^\infty\frac{dq}{w^2+(w^2-b^2)q^2}
$$
在 $0<w<b$ 为零，在 $w>b$ 为 $L/(w\sqrt{w^2-b^2})$。$w=b$ 不直接代入这一式。原对数积分在该点连续，例如对 $|w-b|<\epsilon$，末端 $[b-2\epsilon,b]$ 的贡献一致为 $O_R(\epsilon^{3/2}(1+|\log\epsilon|))$。两侧总势导数均趋零。无穷远处由有界密度和核积分 $\pi L$ 确定常项 $D\ell$。在缺口积分导数得 $E(0)=\ell\Lambda$，且 $\ell\Lambda-E(x)\asymp X(x/a)^2$ 在整个缺口成立，外半部由单调和内半部的下界补齐。

**格长与移点。** [mesh.tex 1–49](../R166/mesh.tex) 的边缘质量为 $\asymp\ell y^{3/2}(a+y)^{3/2}$，$0\le y\le1$。反演后第 $i$ 格长在 $i\le X,\ X<i\le\ell,\ i>\ell$ 三段依次为 $h_e i^{-1/3},r i^{-2/3},\ell^{-1}$ 的常倍，交接值为 $h,\ell^{-1}$。每格质心距端点至少为固定倍格长，位移 $O(e^{4\ell}/R)=o(1/\ell)$ 保持此性质。$|v_i|\le2\ell$ 只有 $O(\ell^2)$ 点。删去当前点后近邻格不含其他近零点，远格累积位移影响为 $O(\ell^3 e^{4\ell}/R)=o(1)$。

**乘积值和导数。** [mesh.tex 51–152](../R166/mesh.tex) 的每对因子可以分别取右负、左正，实轴中心积正且偶。固定 $R$ 时尾部指数收敛。当前格的连续对数积分为 $\log(1/w_i)+O(1)$，故删点积的量级为 $e^{-D\ell}/w_i$，可去值恰为 $2J'(v_i)$。相邻格在共端点也只余有界误差。远格的质心使一次项消失，同射线靠内的 $j\le i/2$ 总误差至多 $Ci^{-2/3}\sum j^{-4/3}$，其余按距格数的倒平方可和。对数导数另需估计。距边缘 $O(w_1)$ 时 $\ell a^{3/2}\asymp w_1^{-3/2}$，故局部密度差受 $Cw_i^{-3/2}|z|^{1/2}$ 控制。远离边缘用密度导数和邻格可比性。于是近段主值误差为 $O(w_i^{-1})$，余段由计数与质量的有界差及核导数的总变差给出相同阶。缺口内距边缘 $O(w_1)$ 的势导数为 $O(\ell a^{3/2}\sqrt{w_1})=O(1/w_1)$。这同时覆盖从射线跨入缺口的短距离估计。

## 2. 上界的精确右逆

**窗外。** [upper.tex 3–78](../R166/upper.tex) 取 $A=(1+1/\ell)R$，$K_0=e^{F\ell}$。由实际根
$$
 D\ell-\ell=\nu\log X_0-K/a_0-\ell\Lambda,\quad
 \log\ell=\log X+3\log(1/a)=o(X+1/a_0).
$$
因此 $e^{D\ell-\ell}$ 吸收任意固定次 $\ell$ 幂。对 $K_0/e^\ell$ 则不能如此做，取 $a_0=(\log\ell)^{-1/2}$ 该比值发散。射线列多一个 $w_i$，缺口列要先求和。在 $|x|\ge R+R/(4\ell)$ 处，缺口样本 $|\sigma|=|n|/A\le a$ 离评价点为 $\gtrsim A$。奇数据用相同两窗配对后分母差多出 $|\sigma|$。按宽 $w_c$ 分层得该部分界 $C K_0w_c^{p+1}=C e^\ell a^{p+1}(X_0/X)^\nu e^{-K/a_0}$，确为 $o(\log R)$。切点的边值只需几乎处处成立。

**闭谱和精确性。** [upper.tex 80–140](../R166/upper.tex) 在 $e^{-ix\xi}$ 约定下，裸极点 $(\pi(x-n-i0))^{-1}$ 的变换是 $2i\,\mathbf1_{\xi<0}e^{-in\xi}$。先在下半平面配紧支测试函数，将积分线下移。若测试支撑在 $(-\delta,\infty)$，距左端至少 $\epsilon>0$，移至深度 $Y$ 时积分至多 $C_R(1+Y)^2e^{-\epsilon Y}/Y$。起始高度趋零时裸极点分布收敛，余下的 $Z$ 有界且有几乎处处边值，平移测试函数在 Schwartz 拓扑中收敛。故窗极点和只留在 $\xi\le-\delta$。调制后，取虚部的共轭项远离右带边，另一项除以 $2i$ 正好消去 $\xi>\pi-\delta$ 的 sinc 和，包括旧端点 $\pi$ 的邻域。左端由实值反射得到。无需假设新端点没有质量。

[B 首轮](FIRST.md) 的双岸式把 $1/\pi$ 放在外面，实数据时正是此单岸式。对复数据直接取虚部并非复线性，原文没有这样做。半径 $R/(4\ell)$ 内的卷积用导数界，余尾用 Schwartz 衰减，内部行误差 $O(\ell^2 K_0/R)=o(1)$。样本处近部调制为实，投影到所需奇性后
$$
 \|T_R E_1-I\|\lesssim \ell K_0(\ell/R)^2,\qquad
 \|E_1\|\lesssim\log R+\ell K_0 .
$$
由 $K_0\le e^\ell X_0^\nu,\ X_0\le\ell$，乘积趋零，故在相应数据空间内求逆只加 $o(1)$。外部 $o(\log R)$ 与内部总界取最大值。若将两者相加，慢路径会损失临界符号。

**内部。** [upper.tex 142–216](../R166/upper.tex) 写 $\tau=x/A,\ \sigma=n/A,\ e=1-\tau^2,\ \Delta=|\tau-\sigma|,\ b_\tau=1/(\ell(a^2+\tau^2))$。近段 $\Delta\le c_0e b_\tau$ 有 $b_\sigma\asymp b_\tau$，因 $b_\tau\le h=o(a)$。局部导数给出每项误差 $O(1/(Ae b_\tau))$，$Ae b_\tau\gtrsim R/\ell^2$。两侧调和和总计至多 $\kappa\log(Rh)+O(1)$。远射线须区分删去的格点与样本。若 $|u-v|<2w_i$，
$\Delta/e\le\tanh(2w_i)/(1-\tanh(2w_i))\le4w_i$，用删点积或离删点的距离控列。更远处用 $|\tanh((u-v_i)/2)|\ge\Delta/(4(e+\Delta))$。所得行和中一次倒距项为 $O(h_e\log\ell)=o(1)$，二次倒距项在 $\Delta>a$ 为 $O(h_e/a)$，其余由 $w_i\lesssim X^{1/3} b_\tau$ 得 $O(X^{1/3})$。这里 $|\tau|>3a$ 时须用远格局部上界。

远缺口先只对满足 $|\tau|\le a/4$ 或 $|\sigma|>a/8$ 的项求和，代价 $O(e^{\ell\Lambda-cX}(1+\log X))$。其余项全在远段且成对，奇数据的分母差为 $O(|\sigma|/(Aa^2))$。最后一笔为 $O(e^{\ell\Lambda}X^{-\nu})$。前面的 $1+X^{1/3}+\log X+e^{\ell\Lambda-cX}(1+\log X)$ 都是它的低阶项，因为 $\ell\Lambda\sim\kappa X/3$。这没有要求 $X$ 比 $\log\ell$ 增长得快。

## 3. 下界的局部系数和额外质量

[lower.tex 10–96](../R166/lower.tex) 选竖边时，预像间距至少为常倍 $\ell^{-1}$，删去 $O(\ell)$ 个半径 $2c/\ell$ 的邻域后仍有正长度，预像取整的扰动 $O(e^{2\ell}/R)$ 可忽略。内部结点所需的半整数化已包含在第 1 节的移点预算内。样本极点与结点不重合，$\pm R$ 设零，没有把 $\operatorname{artanh}(\pm1)$ 当作有限点。

闭带增长式由光滑扩带、半圆最大模和令两小参数下降得到。半圆上 $|1-i\epsilon z|\ge\epsilon |z|$，不必有 $L^2$ 假设。横边 $|\Im(R\tanh u)|\gtrsim R e^{-2\ell}/\ell$，离散势由核总质量与计数偏差控为 $O(1)$，指数相消后只余 $C a^{-p} e^{\ell+4L/a}$。竖边若像的虚部小于一，则 $|\sin(2y)|\lesssim e^{2\ell}/R=o(1/\ell)$ 且离条带上下缘均至少 $1/\ell$，迫使 $y$ 靠近零。靠半整数的实部保证无小分母。竖边高斯衰减压过 $e^{O(\ell)+4L/a}$。

[lower.tex 98–201](../R166/lower.tex) 选实符号使同一数组的样本留数皆非负。奇类零点可去。令 $P_i=|W(v_i)|/|J'(v_i)|$，$P$ 为实际围住的各 $P_i$ 的和。$P\asymp a e^{D\ell}$，且按 $P_i/P$ 加权的 $|v_i|+\log(1+|v_i|/a)$ 均值有界，这来自缩放后 $z^{p}(1+z)^{-4}(1+z+\log(1+z))$ 可积。每个不交窗口 $T_i=c_0 R\operatorname{sech}^2(v_i) w_i$ 一致发散。取 $k$ 为距半整数像点的距离，$W$ 比、删点后 $J$ 的线性化比和映射导数比各为 $1+O(k/T_i)$。单项为 $P_i/(\pi k)+O(P_i/T_i)$，两侧半整数求和与加权后共给
$$
 P\{\kappa\log(Rh)-O(1)\}.
$$
若先以常倍积分替换 $P$ 再求该系数，就不足以保留符号。

中央 $w_c\le u_n\le2w_c$ 与上述窗口不交。$Rw_c\to\infty$，此处 $E(u_n)\ge\ell\Lambda-O(1)$，$|W(u_n)|\gtrsim X^{-p/2}$，故额外留数至少 $ca e^{F\ell}X^{-\nu}$。横边上界与**中央留数**比至多
$$
 C a^{-p-1}(X/X_0)^\nu\exp(4L/a-K/a_0)=o(1).
$$
若改除以 $P$，该上界的对数会出现 $\ell\Lambda-K/a_0+4L/a-\nu\log X_0+O(1+|\log a|)$，在 $a_0=(\log\ell)^{-1/2}$ 时趋于正无穷。这只是否定更强的误差推断。最后 $\log(r/h)=\tfrac23\log X=o(\mathcal E_p)$，可以统一换回共同基线。

## 4. 覆盖范围

逐条代价对实数据允许复插值时，取实部可回到实问题，因为闭带对称。线性问题在一般数组上取全部坐标，奇类取正半轴独立坐标，实右逆的实列在每个评价点的行范数等于绝对和，允许复系数后不增。任一复右逆限制实样本后取实部反向给实右逆。因此对每个固定 $R,B,p$，
$$
 M^{\mathbb R}\le M^{\mathbb C}\le N^{\mathbb C}=N^{\mathbb R}.
$$
该式没有给出两个 $M$ 相等，也没有给出 $M=N$。同一奇性下，在 $s$ 增大时，线性两域首越相同且不晚于复 $M$，后者不晚于实 $M$。上界的右逆可依赖 $R,B,p$，原文未证明同一个右逆同时取得两类精度。

还可作一项直接范围核查。$p=0$ 的下界数组本身为偶。上界限制到偶输入，再取输出的偶部，是满足准确样本的线性压缩。因此要求偶输入和偶输出时也有一般类的两侧估计和首越尺度。这个推论没有把奇类混入偶类，也不保证偶类和一般类逐个 $R$ 的代价相等。
