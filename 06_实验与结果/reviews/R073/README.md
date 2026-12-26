# R073 · 临界噪声定理审稿与常数核算

审查版本 c25b5e4 的 [E023-N 定理稿](../../../01_基础知识/bandlimited_noise/THEOREM.md)。按 [d239e9e 预案](PLAN.md) 独立核算。**主定理 A、B 通过。** 一维和二维格轴运动的原量词下，未发现影响结论的反例。原文使用自然对数，首项系数 1 正确。下述追加结果是审稿后的探索，仍需独立复核。

1. 级数常数可写为 $\kappa_B=\gamma_E-\log\cos(B/2)$。下文给出闭式及两个 $1/R$ 修正。
2. [奇测度子类](ODD.md)能再确定 $R^{-1/2}$ 和 $R^{-1}$ 两项，原显式测度本身未用足固定的频谱预算。
3. [一般有界双场](FULL.md)有临界噪声增量的加法公式，需保留未知的无噪极值 $M_R(0)$。不假定 $M_R(0)/q^R$ 有极限。

## 一　逐项反驳检查

记 $L=\sin^2(B/2),\ h=\cos(B/2),\ q=(1-h)/(1+h)$，$0<B<\pi$，$0<t\le1/2$。辐射范围为 $[0,1]$，高斯标准差 0.75 格、单位宽箱。光学场 F、G 的两组读取为 $F(n),F(n+t)$ 和 $G(n),G(n-t)$。$M_R(\epsilon)$ 取共同观测约束下 $|F'(0)|$ 的上确界。以下均不讨论曝光变化。

**噪声与双场转换。** $D=F-G,\ E=F(\cdot+t)-G(\cdot-t)$ 在整数窗内模不超过 $2\epsilon$ 既必要又充分，每个标量独立取两世界的中点。原文 $F=1/2+C+J,\ G=1/2+C-J$ 中，对一个频率 x，$E/2$ 的正弦幅度为 $\cos(tx)+\tan(tx/2)\sin(tx)=1$，故 $D=E=2J$。C 偶，$F'(0)=J'(0)$，亮度余量由除以正频响 $H(x)\ge H(B)$ 后的振幅和控制。预算 $H(B)/4$ 足够且与 R 无关。原文中“误差同号”宜理解为同一世界、同一下标的两帧误差同号，两个世界取共同中点时误差彼此相反。

**显式符号测度。** 令 $s=(\cos x-1+L)/L=\cos\phi$，$W_j(s)=\sin((j+1/2)\phi)/\sin(\phi/2)$。直接有
$$
\sin x\,W_j(s)=2\sqrt L\sqrt{1-L\sin^2(\phi/2)}\,\sin((j+1/2)\phi).
$$
与原密度相乘再积分，半整数正弦平方积分 $\pi/2$ 恰给 $\epsilon\ell_j$（$j<R$），更高 j 全为零。推前以后已完成换元，不要再引入 $dx/d\phi$。$B_j=\sin x W_j(s)$ 按次数三角可逆，故 $J(n)=\epsilon(-1)^{n-1}$，$1\le n\le R$。变差估计所需的两次前缀求和均只损常数，因 $q<1$ 固定，将求和分开在一半处即可。

**格上符号。** 写 $x=\pi-y$，$z=-s=\cos y+(1/L-1)(1+\cos y)$。Taylor 各正阶项乘 $\sin y$ 后在正弦基下系数非负。理由是 $T'_j(\cos y)=j\sin(jy)/\sin y$ 具有非负余弦系数，反复求导仍为非负切比雪夫组合。乘 $(1+\cos y)$ 时频率 1 的下移项是零。零阶项的频率 1 需单独用 $2c_0>c_2$，其余由单调性控制。不能直接断言单个 $\sin x\,T_k(-s)$ 的所有系数都交替。原证明只对加权总和作此断言，成立。

**从带内逼近到有界场算子。** 不需要频谱的总变差上界。若只对逐次差分后的端点续零算子作估计，再逐次望远镜求和控单个切比雪夫项，可能多损一个次数。可改用端点分片直接控制单项，原稿这一步有效。具体地距离端点 d 的片长 $O(d)$，$d\ge k^{-2}$，乘截断后函数及导数二范数分别为 $O_B(\sqrt d)$ 和 $O_B(k+1/\sqrt d)$。逆变换一范数至多二者乘积的平方根，和为 $O_B(\sqrt k)$。最后一片向外多留 $O_B(k^{-2})$，并在小邻域内保持原多项式，故不存在拿非光滑函数乘端点分布的问题。低阶单独保留。光滑余量允许直接在 B 做此分片。

**两个偶项。** 代入可验
$$
F'(0)=\tfrac12 D'(0)+[d(D)+e(E)]\!(0),\quad
d(x)=-\tfrac x2\cot(tx),\quad e(x)=\tfrac{x}{2\sin(tx)} .
$$
括号内为频域乘子。去常数后均有非负的 $u=\sin^2(x/2)$ 幂系数。可用 $1-z\cot z$ 满足 $z f'=z^2-f+f^2$ 逐项验正，$z/\sin z$ 用逐次折半的 sec 乘积。$|tx|\le\pi/2$ 与非零极点有一致距离。对 $x^2$ 求导的正系数和为 $O(t)$，乘 $d x^2/du$ 后各幂系数仍为 $O(t)$。故原稿积分回去得到 $O_B(t q^k/k)$ 正确。偶项截到次数 R 的有界场算子尾误差实际至多 $O_B(tq^R/\sqrt R)$，这比原文所需更小。

**二维。** 轴向上界取相应整行，限制操作对经过高斯箱卷积的连续光学场合法。其频谱为紧支撑分布，行限制对应在另一频率变量乘相位再向轴投影，支撑仍在 $[-B,B]$。上界只需光学场有界与带限。若要直接得到一维物面，可先按垂直 K 加权平均二维物面，再沿水平卷 K。下界将一维物面沿另一轴常值延拓，频谱仍在圆盘。不能由此得到一般斜向的临界常数。

## 二　求和常数的闭式

原文 $c_k,J_k$ 记号不变，$A_R=\sum_{k<R}c_kJ_k$。令 $\gamma(u)=\operatorname{arcosh}((\cosh u+1-L)/L)$，取 $\tau>0$，考虑 Abel 和
$$
S(\tau)=\sum_{k\ge0}e^{-k\tau}c_kJ_k.
$$
$|T_k((\cos y+1-L)/L)|\le q^{-k}$，故可绝对交换。对 Poisson 级数求和，得
$$
S(\tau)=\frac1\pi\int_0^\pi\!\int_0^\infty
\frac{(1+\cos y)\sinh(\gamma(u)+\tau)/\sinh\gamma(u)}
{\cosh u-\cos y+L[\cosh(\gamma(u)+\tau)-\cosh\gamma(u)]}\,du\,dy .
$$
分子中的双曲正弦比统一为 $1+O_B(\tau)$。置 $d=2h\tau$。分母相对 $\cosh u-\cos y+d$ 的误差也是 $O_B(\tau)$。这是因为 $L\sinh\gamma(0)=2h$，$L\sinh\gamma(u)-2h=O_B(\cosh u-1)$，余项至多 $O_B(\tau^2\cosh u)$。先对 y 积分，
$$
S(\tau)=(1+O_B(\tau))I(d),\qquad
I(d)=\int_0^\infty\left[\sqrt{\frac{\cosh u+d+1}{\cosh u+d-1}}-1\right]du .
$$

固定小 $\eta>0$。$[\eta,\infty)$ 上积分趋于 $-2\log(1-e^{-\eta})$，由 $d=0$ 的可积函数支配。$[0,\eta]$ 上根式与 $2/\sqrt{u^2+2d}$ 相差 $O(\sqrt{u^2+d})$，积分为 $2\operatorname{arsinh}(\eta/\sqrt{2d})-\eta+O(\eta^2+\eta\sqrt d)$，其中已扣常数项。先令 $d\downarrow0$ 再令 $\eta\downarrow0$，得到 $I(d)=\log(2/d)+o(1)$。所以
$$
\lim_{\tau\downarrow0}\left[S(\tau)+\log(1-e^{-\tau})\right]=-\log h.
$$
由下一节的绝对收敛，把对数对应的 $1/k$ 逐项扣掉，最终
$$
\boxed{\kappa_B=\gamma_E-\log h.}
$$

## 三　独立 Laplace 复核及首个修正

令 $\gamma_0=-\log q$，$V(s)=L[\cosh(\gamma_0+s)-\cosh\gamma_0]=2h\sinh s+(1+h^2)(\cosh s-1)$。对 $c_k$ 令 $s=\gamma(u)-\gamma_0$，对 $J_k$ 的指数增长段令 $V(-s)=\cos y-1$，得到
$$
c_k=2q^k\int_0^\infty\frac{e^{-ks}}{\sqrt{V(s)(2+V(s))}}\,ds,
$$
$$
J_k=\frac{q^{-k}}{2\pi}\int_0^{\gamma_0}
\frac{(2+V(-s))V'(-s)e^{-ks}}{\sqrt{-V(-s)(2+V(-s))}}\,ds+O_B(1).
$$
第二式的负指数项与振荡段均有界。两个被积权重在零点提取 $s^{-1/2}$ 后解析，余段指数小，逐项积分给
$$
c_k=q^k\sqrt{\frac{\pi}{hk}}\left[1-\frac{1+5h^2}{16hk}+O_B(k^{-2})\right],\qquad
J_k=q^{-k}\sqrt{\frac h{\pi k}}\left[1-\frac{3+7h^2}{16hk}+O_B(k^{-2})\right].
$$
故 $c_kJ_k=1/k-(1+3h^2)/(4hk^2)+O_B(k^{-3})$。调和数截在 $R-1$，得到
$$
A_R=\log R+\kappa_B+\frac{1-2h+3h^2}{4hR}+O_B(R^{-2}).
$$

原交替测度的目标除以 $\epsilon$ 记为 $A_R^*$。$T_k(-s)=(-1)^k(W_k(s)-W_{k-1}(s))/2$ 对 $k\ge1$ 成立。所有 $k>R$ 项被消去，第 R 项只剩半个端点，故有**有限 R 精确等式**
$$
A_R^*=A_R+\frac{(-1)^{R-1}}2 c_R\ell_{R-1}.
$$
按上式 $J_{R-1-j}/J_{R-1}=q^j[1+O_B((j+1)/R)]$（$j\le R/2$），后半段几何小。故校正项为 $q/[(1+q)R]+O_B(R^{-2})$，从而
$$
\boxed{A_R^*=\log R+\kappa_B+\frac{1+h^2}{4hR}+O_B(R^{-2}).}
$$

## 四　数值核账

[audit.py](audit.py) 使用已有 mpmath，115 位工作精度。独立用频带余弦投影求 $c_k$，全周多项式求积求 $J_k$，再离散正弦反变换核对 $P_R$ 和[校正微分器](ODD.md)的系数符号及绝对权和。推前测度与各 $\sin(nx)$ 配对后分母恰消，用中点余弦求积。亦检查交错点上的非均匀有符号测度、总变差和全部给定矩。求积点碰到节点时，以节点多项式导数替代可去的差商。

[15 组结果](audit.json)均达到预设 $10^{-15}$ 同式容差。最大有限同式残差低于 $2\cdot10^{-64}$。$B=7\pi/8,R=64$ 时两个首项归一比值与 1 尚有差距，因此不能将渐近式直接当作短窗的精确公式。核账只作诊断，未以浮点结果证明收敛或区间。

[pairs.py](pairs.py) 以 95 位精度直接合成[一般双场的两类校正](FULL.md)，对 $B/\pi\in\{1/2,7/8\}$，$t\in\{1/4,1/2\}$，$R\in\{8,16,32\}$ 核账。用 $R+1$ 个中点计算余弦权和，最高次数 $R+K\le2R$。再以 $3R+31$ 个中点离散推前密度，按原始位移分别求正负 n 的两帧差。约去分母后的配对在 $\cos\phi$ 中次数不超过 $2R+1$，中点余弦求积理论上精确。

[12 组结果](pairs.json)中两帧差除以 $2\epsilon$ 后的最大偏差小于 $10^{-70}$。但取原始 $\epsilon=q^R$ 时，物面振幅的三角不等式上界为 1.22 至 3.90，全部大于半亮。**这些短窗试算不能证成原始临界预算下的物面可行性，也未证伪它。** 将校正和预算同时缩小为十六分之一后，十二组的充分上界均小于 0.244。这里仅把两个校正叠加在半亮常值上，未叠加无噪近最优物面。

~~~powershell
$d='06_实验与结果/reviews/R073'
$conda='D:\conda\miniconda3\Scripts\conda.exe'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
& $conda run --no-capture-output -n py312 python -B "$d/audit.py"
if ($LASTEXITCODE -ne 0) { throw 'R073 audit failed' }
& $conda run --no-capture-output -n py312 python -B "$d/pairs.py"
if ($LASTEXITCODE -ne 0) { throw 'R073 pairs failed' }
~~~
