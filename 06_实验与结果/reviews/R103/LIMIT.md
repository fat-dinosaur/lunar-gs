# R103　固定带宽的首个半径修正系数

## 结论和依赖

固定 $0<B<\pi$，用实奇有界带限标准代表的全实轴单位球。令 $h=\cos(B/2),q=\tan^2(B/4),T=\pi(1-q^2)/\sqrt q$。$t_R$ 是正半窗任意实样本的统一插值半径除以 $Rq^R$，$T_R$ 是纯交替样本半径除以同一因子。用 [AIRY](AIRY.md) 的 Fourier 约定，定义
\[
 \mathcal F=\left\{f\in L^\infty(\mathbb R;\mathbb R):
 \|f\|_\infty\le1,\quad
 \operatorname{supp}\mathcal F^{-1}_{t\to u}
             (e^{it^3/3}\widehat f(t))\subset[0,\infty)\right\}.
\]
每个这样的 f 均取 [PRODUCT 式 (17)](PRODUCT.md) 的标准整函数代表。定义不含带宽的常数
\[
 \Gamma=\max_{f\in\mathcal F}
    \lim_{r\to+\infty}\sqrt r
          \left(2 e^{2r^{3/2}/3} f(-r)-1\right). \tag{40}
\]
极限允许 $-\infty$，其可计算的级数形式见 [PRODUCT 式 (13)、(28)](PRODUCT.md)。

**定理（内部推导，使用 R102 局部载波估计）。**
\[
 \boxed{\displaystyle
 \lim_{R\to\infty}\frac{R^{1/3}(t_R/T-1)}{h^{1/3}}
 =
 \lim_{R\to\infty}\frac{R^{1/3}(T_R/T-1)}{h^{1/3}}
 =\Gamma,\qquad \frac1{25}\le\Gamma<0.49 .}
 \tag{41}
\]
这里 R 取全部正整数，B 保持固定。未计算 $\Gamma$ 的最优数值，未证明极值函数唯一，也未给出下一阶余项。此结论只涉及一维带限问题。

依赖次序如下。

1. [AIRY](AIRY.md) 以 R102 `a8b9308` 修订的 `HARMONICS.md` 式 (13) 为输入，把交替半径上极限压到某个 $f\in\mathcal F$ 的泛函下极限。仅此方向使用该局部载波上界。
2. [PRODUCT](PRODUCT.md) 给整函数延拓、正轴插值、泛函极限、最大值存在及 $0.49$ 的通用上界。[TRANSFER](TRANSFER.md) 的有理函数对应 $\mathcal F$ 中取到 $1/25$ 的场，见 [REVERSE 第一节](REVERSE.md)。
3. [REVERSE](REVERSE.md) 给接近任意 $J(f)\in[1/25,0.49)$ 的整函数配平和解析滤波器。以下证明这类滤波器都可代回原有限窗问题。这一步使用 [GLOBAL](GLOBAL.md)、[RADIUS](RADIUS.md)，不需要 R102 局部载波上界。

## 反向的全实轴控制

固定 [REVERSE](REVERSE.md) 所构造的 H 及其系数 $\gamma$，记其中的辅助函数为 $B_1$，即 $H(s)=H_0(s)+B_1(s)/\sqrt s$。一切常数允许依赖固定 H 与带宽。仍取
\[
 k=(Rh^2/8)^{1/3},\quad \delta=R^{-1/2},\quad
 C(z)=\frac{1-z}{1+z},\quad
 M_R(z)=\frac{H(2kC(z))}{(1+\delta C(z))^6},\quad
 \mathcal A_R=-\frac{O}{B_q}M_R .
\]
由于 $B_1$ 有界，在 $z=1$ 处，$H$ 的至多半阶奇性乘 $O$ 的 $3/2$ 阶零后连续为零。$z=-1$ 处由六阶衰减处理。于是 $(z+q)\mathcal A_R$ 在闭盘连续、开盘解析，且
\[
 M_R(-q)=1+\frac{h\gamma}{2k}+o_B(k^{-1}). \tag{42}
\]
对边界幅度仍有一致的一范数界。因此 [RADIUS](RADIUS.md) 的极点及反射矩计算不变。

取 [GLOBAL 式 (3)](GLOBAL.md) 的 $g_R^*$。我们证明
\[
 \|g_R^*\|_\infty\le 1+O_{B,H}(R^{-1/2}).\tag{43}
\]
在 $k\theta\gtrsim1$ 的零端片、内段及 $\pi$ 端，[GLOBAL 式 (6)](GLOBAL.md) 在 $0\le j\le6$ 仍成立。这是 [REVERSE 式 (30)](REVERSE.md) 的虚轴导数界及避开零点的紧段光滑性。此阶数已足够，非驻相只用两阶，驻相在二次换元后用四阶导数保证 Fourier 变换乘 $\zeta^2$ 可积。对充分大 $n=2k\tan(\alpha/2)$，驻点主模仍由 $1-0.5/n^2$ 控制。因此只需核实 $k\theta$ 小的部分。

### 先合并共轭半轴

记 $a_R(\theta)=\mathcal A_R(e^{i\theta})/\sin\omega(\theta)$，仍用带符号的奇解析 $\omega$。按 H 的分解写 $a_R=a_R^0+a_R^1$。第一项正是 [GLOBAL](GLOBAL.md) 的原振幅，在整个零端保持片界。只把附加项乘一个偶光滑截断 $\chi(k\theta)$，在 $|k\theta|\le1$ 为 1，支撑在 $|k\theta|<2$。剩下的总振幅在靠零的片上满足原导数界，含截断过渡片。

对 $0<|\theta|<2/k$ 有
\[
 \frac{O(e^{i\theta})}{\sqrt{2k C(e^{i\theta})}}
 =\frac{\sqrt\pi b h}{2\sqrt{2k}}(1-e^{i\theta}).
\]
两侧分支由盘内正实直径的正值及解析延拓确定。故
\[
 a_R^1(\theta)=-\frac{\sqrt\pi b h}{2\sqrt{2k}}\,
 \frac{1-e^{i\theta}}{\sin\omega(\theta)}
 \frac{B_1(-2ik\tan(\theta/2))}
      {B_q(e^{i\theta})(1-i\delta\tan(\theta/2))^6}.
\]
可连续穿过 $\theta=0$，其截断版本按 $t=k\theta$ 缩放后前六阶导数及零阶模均为 $O(k^{-1/2})$。特别 $a_R^1(-\theta)=-\overline{a_R^1(\theta)}$。

[GLOBAL 式 (7)](GLOBAL.md) 中两支相位 $\Phi_\pm=x\omega\pm R\theta$ 都是奇函数。对附加截断项，令 $b_R$ 分别指该项或其共轭。则
\[
 \operatorname{Im}\int_0^{2/k} e^{i\Phi_\pm} b_R\,d\theta
 =\frac1{2i}\int_{-2/k}^{2/k}e^{i\Phi_\pm} b_R\,d\theta .
\]
这使零点成为内部点。若分别把半轴硬切后再按模相加，可能会留下与驻点余量同阶的边界项。

### 全轴误差

在合并的小段上，含前因子的绝对积分为 $O(\sqrt R\,k^{-3/2})=O_B(1)$。下列 $\Lambda$ 皆为 $t=k\theta$ 的相位导数下界的量级，二三阶导数模至多 $C_B x/k^3$，在相应情形皆为 $O_B(\Lambda)$。故当 $\Lambda$ 大时，可按 [GLOBAL 式 (8)](GLOBAL.md) 得 $O_{B,H}(\Lambda^{-2})$。

* 加号支总可取 $\Lambda=(R+x)/k$。若减号支驻点 $\alpha$ 处于固定内段或更靠 $\pi$，同一尺度成立，因 $x\omega'(\theta)-R$ 在合并小段上与 $R+x$ 同阶。因此新增项至多 $O_{B,H}(R^{-4/3})$，也覆盖 $x/R\to\infty$。
* 令 $c=(bx-R)/k$。在 $c<-K$ 时，减号支可取 $\Lambda=|c|$，故新增项为 $O_{B,H}(|c|^{-2})$，与 [GLOBAL](GLOBAL.md) 的 $O_{B,H}(|c|^{-3/2})$ 一同在 K 充分大时被严格余量吸收。
* 若 $c>K$ 且驻点 $\alpha$ 靠零，则 $c\asymp_B(k\alpha)^2$。取 K 足够大可令合并小段与驻点截断完全分开，并有 $\Lambda=c$，因为 $x\omega'(\theta)-R=kc+O_B(R/k^2)$。新增项为 $O_{B,H}((k\alpha)^{-4})$。其余零端的驻相余项为 $O_{B,H}((k\alpha)^{-3})$，两者均由 $0.5/n^2$ 吸收。这里总振幅在驻点仍是未分解的 H，因 $\chi(k\alpha)=0$。
* 若 $|c|\le K$，仍用 $\theta=t/k$ 取极限。$t^{1/2}H(it)$ 在零点有有限单侧值，故紧段可支配收敛，对 c 一致。远尾按 [GLOBAL](GLOBAL.md) 的 $O_{B,H}(L^{-3/2})$ 估计，小段之外仍满足原导数界。于是
\[
 \sup_{|c|\le K}
 |(-1)^{R+1}g_R^*((R+ck)/b)-U_H(c)|\to0 .
\]
[REVERSE](REVERSE.md) 保证固定紧段上有严格余量。

其他各片的控制与 [GLOBAL](GLOBAL.md) 相同，$\pi$ 端驻相余项最多 $O_{B,H}((R\delta)^{-1})$。这证明 (43)，也证明全实轴积分在两端绝对可积，给出闭带有限谱测度。

## 任意指定样本与极限

对 $|d_n|\le 2T$ 采用 [RADIUS 式 (5)](RADIUS.md) 的精确补矩，只将其中 $M_R$ 替换为上面的新乘子。由 (42)、(43)，任意目标均可插值的半径满足
\[
 t_R\ \ge\
 \frac{T M_R(-q)(1-O_{B,H}(R^{-1}))}
 {(\sum_{n\le R}\pi_n)(1+O_{B,H}(R^{-1/2}))}
 =T\left(1+\frac{h\gamma}{2k}+o_{B,H}(k^{-1})\right).
\]
其中 $O$ 在分式中取非负上界，且 $M_R(-q)>0$ 对充分大 R 成立。已补齐有限窗所有矩，无需对输入二次归一。因 $2k/h=R^{1/3}/h^{1/3}$，下极限至少为 $\gamma$。

最后先取达到 (40) 的 f，固定任意逼近精度，以 [REVERSE](REVERSE.md) 取 $\gamma\ge\Gamma-\varepsilon$，在固定滤波器下令 R 趋于无穷，最后令 $\varepsilon\downarrow0$。结合 $t_R\le T_R$ 及 [AIRY](AIRY.md)、[PRODUCT](PRODUCT.md) 的上界，得到 (41)。
