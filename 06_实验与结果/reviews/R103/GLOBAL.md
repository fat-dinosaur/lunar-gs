# R103　从转折层到全实轴的有限窗构造

沿用 [R088 截面](../R088/CARRIER.md) 的实奇模型，固定 $0<B<\pi$，记
\[
 b=\sin(B/2),\quad h=\cos(B/2),\quad q=\tan^2(B/4),\quad
 d(\theta)=\sqrt{1-b^2\sin^2(\theta/2)},\quad
 \omega(\theta)=2\arcsin(b\sin(\theta/2)).
\]
以下常数允许依赖 B。令 $R$ 为正整数，
\[
 k=(Rh^2/8)^{1/3},\qquad \delta=R^{-1/2},\qquad
 C(z)=\frac{1-z}{1+z},\quad L_\delta(z)=(1+\delta C(z))^{-6}.
\]
取 [TRANSFER](TRANSFER.md) 的实有理函数 H。令
\[
 \begin{split}
 O(z)&=\frac{\sqrt\pi\,b h}{2}(1-z)^{3/2}(1+z)^{-1/2},
 &B_q(z)&=\frac{z+q}{1+qz},\\
 M_R(z)&=H(2k C(z))L_\delta(z),
 &\mathcal A_R(z)&=-\frac{O(z)}{B_q(z)}M_R(z).
 \end{split} \tag{1}
\]
幂在 $z=0$ 处取正值。$C$ 将单位盘送入右半平面，故 $M_R$ 在闭盘解析，$-1$ 处去奇延拓后有六阶零。$O$ 含半整数幂，$(z+q)\mathcal A_R$ 在闭盘连续、内部解析。由 $C(-q)=1/h$ 有
\[
 M_R(-q)=1+\frac{h}{50 k}+O_B(R^{-1/2})
 =1+\frac{h^{1/3}}{25}R^{-1/3}+O_B(R^{-1/2}). \tag{2}
\]

**引理。** 取
\[
 g_R^*(x)=\frac{2(-1)^R\sqrt R}{\pi}
 \int_0^\pi\frac{\sin(x\omega(\theta))}{\sin\omega(\theta)}
    \Re\{e^{iR\theta}\mathcal A_R(e^{i\theta})\}\,d\theta .
 \tag{3}
\]
这是实奇函数，分布谱包含于闭带 $[-B,B]$，而且
\[
 \|g_R^*\|_{L^\infty(\mathbb R)}\le1+O_B(R^{-1/2}). \tag{4}
\]
式 (2) 的盘内增益比 (4) 的可能超额大一个渐近量级。下文只证明全域界，样本尚待精确补齐。

## 局部振荡估计的尺度

记 $a_R(\theta)=\mathcal A_R(e^{i\theta})/\sin\omega(\theta)$。由
\[
 \frac{O(e^{i\theta})}{\sin\omega(\theta)}
 =\frac{\sqrt\pi h}{2d(\theta)}\sqrt{\tan(\theta/2)}
   e^{i(\theta/2-3\pi/4)},\qquad 0<\theta<\pi, \tag{5}
\]
以及 $C(e^{i\theta})=-i\tan(\theta/2)$，对每一固定非负整数 j 得
\[
 |\partial_\theta^j a_R(\theta)|\le C_{B,j}
 \begin{cases}
 u^{1/2-j},&\theta\asymp u\text{ 靠零},\\
 w^{-1/2-j}m(w),&\pi-\theta\asymp w\text{ 靠 }\pi,
 \end{cases}
 \quad m(w)=\min\{1,(w/\delta)^6\}. \tag{6}
\]
在固定内紧段有 $O_{B,j}(1)$ 界。确实，$\tan(\theta/2)$ 在两端以相应片宽缩放后，函数与任一固定阶导数分别为 $O(u)$ 或 $O(1/w)$，函数模又有对应下界。对 $(a+i t)^{-l}$ 和 $(1+i t)^{-6}$ 逐项用链式法则即可，前者 $a=3/5$。因 (6) 在 $j=0$ 时给出可积上界，(3) 直接给出有限正弦谱测度，包含端点而无额外点质量。

只需 $x\ge0$。式 (3) 为 $(-1)^R$ 乘下式的虚部，
\[
 \frac{\sqrt R}{\pi}\int_0^\pi
 \bigl[e^{i\Phi_+}a_R+e^{i\Phi_-}\overline{a_R}\bigr]\,d\theta,
 \qquad \Phi_\pm=x\omega(\theta)\pm R\theta . \tag{7}
\]
使用光滑分片，端段按距离二进制缩放，截断函数在缩放变量上的各阶导数一致有界。下述两个估计均包括 $\sqrt R/\pi$ 前因子。

1. 片宽为 $s$，振幅及其缩放导数至二阶模不超过 $D$。若缩放后相位一阶导模至少 $c\Lambda$、二三阶导模至多 $C\Lambda$，则该片至多
\[
 C\sqrt R\,sD(1+\Lambda)^{-2}. \tag{8}
\]
$\Lambda\le1$ 用绝对值，其余分部积分两次。片宽取本片离端点的距离量级时，可令各片紧支撑在开区间 $(0,\pi)$ 内。

2. 在唯一驻点 $\alpha$ 的邻域取缩放宽度 $s$ 和光滑截断，截断在驻点附近为 1。若 $\Lambda\ge1$，缩放后 $\Phi_-/\Lambda$ 的二阶导负且模与 1 同阶，高阶导数一致有界，振幅的缩放导数各固定阶都为 $O(D)$，则该片为
\[
 \frac{\sqrt R}{\pi}
 \sqrt{\frac{2\pi}{x|\omega''(\alpha)|}}\,
 e^{i\Phi_-(\alpha)-i\pi/4}\overline{a_R(\alpha)}
 +O_B(\sqrt R\,sD\,\Lambda^{-3/2}). \tag{9}
\]
将缩放后的相位与驻值之差写成 $-\Lambda y^2/2$。带符号平方根的导数上下界由二阶导给出，更高阶由积分余项给出。变换后振幅除以 D 有一致的各阶光滑界和紧支撑。对其 Fourier 展开，振荡高斯乘子与首项之比为 $e^{i\zeta^2/(2\Lambda)}$，差的模至多 $\zeta^2/(2\Lambda)$，乘变换模可积，给出所列余项。由
\[
 \omega'=\frac{b\cos(\theta/2)}{d(\theta)},\qquad
 -\omega''=\frac{bh^2\sin(\theta/2)}{2d(\theta)^3},\qquad
 x\omega'(\alpha)=R
\]
代回 (5)，式 (9) 首项模恰为 $|M_R(e^{i\alpha})|$。

## 固定内角和高频端

取足够小的常数 $\eta>0$。当 $b x>R$，驻点 $\alpha$ 是唯一的。先处理 $\eta\le\alpha\le\pi-\eta$ 及 $\pi-\eta<\alpha<\pi$。同时列出其他情形也会用到的非驻片界。

靠 $\pi$ 写 $w\asymp\pi-\theta$，有 $\omega'\asymp w$。加号支总可用 (8) 取 $\Lambda=w(R+xw)$。减号支仅需排除靠近驻点的一小段即可同样估计。具体地，若 $\alpha\le\pi-\eta$ 或无驻点，选端段足够窄，使 $x\omega'\le R/2$。若 $v=\pi-\alpha<\eta$，在 $|(\pi-\theta)-v|\le v/4$ 取值为 1、在 $|(\pi-\theta)-v|\ge v/2$ 取值为 0 的光滑驻点截断。其余部分由 $-\omega''\asymp1$ 得 $|x\omega'-R|\gtrsim x(w+v)\asymp xw+R$，此时端段可取宽 $3\eta$。缩放后二三阶相位导数均为 $O(xw^2)$。故非驻部分总贡献至多
\[
 C\sum_{w\ {\rm dyadic}}\sqrt{Rw}\,m(w)(1+Rw)^{-2}
 \le C (R\delta)^{-3/2}. \tag{10}
\]
末步用 $(1+Rw)^{-2}\le (Rw)^{-2}$ 并在 $\delta$ 两侧求几何和。

靠零的加号支总可取 $\Lambda=u(R+x)$。若 $\alpha\ge\eta$，足够窄的零端减号支亦可如此估计，因 $\omega'(\theta)-\omega'(\alpha)$ 有固定正下界。总界为
\[
 C\sqrt R\sum_{u\ {\rm dyadic}}u^{3/2}(1+(R+x)u)^{-2}
 \le C\sqrt R(R+x)^{-3/2}\le C/R . \tag{11}
\]
固定内段避开驻点固定距离后，两支相应非驻部分可用 $\Lambda=R+x$，得 $O_B(R^{-3/2})$。当 $\alpha>\pi-\eta$，这里的固定内段终止于 $\pi-2\eta$，因而该估计即使 $x/R\to\infty$ 仍成立。

对固定内角 $\eta\le\alpha\le\pi-\eta$，式 (9) 取固定小宽度与 $\Lambda=R$ 给 $O_B(R^{-1})$ 余项。对 $v=\pi-\alpha<\eta$，取 $s=v,\ D=v^{-1/2}m(v),\ \Lambda=Rv$。若 $Rv\ge1$，式 (9) 给
\[
 O_B\bigl(m(v)/(Rv)\bigr)=O_B((R\delta)^{-1}).
\]
若 $Rv<1$，直接用绝对值给 $O_B(\sqrt{Rv}\,m(v))=O_B((R\delta)^{-6})$。这两种角域中 $2k\tan(\alpha/2)\ge10$ 对充分大 R 成立，[TRANSFER](TRANSFER.md) 的虚轴界给 $|M_R(e^{i\alpha})|\le1$。合并 (10)、(11)，得到 (4) 在这些 x 上成立。

## 零端、转折层及两侧

余下为无驻点或 $0<\alpha<\eta$ 的情形，此时 $x=O_B(R)$。取零端截断在 $[0,2\eta]$ 为 1，支撑于 $[0,3\eta)$。固定内段及 $\pi$ 端减号支仍有 (10) 和固定内段的非驻界，加号支仍有 (10)、(11)。它们合计 $O_B(R^{-3/4})$。令 $c=(bx-R)/k$。

**转折前。** $c<0$ 时令 $d_0=R-bx$。零端减号支有
$|\Phi_-'|\asymp d_0+x u^2$，相位缩放后高阶导数为 $O_B(xu^3)$，故 (8) 给
\[
 C_B\sqrt R\sum_u u^{3/2}(1+d_0 u)^{-2}
 \le C_B\sqrt R\,d_0^{-3/2}=O_B(|c|^{-3/2}).
\]
因此足够大的固定 $K$ 下，$c<-K$ 时总模小于 1。

**转折后。** $c>0$ 时 $bx-R\asymp_B R\alpha^2$，即 $c\asymp_B(k\alpha)^2$。令 $c>K$，K 可继续增大。驻点截断取在 $|\theta-\alpha|\le\alpha/4$ 为 1，支撑在 $|\theta-\alpha|<\alpha/2$。式 (9) 中 $s=\alpha,\ D=\alpha^{1/2},\ \Lambda=R\alpha^3$，故余项为 $O_B((R\alpha^3)^{-1})$。这里二阶导的尺度来自 $-\omega''(\theta)\asymp_B\theta$，三阶及更高阶在缩放后满足同一上界。驻点截断外，
\[
 |\Phi_-'|\gtrsim_B R(u^2+\alpha^2)
\]
由对 $-\omega''$ 积分可得。缩放后高阶相位导数为 $O_B(Ru^3)$。非驻零端片按 (8) 的和至多
\[
 C_B\sqrt R\sum_u u^{3/2}(1+R\alpha^2 u)^{-2}
 \le C_B/(R\alpha^3).
\]
对 $n=2k\tan(\alpha/2)\asymp k\alpha$，K 足够大时 $n\ge10$。所以除已列出的 $O_B(R^{-3/4})$ 外，(7) 的模至多
\[
 1-\frac{0.7}{n^2}+\frac{C_B}{R\alpha^3}
 \le 1-\frac{c_B}{(k\alpha)^2}+\frac{C'_B}{(k\alpha)^3}\le1.
\]
这里 $c_B>0$。最后一步只需再增大 K 一次。

**固定转折层。** 固定上述 K。当 $|c|\le K$ 时，零端减号支在 $\theta=t/k$ 下有
\[
 x\omega-R\theta=ct-t^3/3+o(1),\qquad
 \frac{\sqrt R}{\pi k}\overline{a_R(t/k)}
 \longrightarrow-\frac{t^{1/2}}{\sqrt\pi}e^{3\pi i/4}H(it).
\]
前式用 $\omega=b\theta-bh^2\theta^3/24+O_B(\theta^5)$。后式须用共轭支，因 $C(e^{-i\theta})=i\tan(\theta/2)$。两式在每个固定 $0\le t\le L$ 一致成立，前式还对 $|c|\le K$ 一致。

对 $u\gtrsim L/k$，L 充分大时 $|\Phi_-'|\gtrsim_B Ru^2$。在 $\theta=L/k$ 处可硬切，按单调一阶导积分估计并用 (6)，每片至多 $C_B\sqrt R\,u^{1/2}/(Ru^2)$，和为 $O_B(L^{-3/2})$。极限积分的尾也由同样的单调一阶导估计给 $O(L^{-3/2})$，因为 $t^{1/2}H(it)$ 在 $t\asymp L$ 的模及片内变差为 $O(\sqrt L)$。这证明
\[
 \sup_{|c|\le K}\left|
  (-1)^{R+1}g_R^*((R+ck)/b)-U_H(c)\right|\to0.
\]
[TRANSFER 式 (1)](TRANSFER.md) 给每个固定 K 上的严格余量。取 R 足够大即得这一段模小于 1。这里无需局部平均，$\pi$ 端的贡献已在 (10) 控制。至此三段覆盖全部实轴，引理得证。
