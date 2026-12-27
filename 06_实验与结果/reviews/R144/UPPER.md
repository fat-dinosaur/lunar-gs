# R144 · 条带上界与负带差

行号按 `3448281`。记 $\ell=\log\log R$，$\kappa=2/\pi$，$\mathcal H(s)=\kappa(\log(1/s)+\gamma+\log8)$。沿用 [R136 的归一化 sinc](../R136/cardinal.tex)。本页固定实数据 $\|d\|_\infty\le1$，所有估计先对该单位球一致，见[总评](README.md)的复化说明。

## 一、上界中实际付了几次频带代价

**[upper.tex](../R136/upper.tex) 第 7–42 行。** 对 $|\Im u|\le v$ 的导数做水平移线。侧边由 $\operatorname{sech}(\Re u)$ 消去，$\int\operatorname{sech}x\,dx=\pi$（全实轴），故 $D_f=\widehat{f'}$ 满足
$$
 |D_f(\xi)|\le\pi H\min(1,e^{b\tan v-v|\xi|}).
$$
这是绝对可积的导数谱。先反演再沿有限实线段积分，只对截去的 $|\xi|>\Omega$ 用 $2/|\xi|$，误差至多
$2He^{b\tan v-\Omega v}/(\Omega v)$。保留的零频附近必须用 $(e^{i\xi u}-1)/(i\xi)$ 的可去值。竖直积分用 $|P'(x+iy)|\le H\Omega e^{\Omega |y|}$。若此处重复使用移线给出的 $e^{b\tan v}$ 会多付一笔代价，稿件已用实轴界。$P$ 的定义对 $f$ 线性，截断区间对称，故实轴共轭可交换。

**第 44–94 行。** 写 $r=x-n$。核对符号及尺度的直接等式是
$$
 \int_0^\sigma (1-s/\sigma)\sin(sr)\,ds
   =\frac{1-\sin(\sigma r)/(\sigma r)}r
$$
（$r=0$ 取零）。故 $G_d-\sin(\pi x)T$ 确为双 sinc 和，$\|\mu\|\le(2R+1)\sigma/(2\pi)$，$\|T'\|\le\sigma\|\mu\|$。向上取整给 $\sigma\le h+b/A$，即使 $\sigma<h$，也有 $|\lambda|\le A(\sigma-h)_+\le b$。令 $k_s$ 表示原稿的频率投影 $\kappa(s)$。$e^{ik_s z}$ 单独支付 $e^{h|\Im z|}$。它不进入条带近似。取 $v=\ell^{-1/4}$ 有
$$
 b\tan v-\Omega v
   =\kappa\left(-\tfrac23\ell^{1/2}+O(\ell^{1/4})\right).
$$
因此误差乘总变差 $O_C(\ell)$ 后仍为 $O_C(\operatorname{poly}(\ell)e^{-c\sqrt\ell})$。下半平面的 $\operatorname{atanh}(z/A)$ 落在半宽 $\pi/2$ 的条带内。逐频积分在紧集有一致可积界，且近似式连续依赖 $\lambda$，故定义解析函数。实数据有 $d\mu(-s)=\overline{d\mu(s)}$（反射测度意义），$\lambda,k_s$ 在 $s\mapsto -s$ 下各自反号，于是 $F$ 在 $(-A,A)$ **精确实值**，$|F(z)|\le K e^{h|\Im z|}$，$K=O_C(\ell^3e^{\ell-\ell^{3/4}})$。估计不要求在割点处有连续延拓。

**第 96–136 行。** 对测试函数 $\varphi\in C_c^\infty((h,\infty))$，在 $z=x-iY$ 处 $e^{-iz\xi}=e^{-ix\xi-Y\xi}$。假设 $\inf\operatorname{supp}\varphi\ge h+c$，移线后的配对模至多 $C_\varphi K(1+Y)^2e^{-cY}$，对负 $h$ 同样有效。固定 $Y$ 先由两次分部积分去掉竖边，边界值由有界收敛配可积衰减取得。于是卷积截到 $[-1,h]$，调制到 $[\pi-1,\pi+h]$，取虚部再并入负频镜像。只用分布谱，闭端原子无须消失。

令 $D=(A-R)/2=R/(2\ell)$。可同时处理下文两种构造。设 $F$ 在实内段近似实值函数 $Z$，一致误差 $e$，实导数界 $L_Z$ 指 $Z$ 的导数，$M_Z$ 是其内段上界。对 $|x|\le R+D$，
$$
 |(\psi*F)(x)-Z(x)|\le e+L_Z\int |y|\psi(y)\,dy
                  +O((K+M_Z)D^{-2}).
$$
在规定整数处由 $F$ 精确实值直接得到 $|W(n)|\le O(KD^{-2})$。若错把一般的 $e=o(1)$ 当成可直接回填的误差，乘 $\log R$ 后可能发散。这是两处证明都需要的实性。现在 $Z=T$，$L_Z=O_C(\ell^2/R)$。$G_{T_RW}$ 的全轴成本至多 $O(\log R\,KD^{-2})$，且 $G_d-W+G_{T_RW}$ 精确插值。外段只有 $O(\log\ell)+K+o(1)=o(\log R)$，对比目标 $\sim\kappa\log R$ 有严格余量。内段可用 $C_N$。由
$$
 \sigma=(h+b/A)(1+O_C(\ell/R)),\qquad
 \frac{\sigma}{h+\kappa\ell/R}=1+O_C(\ell^{-1/4}),
$$
可将上界误差记为 $O_C(\ell^{-1/4})$。只在 $0\le Rh\le C\ell$ 作此比较。

## 二、略欠带宽时的独立验算

**[below.tex](../R136/below.tex) 第 22–64 行。** $t=0$ 用原基数和。否则充分大 $R$ 有 $0<\delta=t/R<\pi/3$。节点 $a\cos(j\pi/m)$ 递减，$u<-a$ 时 $l_{mj}(u)$ 符号为 $(-1)^{m-j}$。把 $(-1)^j$ 插成 $T_m(u/a)$，在 $u=-a$ 用连续性，得绝对行和上界
$$
 \cosh\!\left(m\int_0^\delta \sec s\,ds\right)\le e^{4t}.
$$
正弦项在整数 $k\ne0$ 用 $\sin(k\xi)/\sin\xi=\operatorname{sgn}(k)U_{|k|-1}(\cos\xi)$，故 $m=2R-1$ 正好覆盖，$k=0$ 恒为零。小 $\delta$ 不引入 $1/\delta$ 损失，因为整个比值 $\sin\xi/\sin\xi_{mj}\in[0,1]$。改动的积分长度为 $\delta$，有 $2R+1$ 项，合计 $O(te^{4t})$。节点全在 $[\delta,\pi-\delta]$。实线性 $J$ 在 $|k|\le2R$ 与零延拓一致，频谱合格。

对 $\Delta=Jd-G_d$ 先用带宽 $\pi$ 的整函数增长界。在半边长 $2R+1/2$ 的正方形边界，$|\sin\pi z|\gtrsim e^{\pi|\Im z|}$，内部整数零点全可去。最大模和半径 $R/2$ 的 Cauchy 估计给出所需的 $|V_d|+R|V_d'|$。若把插值次数降为 $R,R-1$ 只修原窗，取 $d_0=1$，其余为零，则在 $k=R+1$ 处余弦插值的原值减替换值为 $2^R\prod_{j=0}^{R}(u-a\cos(j\pi/R))$。在 $-1<u<-a$ 严格同号，积分非零，故商在这个整数有极点。此例表明两倍零填充确在承担解析性工作。

**第 67–86 行。** 为验最慢收敛序列，记 $s=(t+\log\ell)/\ell=v^4\to0$。对 $u=x+iy,\ |y|\le v$，有 $|\tanh u|\le1$，$|\Im\tanh u|\le\tan|y|$，$|\operatorname{sech}u|\le\sec v\operatorname{sech}x$。令 $Z=V_d+T$，$z=A\tanh u$。由上一段及 $\sigma A\le b$，
$$
 |Z(z)|\lesssim te^{4t}+\ell e^{b\tan|y|},\qquad
 A|Z'(z)|\lesssim te^{4t}+\ell^2 e^{b\tan|y|}.
$$
实际微分得
$$
 f'(u)=e^{\delta A\operatorname{sech}u}
 \left[A\operatorname{sech}^2u\,Z'(z)
 -\delta A\operatorname{sech}u\tanh u\,Z(z)\right].
$$
因 $\delta A\sec v\le2t$，可取 $H=O(\ell^2e^{6t})$。两个独立余量分别为
$$
 b\tan v-\Omega v=-\kappa\ell v^2(1+O(v)),\qquad
 \ell-\pi\Omega/2=\ell v .
$$
它们的幅度除以 $t+\log\ell$ 后分别为 $\asymp s^{-1/2}$ 和 $s^{-3/4}$。故实轴近似误差至多 $e^{-c\ell v^2}$，条带成本至多 $e^{\ell-c\ell v}$，对 $t$ 逼近零或 $t/\ell$ 极慢趋零均有效。

**第 88–115 行。** 正支 $S$ 确有
$$
 2((\Re S)^2-y^2)=|A^2-z^2|+A^2-|z|^2\ge0 .
$$
于是 $e^{-\delta S}P$ 在下半平面有衰减 $e^{-\delta|y|}$，上面的频谱证明允许 $h=-\delta$。实内段 $S(A\tanh u)=A\operatorname{sech}u$，抵消正指数且不放大绝对误差。此时 $L_Z=O((te^{4t}+\ell^2)/R)$，$M_Z=O(te^{4t}+\ell)$，$\|J\|=O(\log R)$。此处用 $J(T_RW)$ 回填。$\delta>0$ 时直接补非零的有限基数和会越带。内段
$$
 Jd-W+J(T_RW)=G_d+\sin(\pi x)V_d-\sin(\pi x)(V_d+T)+o(1).
$$
外段成本为 $O(\log\ell+te^{4t})+K+o(1)=o(\log R)$。内段 $\pi/N=(\kappa\ell/R)(1+O(v))$，其余误差均为 $o(v)$，从而临界上界的加性损失至多 $O(v)$。下界由临界单调性取得。取 $t/\ell\to c>0$ 会使 $v$ 不趋零，且 $c\ge1/4$ 时本稿给出的 $te^{4t}$ 界已不足以统一保证外段小量。此处只划出证明的限制。
