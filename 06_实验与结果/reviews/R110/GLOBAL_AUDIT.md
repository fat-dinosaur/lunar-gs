# R110　全实轴引理复核与余量的精确阶

对象为 `git show 0bb2f10:06_实验与结果/reviews/R103/GLOBAL.md`，按追加要求读取该公开证明。下用其 (1)–(7) 的记号。只需 [TRANSFER](../R103/TRANSFER.md) 的两个输入，即每个紧 c 段上 $|U_H|$ 有严格余量，且 $|H(in)|\le 1-0.7/n^2$ 对 $n\ge10$ 成立。下文以这两条为前提，整数部分另审。$B$ 始终固定在 $(0,\pi)$，$R$ 取整数趋于无穷。

**结论。** 未发现使 GLOBAL (4) 失效的错误。原式允许超额 $O_B(R^{-1/2})$，已经小于 (2) 的增益。还可确定原始场的精确首项亏损
\[
 1-\|g_R^*\|_\infty
 =(\sqrt{3a_*}+o_B(1))\,\frac{\delta}{k},
 \qquad a_*=\frac{472}{625}.
 \tag{A}
\]
这是 $R^{-5/6}$ 阶。对同一个 R 可统一覆盖所有 x，随 R 没有固定正余量。它与在 $-q$ 归一化后另外获得的 $R^{-1/3}$ 阶余量应分开。

## 1　解析性、频带、方向

$C(e^{i\theta})=-i\tan(\theta/2)$，在右半平面 H 没有极点。在 $z=-1$ 附近用 $C^{-1}$（这里指倒数）作局部坐标，$H(2k C)=1+O(C^{-1})$，$L_\delta$ 有六阶零。$B_q$ 在盘内只有 $-q$ 一个单零，乘 $z+q$ 后闭盘连续。$C(-q)=1/h$，于是
\[
 M_R(-q)=1+\frac{h}{50 k}-\frac{6\delta}{h}+O_B(k^{-2}).
\]
代入 $k=h^{2/3}R^{1/3}/2$ 得原式 (2)。这是内点处的值，不能当成边界一致界，事实上 $H(0)>1$。

用 $1-e^{i\theta}=2\sin(\theta/2)e^{i(\theta/2-\pi/2)}$、
$1+e^{i\theta}=2\cos(\theta/2)e^{i\theta/2}$ 及 $\sin\omega=2b\sin(\theta/2)d$ 得 (5)。设 $t=\tan(\theta/2)$。每阶 $(t\partial_t)^j H(-2ikt)$ 一致有界，每阶 $(t\partial_t)^j(1-i\delta t)^{-6}$ 的模至多 $C_j(1+\delta t)^{-6}$。因为 $|t^{(\ell)}(\theta)|/t=O_\ell(s^{-\ell})$，其中 s 是到端点的片宽，且 $B_q^{-1}$ 在圆上光滑，得到 (6)，包括 $k\theta\asymp1$ 和 $\pi-\theta\asymp\delta$。因此 $\int|a_R|<\infty$，映射 $\theta\mapsto\pm\omega$ 推出有限谱测度，导数也可逐次积分。实奇性允许只看 $x\ge0$。展开实部时减号支必须共轭，(7) 的因子和符号无误。

## 2　驻相与非驻片的常数是否随驻点漂移

记缩放坐标 $y=(\theta-\alpha)/s$。在驻点截断支撑内，
\[
 \psi(y)=[\Phi_-(\alpha+sy)-\Phi_-(\alpha)]/\Lambda,\qquad
 Y=y\sqrt{2\int_0^1(1-r)(-\psi''(ry))\,dr}.
\]
若 $-C\le\psi''\le-c<0$，则 $Y^2=-2\psi$，$Y'=-\psi'/Y$ 有双边正界，在零点连续延拓。更高导数由积分式给出。变换后振幅除 D 的固定阶导数一致有界、支撑一致紧。带因子 $e^{-\epsilon Y^2}$ 做 Gaussian 积分再令 $\epsilon\downarrow0$，Fourier 变换按四次分部积分有 $C(1+|\xi|)^{-4}$ 界，故用 $|e^{i\xi^2/(2\Lambda)}-1|\le\xi^2/(2\Lambda)$ 的误差一致可积。这给 GLOBAL (9) 的 $O_B(\sqrt R sD\Lambda^{-3/2})$。归一化系数代回为
\[
 \frac{2R}{\pi x|\omega''|}\frac{\pi h^2 t}{4d^2}
 =\frac{h^2t\omega'}{2d^2|\omega''|}=1.
\]
这是去掉乘子后主项模的平方。各片具体量级如下，固定内段避开两端。

| 驻点区间 | $s$ | $D$ | $\Lambda$ | 驻点截断内的余项 |
|---|---:|---:|---:|---:|
| 固定内段 | 固定小常数 | 1 | R | $O_B(R^{-1})$ |
| 靠零，$k\alpha$ 足够大 | $\alpha$ | $\sqrt\alpha$ | $R\alpha^3$ | $O_B((R\alpha^3)^{-1})$ |
| 靠 $\pi$，$v=\pi-\alpha$ 且 $Rv\ge1$ | $v$ | $m(v)/\sqrt v$ | $Rv$ | $O_B(m(v)/(Rv))$ |

靠零用 $x\asymp_B R$、$-\omega''\asymp_B\alpha$，靠 $\pi$ 用 $x\asymp_B R/v$、$-\omega''\asymp_B1$，三阶以上按 $xs^j$ 控制。$Rv<1$ 时直接取 $O_B(\sqrt{Rv}\,m(v))$，至多 $O_B((R\delta)^{-6})$。原证明在 $\Lambda$ 小时没有冒用驻相。

非驻片用紧支撑单位分解。若相位缩放后一阶导模 $\gtrsim\Lambda$，二到 $N+1$ 阶为 $O(\Lambda)$，对 $e^{i\Phi}$ 移走 N 次导数，得 $C_N\sqrt R\,sD(1+\Lambda)^{-N}$。只在振幅及其导数的支撑要求这些界。驻点外截断若在某片有导数，则该片与驻点片同尺度，故不引入额外 R 因子。

- 高频端两支的非驻部分可取 $\Lambda=w(R+xw)$。对减号支，若驻点也在高频端，截断外有 $|(\pi-\theta)-v|\gtrsim w+v$，积分 $-\omega''\asymp_B1$ 得所需下界。若驻点远离该端或不存在，缩窄端段使 $x\omega'\le R/2$。高阶缩放导数 $O_B(xw^2)$ 包括第四阶。取 $N=2$ 得原 (10)。为证 (A)，取 $N=3$，
\[
 \sum_w\sqrt{Rw}\,m(w)(1+Rw)^{-3}
 \le C(R\delta)^{-5/2}=C R^{-5/4}.
\]
两侧几何级数指数分别为 $6-5/2$、$-5/2$。
- 零端加号支，或驻点远离零的减号支，可取 $\Lambda=u(R+x)$，因 $\omega'$ 与 $\omega'(\alpha)$ 隔开。用 $\sum_u u^{3/2}(1+Au)^{-2}\le C A^{-3/2}$（在 $1/A$ 分开求和）即原 (11)。固定内段远离驻点的片同理由 $\Lambda=R+x$ 得 $O_B(R^{-3/2})$。高频驻点趋端时仍有该界，因为支撑与驻点相隔固定距离。
- $bx<R$ 时零端减号取 $\Lambda=u(R-bx+xu^2)$。先用完整尺度分部，再在分母中丢掉正项，得到 $O_B(|c|^{-3/2})$。$0<\alpha<\eta$ 时 $c\asymp_B(k\alpha)^2$，驻点截断外由 $\int|\omega''|$ 得 $|\Phi_-'|\gtrsim_B R(u^2+\alpha^2)$。用 $\Lambda=Ru(u^2+\alpha^2)$ 再简化得 $O_B((R\alpha^3)^{-1})$。不能先丢掉 $Ru^3$ 再声称缩放后高阶导数由 $R\alpha^2u$ 一致控制。

## 3　换极限的顺序

先固定小 $\eta$，再选固定 K 足够大。$c<-K$ 的模可压至 $1/2$。零端 $c>K$ 的驻点有 $n=2k\tan(\alpha/2)\asymp k\alpha$。原余项与 $0.7/n^2$ 之比为 $O_B((k\alpha)^{-1})$，增大 K 后可留下一半的缺口，其余 $O_B(R^{-3/4})$ 一致小于缺口量级 $R^{-2/3}$。

只在 $|c|\le K$ 查收敛。固定 L，在 $0\le t\le L$ 令 $\theta=t/k$，则相位误差 $O_{B,K,L}(k^{-2})$，因 $R h^2/(24k^3)=1/3$。振幅中 $2k\tan(t/(2k))=t+O_L(k^{-2})$，$B_q(1)=1$，$\sqrt R h/(2\sqrt{2} k^{3/2})=1$。共轭支含 $-e^{3\pi i/4}H(it)$，与原式符号一致。$L\gg_B1+\sqrt K$ 时 $u\gtrsim L/k$ 上零端减号相位一阶导有 $c_B Ru^2$ 下界，硬切首片后按总变差积分，得尾 $O_B(\sqrt R R^{-1}(k/L)^{3/2})=O_B(L^{-3/2})$。极限积分同阶。先对固定 K、L 取 R 上极限，再令 L 趋于无穷。用紧段严格缺口吸收这一项，不要求 K 随 R 增长。这也包含 $bx=R$。

至此原 (4) 成立。若仅用原 (10)，误差 $O_B(R^{-3/4})$ 尚大于式 (A) 的候选缺口，下面用加强版。

## 4　高频端决定实际亏损

固定内段的缺口至少是 $c_B R^{-2/3}$，其余项小于此阶。零端由上一节也有这个下界。唯有 $v=\pi-\alpha$ 小时可更接近 1。设 $t=\cot(v/2)$，$n=2kt$。$Rv\ge1$ 时
\[
 1-|M_R(e^{i\alpha})|\ \gtrsim_B\
 E(v):=v^2/k^2+\min\{1,\delta^2/v^2\}.
\]
这由两因子模均不超过 1、$|L_\delta|=(1+\delta^2t^2)^{-3}$ 及虚轴界得到。$v\le\delta$ 有固定损失，驻相余项至多 $O_B((R\delta)^{-1})$。$v\ge\delta$ 时
\[
 \frac{1/(Rv)}{E(v)}
 =\frac{v}{1+v^4/(k\delta)^2}
 =O(\sqrt{k\delta})=o(1).
\]
其他片的总误差 $O_B(R^{-1}+R^{-5/4})=o_B(\delta/k)$。故只有 $v\asymp_B\sqrt{k\delta}$ 才可能在 $O_B(\delta/k)$ 内逼近 1。更严格地，任意沿子列满足该逼近的点必有 $E(v)=O_B(\delta/k)$，从两项分别得到该尺度的双边界。

在此尺度上一致展开
\[
 H(in)=1-\frac{0.04i}{n}+\frac{0.04(0.6)-0.78}{n^2}+O(n^{-3}),
 \qquad |H(in)|=1-\frac{a_*}{n^2}+O(n^{-4}).
\]
模平方为 $1/n$ 的偶解析函数。$a_*=0.78-0.024-0.04^2/2$。因此
\[
 1-|M_R|=\frac{a_*}{4k^2 t^2}+3\delta^2 t^2+o_B(\delta/k)
 \ge\sqrt{3a_*}\,\delta/k+o_B(\delta/k).
\]
要达到该首项，取 $t_*^2=\sqrt{a_*/12}/(k\delta)$，$\alpha_*=2\arctan t_*$，$x_*=R/\omega'(\alpha_*)$。可在 $x_*$ 右侧长 $4\pi/B$ 的区间选点令驻相主项纯虚。事实上 $d\alpha/dx=\omega'/(x|\omega''|)=O_B(v^2/R)$，$\partial_\alpha\arg a_R=O_B(1/v)$ 由 (6) 与 $|a_R|\asymp_B v^{-1/2}$ 得到。主项相位导数为 $\omega(\alpha)+O_B(v/R)\to B>0$，故能取到该相位，且 $t/t_*\to1$。其余支及驻点余项均为 $o_B(\delta/k)$，取得匹配下界，证毕。这个常数只描述 (3) 给定构造，不能推出一切可行场的最优亏损。
