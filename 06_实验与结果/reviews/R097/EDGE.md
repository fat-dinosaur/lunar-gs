# R097　直接删去端点因子的反例

这是对 R088 CARRIER (9) 一种简化的反例。原文先固定正则化参数，并未犯这个错误。以下为现有推导记录，未再独立复审。[edge.py](edge.py) 的纯有理数夹逼已在 py312 单线程运行通过。

取 $A(z)=O(z)H_R(z)$，其中 $O$ 如 CARRIER 第三节，$H_R=1$，或取 $H_R=\pm1/B_q$ 考察极端主部。也可在这两例上乘 $G_{\rho_R}$，其中 $1-\rho_R=o(R^{-1/3})$。记相应实奇场为 $g_R^*$。取
\[
 c=14/5,\quad k=(Rh^2/8)^{1/3},\quad x_R=(R+c k)/b .
\]
则
\[
 \liminf\|g_R^*\|_\infty\ \ge\
 |U(c)|,\qquad
 U(c)=\pi^{-1/2}\int_0^\infty t^{1/2}\sin(ct-t^3/3+3\pi/4)\,dt,
\]
而 $-1.0989171<U(14/5)<-1.0989168$。因此单凭内段驻相值为 1 不足以保证全域合格。

## 局部平均

在 $[x_R-\pi/B,x_R+\pi/B]$ 取均值，乘 $(-1)^R$。这给 CARRIER (9) 的频率振幅乘上 $\operatorname{sinc}(\pi\omega/B)$，其中 $\operatorname{sinc}(v)=\sin(v)/v$。直接化简
\[
 \frac{O(e^{i\theta})}{\sin\omega}=
 \frac{\sqrt\pi h}{2d(\theta)}\sqrt{\tan(\theta/2)}\,
 e^{i(\theta/2-3\pi/4)},\qquad 0<\theta<\pi .
\]
靠 $\pi$ 端 sinc 因子为 $O((\pi-\theta)^2)$，故乘积振幅有界且总变差有界。靠零端的模为 $\sqrt\pi h\sqrt\theta/(2\sqrt2)$ 的首阶。所选 $H_R$ 一致有界，每个端点二进片上变差有界，因 $|(1-\rho z^2)^{-1}|\lesssim[(1-\rho)+|\sin\theta|]^{-1}$，对商求导即得。

展开乘积后相位为 $x_R\omega\pm R\theta$，前因子 $\sqrt R/\pi$。加号支全段及减号支远离零的任一固定段由单调一阶导使贡献趋零。对减号支，$\theta=t/k$ 时
\[
 \omega=b\theta-bh^2\theta^3/24+O_B(\theta^5),\qquad
 x_R\omega-R\theta\to ct-t^3/3 .
\]
在每个固定 $t>0$，$H_R(e^{it/k})$ 趋于所选符号，因为 $B_q(1)=1$，快速退去的正则化因子也趋于 1。先限 $0<t<M$ 用支配收敛，前因子结合振幅给 $t^{1/2}/\sqrt\pi$。从 $M/k$ 到固定小角度的片 $\theta\asymp u$ 上，M 足够大时减号相位导数模至少 $c_B R u^2$，振幅与片内变差为 $O_B(\sqrt u)$。故含前因子的片贡献为 $O_B(R^{-1/2}u^{-3/2})$，求和得 $O_B(M^{-3/2})$。令 $M\to\infty$，局部平均极限为所选符号乘 $U(c)$，给出范数下界。

## 有理核验

将指数积分路径旋转到 $-\pi/6$，三次指数在连接圆弧使尾项趋零，因转角 $\alpha\in[0,\pi/6]$ 时模为 $\exp(c r\sin\alpha-r^3\sin(3\alpha)/3)$，圆弧积分 $O(r^{-3/2})$。得到
\[
 \sqrt\pi\, U(c)=\Re\int_0^\infty
 t^{1/2} e^{-t^3/3}\exp(c e^{i\pi/3}t)\,dt .
\]
在 $[0,4]$ 分别取 112、72 次 Taylor 多项式。误差由 $22^{113}/113!$ 与 $729\cdot12^{73}/73!$ 控制，第二指数实部至多 $5.6$，模的上界可用 $3^6$。乘积逐项积分只需 $\int_0^4t^{j+1/2}\,dt=16\cdot4^j/(2j+3)$ 及有理值 $\cos(j\pi/3)$。尾段用 $t^{1/2}\le t$ 和 $-t^3/3+ct/2\le-15-14(t-4)$ 控制。程序用 Machin 公式和交错级数夹逼 $\pi$，整数平方根向外取整。

运行输出为 `Certified: -1.0989171 < U(14/5) < -1.0989168`。该反例只排除上述具体构造，不能据此否定阈值上的其他精确补偿或推出最优亏损速度。
