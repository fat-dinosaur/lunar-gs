# R103　半轴极值的整函数插值与通用上界

沿用 [AIRY](AIRY.md) 的 Fourier 约定、$\mathcal F,W,H_f$。本页的解析论证独立于有限窗。记
\[
 p=2/3,\qquad A=(3\pi/2)^{2/3},\quad c_n=A n^{2/3}\ (n\ge1),
 \quad D=(3/4)^{1/3},\quad
 Z=\lim_{N\to\infty}\left(\sum_{n=1}^N n^{-p}-3N^{1/3}\right).
\]
这里 p 为指数，与前一阶段的密度无关。定义整函数
\[
 \Pi(z)=e^{-Zz/A}\prod_{n\ge1}(1-z/c_n)e^{z/c_n} .\tag{12}
\]
级数 $\sum c_n^{-2}$ 收敛，故该乘积在紧集上一致收敛。

**定理。** 对每个 $f\in\mathcal F$，其标准整函数代表存在，且扩充实数极限
\[
 \begin{split}
 J(f)&=\lim_{s\to+\infty}s(H_f(s)-1)\\
 &=2D f(0)+\frac ZA
       +\sum_{n\ge1}\frac{2D f(c_n)/\Pi'(c_n)-1}{c_n}
 \ \in[-\infty,\infty)
 \end{split}\tag{13}
\]
存在。求和项均非正。$J$ 在 $\mathcal F$ 上达到最大值，且
\[
 \max_{f\in\mathcal F} J(f)<0.49 . \tag{14}
\]
结合 [AIRY 式 (3)](AIRY.md) 及 [RADIUS](RADIUS.md)，以 R102 局部载波估计为输入，得到
\[
 \frac1{25}\le
 \liminf_R\frac{R^{1/3}(t_R/T-1)}{h^{1/3}}
 \le
 \limsup_R\frac{R^{1/3}(T_R/T-1)}{h^{1/3}}
 \le\max_{\mathcal F} J\ <\ 0.49. \tag{15}
\]
(15) 本身只给上界。[LIMIT](LIMIT.md) 另证反向可达和有限窗极限。

## 1　整函数延拓和 Laplace 变换

取
\[
 \operatorname{Ai}(v)=\int_{\mathbb R}
       e^{(a+it)^3/3-v(a+it)}\,\frac{dt}{2\pi},\qquad a>0 .
\]
横向连接段高斯衰减，故与 a 无关。在实轴上
$e^{av}\operatorname{Ai}(v)$ 是高斯衰减光滑函数 $e^{(a+it)^3/3}$ 的 Fourier 变换除以 $2\pi$。令 $a\downarrow0$，先在任意紧支测试上取极限，得 $\widehat{\operatorname{Ai}}(t)=e^{it^3/3}$（将积分变量反号）。下面的多项式界亦使其为温和分布。

记 $r=\operatorname{Re}\sqrt v\ge0$ 取主支，在负实轴两侧所得实部相同。对每个固定 j，
\[
 |\operatorname{Ai}^{(j)}(v)|\le C_j(1+|v|)^{N_j}
             e^{-(2/3)\operatorname{Re}v^{3/2}} .\tag{16}
\]
确实，垂线上指数实部的最大值为
$a^3/3-a\operatorname{Re}v+(\operatorname{Im}v)^2/(4a)$，偏离最大点的衰减为 $e^{-a(t-t_0)^2}$，$t_0=\operatorname{Im}v/(2a)$。若 $r\ge (1+|v|)^{-1}$，取 $a=r$，最大值恰为 $-(2/3)\operatorname{Re}v^{3/2}$。否则取 $a=(1+|v|)^{-1}$，因 $|\operatorname{Im}v|\le2r\sqrt{|v|}$，最大值与目标指数均为 $O(1)$。高斯各阶矩和 $t_0$ 至多为多项式，故得 (16)。

对 $W$ 如 [AIRY 式 (1)](AIRY.md)，用半轴支撑定义
\[
 f(z)=\sqrt\pi\,\langle W(u),\operatorname{Ai}(u-z)\rangle .\tag{17}
\]
在 $u<0$ 以光滑截断延拓，近零保持不变。由 (16) 在 z 的紧集上一致快速衰减，得到整函数。对实轴紧支测试先积分 z，则内层是 Schwartz 函数（其 Fourier 变换是快速衰减函数乘三次相位），由 (1) 反演得原 f。故在全实轴上 $|f|\le1$。同样，取 $f$ 的弱星收敛序列，则 $\widehat W$ 在温和分布上收敛，(1) 和 (17) 保证极限仍在 $\mathcal F$，且整函数代表逐点收敛。

还需要不带指数损失的全局增长界
\[
 |f(z)|\le C(1+|z|)^N e^{-(2/3)\operatorname{Re}(-z)^{3/2}} . \tag{18}
\]
因 $\partial_u\operatorname{Re}(u-z)^{3/2}=\tfrac32\operatorname{Re}\sqrt{u-z}\ge0$，对 $u\ge0$ 直接用 (16)，而 $u\ge4(1+|z|)$ 时还多出 $e^{-c u^{3/2}}$ 的一致衰减。在负端取支撑于 $u>-(1+|z|)^{-1}$ 的截断，近零仍为 1，其导数只损多项式，指数至多改变 $O(1)$。用 [AIRY 式 (11)](AIRY.md) 即得。

对 $s>0$，取 $a=s$ 的垂线表明 $\int e^{sv}\operatorname{Ai}(v)\,dv=e^{s^3/3}$。将 (17) 乘 $e^{-sc}$ 在 $z=c\in\mathbb R$ 积分，得
\[
 H_f(s)=\frac{e^{-s^3/3}}{\sqrt{\pi s}}
               \int_\mathbb R e^{-sc}f(c)\,dc .\tag{19}
\]
换序可用固定负端截断，在 (11) 的测试范数下，$c\to+\infty$ 时至多多项式增长，$c\to-\infty$ 时有 $e^{-c_0|c|^{3/2}}$ 衰减，由 (16) 即见。

## 2　规范乘积的精确余项

设 $\beta(t)=\{t\}(1-\{t\})/2$，花括号为小数部分。对 $\xi$ 在割平面 $|\arg\xi|<\pi$，置
\[
 E(\xi)=\int_0^\infty\!
 \beta(t)\,pA t^{p-2}
 \frac{(1-p)\xi+A t^p}{(\xi+A t^p)^2}\,dt .
 \tag{20}
\]
则
\[
 \Pi(-\xi)=D\,\xi^{-1/2}
       \exp\{-2\xi^{3/2}/3-E(\xi)\}. \tag{21}
\]
在避开割线的每个闭扇形，$E(\xi)=O(|\xi|^{-1})$，因 $\int_0^\infty \beta(t)t^{p-2}dt<\infty$。

为证 (21)，先取 $\xi>0$。由 (12)
\[
 \partial_\xi\log\Pi(-\xi)=
 \lim_{N\to\infty}\left\{\sum_{n=1}^N
                  \frac1{\xi+A n^p}-\frac{3N^{1/3}}A\right\}.
\]
把和换成从 0 到 N 的积分，极限为 $-\sqrt{\xi}$，可令 $u=A t^p$ 用 $dt=\sqrt u\,du/\pi$。对 $F(t)=(\xi+A t^p)^{-1}$，梯形误差的精确积分为 $\int_0^N\beta F''$，在零端 $tF'(t)\to0$，仍可分部积分。于是
\[
 \partial_\xi\log\Pi(-\xi)
 =-\sqrt\xi-\frac1{2\xi}+\int_0^\infty\beta(t) F''(t)\,dt
 =-\sqrt\xi-\frac1{2\xi}-E'(\xi).
\]
最后一步用 (20) 被积式为 $-\beta(t)\,\partial_t^2\log(\xi+A t^p)$。故 (21) 对某个正常数成立，由解析延拓推广至割平面。

记 $\nu=e^{2\pi i/3}$。三个旋转乘积的线性指数相消，由正弦乘积
\[
 \Pi(z)\Pi(\nu z)\Pi(\nu^2 z)
 =\prod_{n\ge1}(1-z^3/c_n^3)
 =\frac{\sin(2z^{3/2}/3)}{2z^{3/2}/3} . \tag{22}
\]
右端按幂级数理解。取 $z=-r$，$r\to+\infty$，(21) 左侧三个主因子相乘给 $D^3 r^{-3/2}e^{2r^{3/2}/3}$，(22) 右侧首常数为 $3/4$，故 $D=(3/4)^{1/3}$。

在正实零点对 (22) 求导，用 $\operatorname{Re}(c_n e^{i\pi/3})^{3/2}=0$，有
\[
 \Pi'(c_n)=(-1)^n\,2D\,e^{2\operatorname{Re}E(c_n e^{i\pi/3})}.
 \tag{23}
\]
而对 $y=A t^p/c_n$，(20) 中分式实部乘 $c_n$ 为
\[
 Q(y)=\frac{y^3+7y^2/6+y/6+1/6}{(1+y+y^2)^2}.
\]
它在 $y\ge0$ 为正，在 $0\le y\le1$ 至少为 $3/20$。减去 $3/20$ 清分母后，高两次项为 $y^3(7/10-3y/20)\ge0$，余下二次式判别式为负且首系数正。于是只保留 $0<t<1$，
\[
 \operatorname{Re} E(c_n e^{i\pi/3})
 \ge \frac{3p}{20 n^p}\int_0^1\beta(t)t^{p-2}dt
 =\frac{0.045}{n^p}.
\]
特别
\[
 \frac{2D}{|\Pi'(c_n)|}
 \le e^{-0.09/n^p}\le1-\frac{0.085}{n^p}.
 \tag{24}
\]
末式用 $e^{-x}\le1-x+x^2/2$ 在 $0\le x\le0.09$ 上成立。

## 3　沿正轴插值并求极限

记 $F=f/\Pi$、$r_n=f(c_n)/\Pi'(c_n)$。由 (24)，$r_n$ 一致有界。我们证明
\[
 F(z)=f(0)+\sum_{n\ge1}r_n\frac{z}{c_n(z-c_n)} .\tag{25}
\]
右端级数在避开极点的紧集上一致绝对收敛。减去级数后的函数为整函数。为排除额外整函数项，取半径 $R_N=A(N+1/2)^p$ 的圆（这里 $R_N$ 只用于复分析）。圆上一致有
\[
 |\Pi(z)|\ge c R_N^{-1/2}
       \exp\{-(2/3)\operatorname{Re}(-z)^{3/2}\}. \tag{26}
\]
远离正轴，即 $|\arg z|\ge\pi/6$，由 (21) 直接成立。其余扇形内用 (22) 及另外两个因子的 (21)。因 $(-\nu z)^{3/2}+(-\nu^2 z)^{3/2}=0$，它们的乘积模与 $R_N^{-1}$ 同阶。写 $w=2z^{3/2}/3$，则 $|w|=\pi(N+1/2)$。若 $|\operatorname{Im}w|\ge1$，则 $|\sin w|\gtrsim e^{|\operatorname{Im}w|}$。若 $|\operatorname{Im}w|\le1$，则 $\operatorname{Re}w=\pi(N+1/2)+O(N^{-1})$，同一界成立。用 $|\operatorname{Im}w|=-(2/3)\operatorname{Re}(-z)^{3/2}$ 得 (26)。

由 (18)、(26)，F 在这些圆上只有多项式增长。级数在同一圆上的绝对和至多 $C\sqrt{R_N}\log R_N$。事实上 $c_n<R_N/2$ 用 $C/c_n$ 求和，$c_n>2R_N$ 用 $C R_N/c_n^2$，中段用
$|z-c_n|\ge |R_N-c_n|\gtrsim R_N^{-1/2}|N+1/2-n|$。故差函数由 Cauchy 估计是多项式。再取正实点 $z=R_N$，由 $|f|\le1$ 和 (26) 有 $F(R_N)=O(\sqrt{R_N})$，故差多项式只能为常数，代零即得 (25)。

取 $z=-r$，$r\to+\infty$。由第 2 节的对数导数公式，
\[
 \sum_{n\ge1}\frac{r}{c_n(r+c_n)}
   =\sqrt r+\frac ZA+O(r^{-1}).
\]
此处 $E'(r)=O(r^{-2})$ 由扇形估计或直接求导得到。因 $2D r_n-1\le0$，由单调收敛得
\[
 2D F(-r)-\sqrt r\ \longrightarrow\
 J_0=2D f(0)+Z/A+\sum_{n\ge1}\frac{2D r_n-1}{c_n}
 \quad(-\infty\text{ 允许}). \tag{27}
\]
由于 $F(-r)=O(1+\sqrt r)$，(21) 上 $E(r)=O(r^{-1})$，等价地
\[
 \sqrt r\left(2 e^{2r^{3/2}/3} f(-r)-1\right)\to J_0 .\tag{28}
\]

现在用 (19) 恢复 $H_f$。正实半轴的积分贡献至多 $e^{-s^3/3}/(s\sqrt{\pi s})$。负实半轴改写为在 $r>0$ 上按密度
\[
 d\mu_s(r)=\frac1{2\sqrt{\pi s}}
    e^{sr-2r^{3/2}/3-s^3/3}\,dr
\]
积分 $2e^{2r^{3/2}/3}f(-r)$。有
\[
 \int d\mu_s=1+O(s^{-3/2}),\qquad
 \int_{r\ge r_0}\frac{s}{\sqrt r}\,d\mu_s\to1
 \quad(r_0>0).
\]
为看清误差，令 $v=\sqrt r$、$y=\sqrt s\,(v-s)$，则
\[
 d\mu_s=\pi^{-1/2}(1+y/s^{3/2})
       \exp[-y^2(1+2y/(3s^{3/2}))]\,dy,\quad y>-s^{3/2}.
\]
指数中括号至少 $1/3$。与高斯的差由 $C s^{-3/2}(|y|+|y|^3)e^{-y^2/3}$ 控制，另一积分的乘子恰消掉前面的括号。固定有界 r 段的积分指数小。用 (28) 的上下夹逼即得 (13)。当 $J_0=-\infty$，上侧可取任意负常数再令其趋于 $-\infty$，同样成立。

$\mathcal F$ 弱星序列紧，点值按 (17) 连续。(13) 中非正项的部分和递减，故 $J$ 上半连续，能取到最大值。

## 4　用另一个插值基点收紧通用界

在 (25) 改用 $x=A/4$ 的值作基点。此时 $\Pi(x)>0$。由 (13)、(24) 和 $f(x)\le1$，
\[
 \begin{split}
 J(f)&=\frac{2D f(x)}{\Pi(x)}+\frac ZA+
     \sum_{n\ge1}\left(\frac{2D r_n}{c_n-x}-\frac1{c_n}\right)\\
 &\le\frac{2D}{\Pi(x)}+
 \frac1A\left(Z+(1/4-0.085)\sum_{j\ge0}4^{-j}\zeta((2+j)p)\right).
 \end{split}\tag{29}
\]
基点变更的附加和绝对收敛，若 $J(f)=-\infty$ 仍成立。这里 $\zeta(v)=\sum_{n\ge1} n^{-v}$ 只用于 $v>1$。另由 (12)
\[
 -\log\Pi(x)=Z/4+\sum_{l\ge2}\frac{\zeta(lp)}{l4^l}.
\]

为便于单独核验数值界，对 $v=p,2p,3p,4p$，分别记目标和为 $Z,\zeta(2p),\zeta(3p),\zeta(4p)$，均有上界
\[
 \sum_{n=1}^8 n^{-v}+\frac{8^{1-v}}{v-1}
   -\frac{8^{-v}}2+\frac v8\,8^{-1-v}.
\]
这来自第 2 节的梯形误差式，在 $[8,\infty)$ 用 $0\le\beta\le1/8$。前八项和分别小于 $3.6757,2.1314,1.5275,1.2673$，可逐项取 $n^{-v}$ 向上至六位小数并以立方验证。因此
\[
 Z<-2.446,\quad \zeta(2p)<3.61,\quad
 \zeta(3p)<1.65,\quad \zeta(4p)<1.30.
\]
对更高阶用单调性。于是
\[
 -\log\Pi(x)<-2.446/4+3.61/32+1.65/192+1.30/(4\cdot256\cdot0.75)
 <-0.488,
\]
故 $1/\Pi(x)<0.614$，用 $e^{0.488}$ 前六项即可核实。且
$\sum_{j\ge0}4^{-j}\zeta((2+j)p)<3.61+1.65/4+1.30/12<4.131$。
由 $2D<1.818,\ A<2.811$，(29) 给
\[
 J(f)< 1.818\cdot0.614+
 \frac{-2.446+0.165\cdot4.131}{2.811}<0.49.
\]
所有小数在上述界中都是精确有理数。此上界只用部分点值及乘积余项，尚未利用整段限幅的全部信息。
