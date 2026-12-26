# 圆盘的斜向下界，所有带宽的有界余项

设定同 [R071](../R071/README.md)。固定 $0<B<\pi$，$\epsilon=q^R$，$q=\tan^2(B/4)$。本节证明对 $0<t\le1/2$、任意单位 v 同时有
$$
\boxed{\displaystyle M_R(q^R)/q^R\ge\|v\|_1\log R-C_B .}
\tag{1}
$$
下界仅用任意固定正的小测度总变差预算，常数可依赖此预算。与 R075 的圆盘上界（`5e7f4e9`）合起来，固定 t 或 $t\log R\to\infty$ 时首项系数为 $\|v\|_1$。没有要求 $B\tan(B/2)>2$。

两个思路源于 [R071](../R071/LEADING.md) 的余切积分和 R075 早期的两扇区构造（`0c7a81a`）。直接单变量外推会因切片带宽收窄而失败。这里再用成本给出的全周期界，从邻近周期缝的小区间传播小量。与 R075 后续推导独立得到传播思路后，本文选择割线势函数。为使余项有界，还需斜率 2、平滑余切和高频权重缺额三者配合。

## 1　对偶与目标缺额

反射后设 $v_1,v_2\ge0$。在圆盘 $\mathcal B$ 上取实有符号测度 $\mu$，令
$J(z)=\int \sin(\xi\cdot z)d\mu(\xi)$。共同偶校正为
$-\int \tan(tv\cdot\xi/2)\cos(\xi\cdot z)d\mu(\xi)$。在半亮上加入校正和 $\pm J$，两帧差均为 $2J$，中心真方向导数为 $\int v\cdot\xi\,d\mu$。核传递率在圆盘有正下界，正切因子模至多 1。故取任意足够小的固定总变差上限 $\lambda>0$ 即可反滤波成合法物面。要求每个格点 $|J(n,m)|\le\epsilon$。由 [R071 下界第 3 节](../R071/LOWER.md) 同样的距离对偶，得到
$$
M_R\ge\inf_P \left(\lambda\|v\cdot\xi-P\|_{\infty,\mathcal B}+\epsilon A\right),
\quad
P(x,y)=\sum a_{nm}\sin(nx+my),\quad A=\sum|a_{nm}|.
$$
指标为方窗内非零格点对 $\pm(n,m)$ 各取一个实系数。此后只需考虑 $R$ 充分大且
$$
A\le 2\log R,\qquad \|v\cdot\xi-P\|_{\infty,\mathcal B}\le 2\lambda^{-1}q^R\log R ,
\tag{2}
$$
否则已经够大。把 P 拆成 $P_1=\sum a_{nm}\sin(nx)\cos(my)$ 和 $P_2=\sum a_{nm}\cos(nx)\sin(my)$。分别对另一轴反射取平均可知 $P_1,P_2$ 各自满足 (2) 的误差界，目标分别为 $v_1 x,v_2 y$。

固定待定大数 $H\ge1$，令 $h=H/\sqrt R$，以下仅取 $h\le1$。记
$$
N_{nm}=\max(|n|,|m|),\qquad D=\sum |a_{nm}|\min(1,hN_{nm}).
$$
将证明同一个积分 I 满足
$$
I\le A-cD+o(1),\qquad
I\ge \|v\|_1\log R-O_{B,H}(1)-C_B(1+D)/H^2.
\tag{3}
$$
其中 $c>0$ 是绝对常数，最后一项的 $C_B$ 与 H 无关。先取 H 使 $C_B/H^2<c$，再令 R 充分大，即得 (1)。下文常数允许依赖固定的 $\lambda$。

## 2　切片误差的传播

取足够小的固定 $u_0>0$。要估计 $P_1(\pi-u,2u)$，$0<u\le u_0$。第二项 $P_2(2u,\pi-u)$ 完全对称。令 $P_*$ 为 [一维稿](../../../01_基础知识/bandlimited_noise/THEOREM.md) 按 B 的普通截断 $P_R$。有
$$
\begin{aligned}
\|P_*-x\|_{[0,B]}&\le C_B q^R,\qquad \|P_*\|_{[-\pi,\pi]}\le C_B,\\
|P_*(\pi-u)-(\pi-u)|&\le C_B e^{-c_B R u^2}.
\end{aligned}
\tag{4}
$$
最后一式在 $u\ge1/\sqrt R$ 用 [R071 式 (2)](../R071/LOWER.md)，其余用一致有界性。后者也可由 $\sin u\sum_{k=1}^R k^{-1/2}e^{-c_B k u^2}=O_B(1)$ 得到。

写 $b_u=\sqrt{B^2-4u^2}$、$L_u=\sin^2(b_u/2)$，并以
$w=(1-L_u-\cos x)/L_u$ 为变量。实多项式
$$
T(w)=\sin x\,[P_1(x,2u)-v_1 P_*(x)]
$$
次数至多 $R+1$，因为 $\sin x\sin(nx)$ 是余弦多项式。在 $[-1,1]$ 上它的模至多 $C_B q^R\log R$，用到圆盘上的切片 $|x|\le b_u$。记
$$
\gamma=-\log q,\qquad
f(z)=q^{-R}z^{-R-1}T((z+z^{-1})/2).
$$
f 在 $|z|>1$ 包括无穷远解析。由单位圆上界和最大模原理，全域 $|f|\le C_B\log R$。在 $x=\pi-r$ 处对应大于 1 的实点 $z=z(r)$，有
$$
g(u,r)=\log z(r)=2\operatorname{arcosh}\frac{\cos(r/2)}{\sin(b_u/2)}
=\gamma+C u^2-A_0r^2+O_B(u^4+r^4),
$$
$$
C=\frac{2}{B\sin(B/2)},\qquad A_0=\frac1{4\cos(B/2)} .
$$
取 $\delta=\min(C,A_0)/8$。固定充分小的 $a\in(0,1/2)$，再缩小 $u_0$。在 $0\le r\le au$ 上有 $g(u,r)\ge\gamma+(C-\delta)u^2$，在 $r=u$ 上有 $g(u,u)\le\gamma+(C-7\delta)u^2$。

再看实区间 $K=[z(au),z(0)]$。由 $\sin(n(\pi-r))=(-1)^{n+1}\sin(nr)$，有
$$
|P_1(\pi-r,2u)|\le \sum|a_{nm}|\min(1,|n|r)\le (1+u/h)D .
$$
所以在 K 上
$$
|f|\le S=C_B u(1+u/h)(1+D)e^{-(C-\delta)Ru^2}.
\tag{5}
$$
这一步使用全周期的成本，尤其保留了 $\sin x$ 贡献的因子 u。

**割线估计。** 令 $z_c$、d 为 K 的中点和半长，$d\asymp_B u^2$，$|z(u)-z_c|\le C_B u^2$，两式从上式展开或直接对 $r^2$ 求导得到。以 $z_c$ 为中心取仅依赖 B 的固定小半径 $\rho$，闭圆盘仍在 $|z|>1$ 内并包含 K、$z(u)$。在去掉 K 的盘内取
$$
p(z)=\log|w'+\sqrt{(w')^2-1}|,\qquad w'=(z-z_c)/d ,
$$
分支取无穷远与 $w'$ 同阶同号的解析支。它为正调和函数，在 K 两岸连续取零。外圆上 $p\ge\log(\rho/d)$，因为 $w'$ 是模大于 1 的数与其倒数的均值。且 $p(z(u))\le C_B$。对次调和函数 $\log|f|$ 用边界比较，得
$$
|f(z(u))|\le S\exp\left(\frac{C_B}{\log(1/u)}
            \log_+\frac{C_B\log R}{S}\right).
\tag{6}
$$
若 $f\equiv0$ 则直接成立。这里对比函数为 $\log S+p(z)\log_+(C_B\log R/S)/\log(\rho/d)$。关键在于外圆半径固定，损失的比例趋零。

恢复 T，除以 $\sin u\asymp u$。由 (5)、(6) 和 $g(u,u)$ 的上界，得到
$$
|P_1(\pi-u,2u)-v_1 P_*(\pi-u)|
\le C_B (1+u/h)(1+D)e^{-c_B R u^2}.
\tag{7}
$$
具体地，(6) 的附加指数至多
$C'_B(1+(\log\log R+R u^2)/\log(1/u))$。将 $u_0$ 固定得足够小，可将 $Ru^2$ 所乘系数压到 $\delta$ 以下。若 $u\le R^{-1/4}$，余下的 $\log\log R/\log(1/u)$ 一致有界。否则 $Ru^2\ge\sqrt R$，可再用 $\delta R u^2$ 吸收。原有指数余量至少 $6\delta R u^2$，故 (7) 的常数与 H 无关。

## 3　积分下界

取 $[-\pi,\pi]$ 上的三角窗 $\chi(u)=(1-|u|/u_0)_+$，周期延拓。定义
$$
K_h(u)=\frac{\sin u}{\cosh h-\cos u},\qquad
I=\frac1\pi\int_0^\pi \chi(u)K_h(u)
  [P_1(\pi-u,2u)+P_2(2u,\pi-u)]\,du.
$$
$\int_0^{u_0}K_h(u)du=2\log(1/h)+O_B(1)$，从分母的对数得到。用 $\chi(u)(\pi-u)$ 代替常数 $\pi$ 仅引入 $O_B(1)$，因 $u K_h(u)\le C$。由 (4)、(7)，误差积分至多
$$
C_B(1+D)\int_0^{u_0}\frac{u}{h^2}(1+u/h)e^{-c_B R u^2}du
\le C_B(1+D)/H^2 .
$$
所以 (3) 第二式成立。

## 4　两轴联合的系数缺额

记
$$
J(k)=\frac1\pi\int_0^\pi\chi(u)K_h(u)\sin(ku)\,du.
$$
$K_h=2\sum_{j\ge1}e^{-hj}\sin(ju)$。$\chi$ 的指数系数 $b_l$ 对称、非负、总和 1，且 $b_l\le C_B/(1+l^2)$，因为三角窗是矩形窗的归一自卷积。故
$$
J(k)=\sum_l b_l\operatorname{sgn}(k-l)e^{-h|k-l|}
     =F(k)e^{-h|k|}+O_B(h\log(2/h)),\quad
F(k)=\sum_l b_l\operatorname{sgn}(k-l).
$$
误差取 $\sum b_l\min(1,h|l|)$ 即可。F 奇、单调不减，$k\ge0$ 时取值于 $[0,1]$。

对任一指标 $(n,m)$，系数 $a_{nm}$ 在 I 中的权等于
$$
\frac{(-1)^{n+1}}2[J(n+2m)+J(n-2m)]
+\frac{(-1)^{m+1}}2[J(m+2n)+J(m-2n)] .
$$
把 J 换成 $\widetilde J(k)=F(k)e^{-h|k|}$ 的总误差至多 $C_B A h\log(2/h)=o(1)$。对两组括号分别取绝对值，其和不受坐标反射与交换影响。故只需看 $n\ge m\ge0$。写 $p=hn$、$s=hm$。

- 若 $m\le n\le2m$，两组都是两个非负数之差。第一组模至多 1，第二组模至多 $e^{-p}$，因 $2n-m\ge n$。除以 2 后合计至多 $(1+e^{-p})/2$。
- 若 $n\ge2m$，第一组非负，第二组是 $\widetilde J(2n+m)-\widetilde J(2n-m)$。后一组的模至多
$$
2 e^{-2p}\sinh s
+e^{-(2p+s)}[F(2n+m)-F(2n-m)].
$$
第二项至多 $e^{-(p-2s)}[1-F(n-2m)]$，恰可由第一组将 F 放大到 1 时的余量支付。所以除以 2 后合计至多
$$
e^{-p}\cosh(2s)+e^{-2p}\sinh s
\le (1+e^{-2p})/2+(1-e^{-2p})/4 .
$$
这里 $s\le p/2$，且 $2\sinh(p/2)\le\sinh p$。

两种情形都至多 $1-c\min(1,p)$，例如 $c=(1-e^{-2})/4$。乘 $|a_{nm}|$ 求和得 (3) 第一式。这说明选斜率 2 的作用。若用斜率 1，当 $|n-m|\ll n$ 时两组之和可以只看到低频差，不能靠同一办法扣住 D。

这就证明了 (1)。给定半格内步长的任何正值都没有进入余项常数。位移趋零时，该下界不包括另有的 $1/t$ 项，不能据此对极小 t 断言首项系数仍仅由方向控制。
