# R313　任意固定有限共线支持的上确界

这是在 [R301](../R301/FIXED.md) 的模型、两世界构造和调和均值估计上得到的候选推广，待独立复核。关键是利用三点以外仍须正的逆深度。**全支持只需两端相邻间距及总长，内部点聚得再密也不会增大此上确界。**

## 1　定义和结论

固定有限互异地址 $x_0<\cdots<x_n$。在每个可能世界和旧答案上，逆轴深各自是地址的仿射函数，轴深在共同的有限区间 $[m_0,M_0]$ 内，$m_0>0$。世界族非空，可以取闭包。新动作 $w$ 须正，并在每址、每个真轴深 $z$ 下相对该址旧深度 $z^0$ 满足

$$
(w-z)^2\le(z^0-z)^2+\tau^2 .
$$

以最大绝对轴深误差为损失，逐址独立作答的最优半径为 $r>0$，另要求逆轴深仿射时为 $R$。不额外要求动作在旧区间内或重现观测。固定 $\theta=\tau/r\in[1,2]$，在上述实例间允许任意有限动态范围。下文用 $r$ 作长度单位。各址真值极端为 $l_i,h_i$，由直径得 $h_i-l_i\le2$。各址独立中点误差至多 1，自动受保护，故必有一址宽 2。

至多两址时可直接插值，$R/r=1$。其余取

$$
\lambda=\frac{\min(x_1-x_0,x_n-x_{n-1})}{x_n-x_0},\quad
c_*=\frac{\sqrt{\lambda^2+8\lambda}-\lambda}{2},\quad
\rho=2-c_*.
$$

则 $0<\lambda\le1/2$，且有

$$
\boxed{\displaystyle
\sup R/r = G_\lambda(\theta)=
\begin{cases}
4-\dfrac{(1-\lambda)\theta(2-\theta)}
               {2-\theta-\lambda\theta},&1\le\theta<\rho,\\[4pt]
\rho,&\rho\le\theta\le2 .
\end{cases}}
$$

**每个合格实例严格小于这个上确界。** 任意给定有限动态范围上限是否给出更小的显式公式，这里不作断言。

## 2　下界与交点

记 $H_a(X,Y)=1/(a/X+(1-a)/Y)$。用全局两端作 B、C，选择紧邻 C 且离 C 较近的那一侧内点 A，使 $A=\lambda B+(1-\lambda)C$。两真行在 B、C 的深度取 $(2,2),(\varepsilon,4)$，旧行取
$(2,(1-\lambda)/(1/v-\lambda/2))$，其中 $v=H_\lambda(\varepsilon,4)$。取充分小的 $\varepsilon>0$。全行由逆深度插值，皆正。第一真行恒为 2，第二真行在 $[\varepsilon,4]$，C 宽为 2，故 $r=1$。旧行在 B、A 分别与某真行相同。

误差限 $t<4$ 下，令 $s=\min(t,\theta)<2$。保护与误差要求 $w_B\ge2-s,\ w_A\le v+s,\ w_C\ge4-t$，于是

$$
H_\lambda(2-s,4-t)\le v+s.
$$

把 $v$ 换为其极限 0，左减右随 $t$ 严格递减。$t\le\theta$ 时零点满足 $(2-t)^2=\lambda t$，得 $\rho$。$\theta<\rho$ 时在 $\theta$ 处左边大于 $\theta$，故 $2-\theta>\lambda\theta$，解另一段得上式首行。记此分界为 $T=G_\lambda(\theta)$，有 $1<T\le3$，首段 $4-T\ge\theta$，仅 $\theta=1$ 取等。任何固定 $1\le t<T$，取足够小的正 $\varepsilon$ 即失败。这里只用极限求下界，真行无零深度。

## 3　三点检查与预算准备

在误差限 $T$ 处逐址取正轴与下列闭区间的交

$$
L_i=h_i-\min(T,\sqrt{(h_i-z_i^0)^2+\theta^2}),\quad
U_i=l_i+\min(T,\sqrt{(l_i-z_i^0)^2+\theta^2}).
$$

保护的两端随真深度递增，故这些区间等价于全部限制。取倒数得到截距、斜率平面中的闭凸带，$L_i\le0$ 时只需单侧。独立中点保证非空。只需每三个相交。若有至少四项组成极小空交，删除各一项分别取交点。任选四个交点，增广坐标 $(1,p,q)$ 线性相关，分正负系数归一成两组凸组合，得到相同的点。对每一项，至少一组全部在其中，导出矛盾。

在任一三点上写 $A=aB+bC$，$a+b=1,\ a,b>0$，$H=H_a$。中间动作可达的范围只需比较 $H(L_B,L_C)$ 与 $U_A$，以及 $H(U_B,U_C)$ 与 $L_A$。前一比较若某下端非正，调和均值可任意趋零，因 $U_A>0$ 自动通过。每个方向若三个限制端都严格取纯保护项，旧值已保证该向且稍降 $T$ 仍保持。否则选一个由误差限给出的端，打平也算。只需证对应的严格式

$$
H(h_B-s,h_C-t)<l_A+u,\qquad
h_A-H(l_B+s,l_C+t)<u. \tag{1}
$$

第一式只检验两个自变量均正的情形。若 $T\le\theta$，$(s,t,u)$ 全取 $T$。若 $T>\theta$，所选端取 $T$，其余两端取 $\theta$。这是把其余限制端朝不利方向收紧。两个方向可以分别交换外端并同步交换权和偏移。

置 $c=2-s,\ d=2-t,\ C_0=\max(c,d),\ D_0=\min(c,d)$。下文用到

$$
\begin{aligned}
&0<C_0\le1,\quad -1\le D_0,\quad 1\le u\le3,\\
&d>0\ \Longrightarrow\ H_\lambda(d,2+c)\le u, \tag{2}\\
&D_0\ge0\ \Longrightarrow\
u/C_0\ge K=\min(3,1/\sqrt\lambda)>2(1-\lambda). \tag{3}
\end{aligned}
$$

先证 $H_\lambda(C_0,2+D_0)\le u$。三端同取 $T$ 或仅外端取 $T$ 时就是分界等式。仅 A 取 $T$ 时，$H_\lambda(2-\theta,4-T)=\theta$，第二自变量从 $4-T$ 增至 $4-\theta$ 时始终不小于第一自变量，偏导至多 $1-\lambda<1$。若 $0<d=D_0<C_0=c$，则 $H_\lambda(c,2)\le u=2-c$，故 $(1-\lambda)c^2\le4\lambda(1-c)$。据此
$$
1/H_\lambda(d,2+c)-1/H_\lambda(c,2+d)
=(c-d)\left[\frac{\lambda}{cd}-\frac{1-\lambda}{(2+c)(2+d)}\right]>0.
$$
这就覆盖了 (2)。

若 $D_0\ge0$ 且 $u=2-C_0$，同理由 $H_\lambda(C_0,2)\le2-C_0$ 得 $C_0\le2\sqrt\lambda/(1+\sqrt\lambda)$。若仅 A 取 $T$，首段 $T$ 对 $\theta$ 是凹函数。事实上 $T=4-(1-\lambda)(\theta+\lambda\theta^2/(2-(1+\lambda)\theta))$，括号内第二项凸。在两端 $\theta=1,\rho$ 分别有 $T/C_0=3,\rho/c_*=\sqrt{\rho/\lambda}$，故 $T-K(2-\theta)\ge0$。最后 $2\sqrt\lambda(1-\lambda)<1$，例如左边的最大值是 $4/(3\sqrt3)$。这就证明 (3)。

还有一项直接来自**全支持**的限制。若 $b<\lambda$，B 不能是全局端点，否则 A 离它不到最短外段。朝 B 外侧取该侧全局端点 E，$B=(1-\delta)E+\delta C$，$\delta=|B-E|/|C-E|\ge\lambda$。逆深度仿射且 E 严格正，于是每一真行满足

$$
z_C\ge\lambda z_B. \tag{4}
$$

这一步不要求两真行共享参数。

## 4　第二向与后面共用的导数界

调和均值在 $(X,Y)$ 处偏导为 $P=aH^2/X^2,\ Q=bH^2/Y^2$，并有 $PX+QY=H$。柯西不等式给所有正 $V,W$ 有 $H(V,W)\le PV+QW$。因此 $H$ 凹且一次齐次，也满足 $H(V+X,W+Y)\ge H(V,W)+H(X,Y)$。

取 $(X,Y)=(l_B+s,l_C+t)$，分别看 A 最远、B 最近、C 最近的真行。由每址宽至多 2 得

$$
h_A-H(X,Y)\le cP+dQ+\min(0,2-2P,2-2Q).
$$

例如 B 最近行的 A 深至少 $h_A-2$，其 C 深至多 $l_C+2$，给出第二个候选项。若 $D_0<0$，严格丢掉负偏移项，剩余连同惩罚至多 $C_0\le u$，因为 $C_0P+\min(0,2-2P)\le C_0$，对 Q 同理。

若 $D_0\ge0$，将 $s,t$ 都换为较小者 $2-C_0$，只会使任务更难。重新在此点取偏导，交换外端使 $l_B\ge l_C$。则 $X\ge Y$，$v=\sqrt{bQ}$ 满足 $b\le v<1$，有

$$
P+Q=(1-v)^2/a+v^2/b.
$$

右侧在 $[b,1]$ 非减。若 $Q\le1$，取 $v=\sqrt b$ 给上界 $2/(1+\sqrt b)$。若 $Q>1$，则 $P\le(1-\sqrt b)^2/a$，用 $C_0Q+2-2Q\le C_0$ 仍得总上界 $2C_0/(1+\sqrt b)$。当 $b\ge\lambda$ 或 $\lambda\le1/4$，这严格小于 $K C_0$，由 (3) 足够。

余下 $b<\lambda,\lambda>1/4$ 时，由 (4) 得 $l_C\ge\lambda l_B$，故 $Y/X\in[\lambda,1]$。对该范围有

$$
P+Q\le\frac{a\lambda^2+b}{(a\lambda+b)^2}
\le\frac{(1+\lambda)^2}{4\lambda}<\frac1{\sqrt\lambda}. \tag{5}
$$

第一步因 $v=b/(aY/X+b)$，第二步等价于 $(a\lambda-b)^2\ge0$，最后一步因凸函数 $(1+\lambda)^2-4\sqrt\lambda$ 在 $1/4,1/2$ 皆负。由 (3) 得第二向。

## 5　第一向只须查两个上限中的较小者

交换外端使 $p=h_B-2\ge q=h_C-2$，置 $m=l_A>0$。目标为 $H(p+c,q+d)<m+u$。若 $p\le m$，两输入均至多 $m+C_0$，已够。唯一要查的打平可能 $C_0=u=1$ 时另一偏移为 $-1$，故均值仍严格较小。下设 $p>m$。

所有真行在 B、C 的深度至少为 $p,q$。分别在 A 最近行和 C 最远行得

$$
H(p,q)\le m\quad(q>0),\qquad H(p,q+2)\le m+2.
$$

令 $g_M(p)=bMp/(p-aM)$，定义域 $p>aM$。因此 $q\le g_m(p)$，后一不等式在 $p>a(m+2)$ 时还给 $q\le g_{m+2}(p)-2$。两曲线在

$$
w=\sqrt{1+b m(m+2)},\qquad
p_*=m+w+1,\qquad q_*=w-1
$$

相交，直接代入即证。$p_*>m+2$。若 $b<\lambda$，由 (4) 在 A 最近行再得
$$
m\ge H(p,\lambda p),\qquad
p\le s_0m,\quad s_0=a+b/\lambda=1+b/z,\quad z=\lambda/(1-\lambda). \tag{6}
$$
此处 $z$ 仅作权比。

对 $m\le p\le p_*$，用 $q=g_m(p)$ 作上界。由 $g_m'=-(a/b)g_m^2/p^2$，$H(p+c,g_m(p)+d)$ 的导数符号为 $pd-cg_m(p)$ 的符号。$d<0$ 时 $c>0$，导数为负。$d\ge0,c\le0$ 时非负。两者均非负时 $g_m(p)/p$ 递减，所以导数至多从负转正。只需检验端点。正输入的范围是区间，若截在某输入趋零处，均值也趋零，自动通过。左端 $p=m$ 已查。

对 $p\ge p_*$，用 $q=g_{m+2}(p)-2$ 作上界，导数符号为 $-pt-c(q+2)$，由 $p\ge p_*>q_*+2\ge q+2,\ c\ge-1,\ t\ge1$ 得严格为负。

因此 $b\ge\lambda$ 时只剩 $p_*$。$b<\lambda$ 时只剩 $\min(p_*,s_0m)$。作计算时，候选点若有某输入非正，按前述趋零处理。

## 6　交点余量

在 $p_*$ 处置 $Y=q_*+d,\ e=2+c-d$。两输入恰为 $Y+m+e,Y$。乘正分母后目标等价于

$$
\begin{aligned}
J(m)&=-Y^2+(u-e)Y+b(m+u)(m+e)>0,\\
J(0)&=bue-d(2+c-u),\\
J(m)&=J(0)+(u-c-d)q_*+b(u+c-d)m,\\
J'(m)&=(u-c-d)w'+b(u+c-d),\qquad
b<w'=b(m+1)/w<\sqrt b\quad (m>0).
\end{aligned}
$$

若 $u\ge c+d$，则 $J'\ge2b(u-d)$，实为严格正。唯一 $u=d$ 时 $u=d=1,c=-1$，此时 $w'>b$。若 $u<c+d$，必有 $c,d>0$，且
$$
J'(m)\ge\sqrt b\left[(1+\sqrt b)u-2C_0\right].
$$
在 $b\ge\lambda$ 时这严格为正，由 (3) 可知。在 $b<\lambda$ 但 $b>z^2$ 时也严格为正，因 $2/(1+\sqrt b)<2/(1+z)=2(1-\lambda)<K$。下文只有这两类需要用交点。

若 $d\le0$，从 $Y=0$ 对应的非负 $m$ 开始，$J=b(m+u)(m+e)>0$，故所有正输入通过。若 $d>0,b\ge\lambda$，(2) 正好给 $J(0)\ge0$，故 $m>0$ 时严格。至此已覆盖所有 $b\ge\lambda$ 的情形。

## 7　小权端靠近另一内点时

以下 $b<\lambda$。先设 $b\le z^2$。此时 $(s_0-1)m\le\sqrt b\,m<w+1$，故只检验 $p=s_0m,\ q=g_m(p)=\lambda s_0m$。因 $H(p,q)=m$，切平面上界给
$$
H(p+c,q+d)-m\le cP+dQ,\qquad
P=a/s_0^2<1,\quad Q=b/(\lambda s_0)^2\le1 .
$$
最后一步等价于 $\lambda\ge\sqrt b/(1+\sqrt b)$。若有负偏移，直接严格小于 $C_0$。否则 $\lambda\le1/4$ 时用 $P+Q<2$，$\lambda>1/4$ 时用 (5)，再用 (3) 即可。

余下 $z^2<b<\lambda$。两上限在
$$
m_1=\frac{2z(1+z)}{b-z^2}>2
$$
处相交，由 $(b/z)m=w+1$ 得到。$m<m_1$ 时取 $s_0m$，较大时取 $p_*$。前一段的 $H(s_0m+c,\lambda s_0m+d)-m$ 随 $m$ 非减，因为调和均值超可加，$H(s_0,\lambda s_0)=1$。若 $m_1$ 时输入仍非正，前段无需查。后一段按第 6 节，若 $d\le0$ 已证。故只差 $d>0$ 时证明 $J(m_1)>0$。

用 $q_*=z(m_1+2)$，$bm_1=z^2m_1+2z(1+z)$。由 (2)，
$$
J(0)\ge-(\lambda-b)ue\ge-\lambda ue .
$$

**情形一，$c<0$。** 此时 $u=\theta,\ d=2-\theta$ 且 $2+c=4-T<2$。由分界式
$$
\lambda ue=z(2+c)(u-d)\le2z(u-d).
$$
又 $q_*>bm_1$（平方 $w>1+bm_1$ 即知），所以
$$
J(m_1)=J(0)+(u-d)(q_*+bm_1)+c(bm_1-q_*)>0
$$
因为 $q_*>2z$ 且 $u\ge d$。这也处理 $u=d=1$ 的端点。

**情形二，$c\ge0$。** 展开得
$$
J(m_1)=J(0)+2z[2(u-d)+z(u+c-d)]
+zm_1[(1+z)(u-d)-(1-z)c].
$$
这里 $z<5/8$，因 $z^2<\lambda=z/(1+z)$。末项中括号至少为 $(1+z)u-2C_0>0$，由 (3) 得。代入 $m_1>2$ 及上面的 $J(0)$ 下界，
$$
\frac{J(m_1)}{2z}>
(3+2z)(u-d)+(2z-1)c-\frac{u(2+c-d)}{2(1+z)} .
$$
右边对 $d,c$ 的系数都为负，分别利用 $u\le3$ 和 $u\ge1,\ z<5/8$。将两者都增至 $C_0$，右端下界变成
$$
(2+2z+\lambda)u-4C_0>0,
$$
最后一步用 $u/C_0>2(1-\lambda)$。全部情形证毕。

## 8　有限实例和局部三点界

在给定的有限支持上，每个三点、每个方向都已严格通过，或严格只用纯保护端。前者可由连续性稍降 $T$。若一端从非正转为正，均值在该端趋零，仍严格通过。后者在小邻域内由旧值继续保证。因三点组有限，取共同的稍小限仍大于 1，独立中点仍可行，三点检查保证全局可行。所以每个实例 $R/r<T$。第 2 节的逼近序列就给出了精确上确界。

记 $\alpha_{\rm all}$ 为所有三点中较小重心权的最小值。固定 $\theta>1$ 时 $G_\alpha$ 对 $\alpha$ 严格递减，因为在分界处 $2-s<4-T$，给小变量加权使 $H_\alpha$ 严格下降，分界根左移。$\theta=1$ 时 $G_\alpha\equiv3$。所以 [R301 第 6 节](../R301/FIXED.md) 的下界恒紧，上界恰在 $\theta=1$ 或 $\alpha_{\rm all}=\lambda$ 时紧。这里的紧指上确界。
