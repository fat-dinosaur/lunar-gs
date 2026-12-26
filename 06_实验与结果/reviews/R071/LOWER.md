# 一维构造给出所有方向的下界

先选模最大的方向分量，翻转相应坐标使 $a=|v_j|\ge1/\sqrt2$，沿此坐标 x 单独变化，记 $h=ta$。二维方向导数再乘 a，光学传递率化为一维
$H_K(\xi)=e^{-9\xi^2/32}\sin(\xi/2)/(\xi/2)$。以下所有谱都落在 $[-B,B]$，嵌入二维后仍在闭欧氏球。

## 1　把一个奇场同时嵌进两组观测

沿用出题预案披露的奇场加共同偶校正。对任意一致有界的实奇光学场 J，取实偶函数 E，乘子为
$\widehat E=-i\tan(h\xi/2)\widehat J$。令

$$
A_1=\tfrac12+\lambda(E+J),\qquad A_2=\tfrac12+\lambda(E-J).
$$

由于 $\cos(h\xi)+\sin(h\xi)\tan(h\xi/2)=1$，两帧无噪读数之差在全轴分别为

$$
A_1-A_2=A_1(\cdot+h)-A_2(\cdot-h)=2\lambda J .
$$

原点导数为 $\lambda J'(0)$。在闭谱邻域取光滑截断，将 $\big(-i\tan(h\xi/2)\pm1\big)/H_K(\xi)$ 延为光滑紧支撑乘子，其逆变换一范数对 $0<h<1/2$ 一致有界。故只要 $\|J\|_\infty\le C_B$，便能选与 $R,t,v,\epsilon$ 都无关的 $0<\lambda\le1$，使两物面都取值于 $[0,1]$。窗内 $|J(n)|\le\epsilon$ 即可，两世界各取光学读数中点作为共同观测。

## 2　无噪项与平移噪声项

沿用 04b95a4 的 R066 相位，改用奇积分以避免小位移因子。置
$b=\sin^2(B/2)$，$a_0=1-b$，$\omega(\theta)=2\arcsin(\sqrt b\sin(\theta/2))$，
$P(s)=(1-s)^2$，$N=R+2$，并取

$$
J(x)=\sqrt N\int_0^\pi \sin(x\omega(\theta))
\frac{P(\cos\theta)}{\sin\omega(\theta)}\cos(N\theta)\,d\theta .
$$

当 $1\le n\le R$ 时，$\sin(n\omega)/\sin\omega$ 为 $\cos\omega=a_0+b\cos\theta$ 的 $n-1$ 次多项式。乘 P 后次数至多 $R+1$，故整数窗内读数全零。

幅度 $P/\sin\omega$ 在零端为 $O_B(\theta^3)$，导数为 $O_B(\theta^2)$，且 $|\omega'|\le1$、$|\omega''|\ge c_B\theta$，后者由
$\omega''=-\sqrt b(1-b)\sin(\theta/2)/(2(1-b\sin^2(\theta/2))^{3/2})$ 得出。当 $|x|<N/2$，分解成相位 $x\omega\pm N\theta$，一阶导模至少 $N/2$，分部积分即得未归一前 $O_B(1/N)$。其余情形在二进段 $[s,2s]$ 上二阶导模至少 $c_BNs$，幅度上确界及总变差合计 $O_B(s^3)$。将一阶导模小于 $\sqrt{Ns}$ 的区间按长度估计，其余区间利用一阶导单调分部积分，得 $O_B(s^3/\sqrt{Ns})$。从 $\pi/2$ 向零二分求和，故 $\|J\|_\infty=O_B(1)$。

对导数使用
$\omega/\sin\omega=\int_0^\infty(\cosh u+\cos\omega)^{-1}\,du$，
可由代换 $\tanh(u/2)$ 验算。置 $\gamma(u)=\operatorname{arcosh}((\cosh u+a_0)/b)$。将分子 P 除以 $\cosh\gamma+\cos\theta$，商至多一次，余项 $P(-\cosh\gamma)$。商与 $\cos(N\theta)$ 正交，由几何级数的余弦系数得到

$$
|J'(0)|=\frac{\pi\sqrt N}{b}\int_0^\infty
\frac{P(-\cosh\gamma(u))}{\sinh\gamma(u)}e^{-N\gamma(u)}\,du .
$$

对原双积分可交换顺序，因 $\cos\omega\ge\cos B>-1$。整式积分没有符号相消。$e^{-\gamma(0)}=q$，且 $0\le\gamma(u)-\gamma(0)\le C_Bu^2$ 对 $0\le u\le1$ 成立。仅取 $[0,N^{-1/2}]$ 得 $|J'(0)|\ge c_B q^R$。这也覆盖极小正 t，不需要 $tq^R$。

独立地，取两物面相同，为半亮加 $c_B\min(1,\epsilon/t)\sin(Bx/2)$。取正常数足够小，首帧完全相同，次帧差模至多 $2\epsilon$，而方向导数至少 $c'_B\min(1,\epsilon/t)$。

## 3　噪声的对数代价

剩余只需考虑 $\epsilon>0$。令 J 为 $\int_{[0,B]}\sin(x\xi)\,d\mu(\xi)$，其中 $\mu$ 是总变差至多 1 的实有符号测度，且 $|\int\sin(n\xi)d\mu|\le\epsilon$ 对 $n=1,\ldots,R$ 成立。则 $\|J\|_\infty\le1$，整数窗也已满足第一节的条件。此类 $J'(0)$ 的最大值为

$$
\inf_{a\in\mathbb R^R}
\left\{\|x-P_a(x)\|_{[0,B]}+\epsilon\sum_{n=1}^R|a_n|\right\},
\qquad P_a(x)=\sum_{n=1}^R a_n\sin(nx).
\tag{1}
$$

在 $C[0,B]\oplus\mathbb R^R$ 上取范数 $\|(f,a)\|=\|f\|_\infty+\epsilon\|a\|_1$。右侧为 $(x,0)$ 到子空间 $(P_a,-a)$ 的距离。Hahn–Banach 与连续函数对偶表示给出范数至多一的消去泛函。其第一分量就是 $\mu$，第二分量由各正弦矩唯一确定。反向不等式直接配对成立。

令 $\ell=\max(0,\log(\epsilon/q^R))$，$H=1+\log(1+R/(1+\ell))$。若 H 在仅依赖 B 的固定阈值以下，则第二节的单频项已够。以下设 H 足够大。若近似误差大于 $\epsilon H$，(1) 中此项已够。否则固定 P 满足误差至多 $\epsilon H$，下面证其系数和至少为 $c_B H$。

用 [上界引理](UPPER.md) 的通常 Chebyshev 展开，对 $f(x)=x$ 在 $[0,B]$ 先除 $\sin x$ 后保留至 $R-1$，乘回正弦得 $P_*$。这里不作差分基修正。系数为 $O_B(q^n/\sqrt{n+1})$，带内误差 $O_B(q^R)$。令
$y_0=\min(1,(\pi-B)/2)$。对 $0<y\le y_0$，用第二节的 $a_0,b$，定义

$$
g(y)=\operatorname{arcosh}((a_0+\cos y)/b),
\quad g(0)=-\log q,\qquad
g(0)-g(y)\ge c_B y^2 .
$$

最后一步由余弦的二次变化和紧区间导数下界得到。在 $x=\pi-y$ 处，Chebyshev 多项式模至多 $e^{ng(y)}$，级数由解析延拓仍表示原函数。因此

$$
|P_*(\pi-y)-(\pi-y)|\le C_B\frac{e^{-c_BRy^2}}{\sqrt R\,y}.
\tag{2}
$$

这里利用了回乘的 $\sin y\le y$ 和比值 $e^{-c_B y^2}$ 的几何尾和。

另一方面，$(P-P_*)\sin x$ 是 $\cos x$ 的至多 $R+1$ 次多项式，带内模不超过 $C_B q^R H e^\ell$。对实多项式在 $[-1,1]$ 外的值使用同次数的 Chebyshev 上界。这一步可由反证得到，若超出上界，则按外点比值相消，差多项式除该外点外还会在所有相邻极值点之间各有一根。映到 $[\cos B,1]$ 后除回 $\sin y$，有

$$
|P(\pi-y)-P_*(\pi-y)|
\le C_B H e^{\ell-c_BRy^2}/y .
\tag{3}
$$

取 $h^2=A_B(1+\ell+\log(R+1))/R$。因 $H\le1+\log(R+1)$ 且 $1/h\le\sqrt R$，$A_B$ 足够大时 (2)、(3) 在 $[h,y_0]$ 上之和小于 1。设 $s=R/(1+\ell)$，有 $1+\ell+\log(R+1)\le(1+\ell)(2+\log(1+s))$，故
$h^2\le A_B(2+\log(1+s))/s$。H 足够大时 $h<y_0$ 且 $\log(y_0/h)\ge c_B H$。

此时 $P(\pi-y)\ge1$。每个 n 上 $\int_h^{y_0}\sin(ny)\,dy/y$ 模一致有界，代换后在 1 处分段，大参数段分部积分即可。于是

$$
c_B H\le\int_h^{y_0}\frac{P(\pi-y)}y\,dy
\le C\sum_{n=1}^R |a_n|.
$$

从而 (1) 至少为 $c_B\epsilon H$。取第一节的场对得到相同量级下界。无噪项、单频项与本项可分别构造，取最大值即足够，因为三个非负量之和至多是最大值的三倍。
