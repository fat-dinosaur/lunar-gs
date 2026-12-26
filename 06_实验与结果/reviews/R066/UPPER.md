# R066　分布谱上界

[结论与记号](README.md) · [加强下界](LOWER.md) · [预登记](PLAN.md)

维数 $d=1,2$。取 $\sigma=3/4$，互异世界也用同一成像算子。只在本节讨论 $0<B<\pi$、$0<t<1/2$、$R\ge1$ 整数。方向 $v$ 为任意实单位向量。以 $e^{ix\cdot\xi}$ 为合成波，逆变换含 $(2\pi)^{-d}$。写
$$
 b=\sin^2(B/2),\quad a=1-b,\quad c=\cos(B/2),\quad
 r=\frac{1-c}{1+c}=\tan^2(B/4).
$$

## 1　零数据和有界乘子

令 $U=A_1-A_2$，$V=A_1(\cdot+tv)-A_2(\cdot-tv)$，$W=(V-U)/t$。$U,W$ 在整个整数窗均为零。归一卷积保持 $[0,1]$，故 $\|U\|_\infty\le1$。高斯导数与 $f-1/2$ 卷积给出每个方向导数上界 $\mathbb E|Z|/(2\sigma)\le1/(2\sigma)$，$Z$ 为标准正态，方箱平均不增上确界。故 $\|W\|_\infty\le1/\sigma$，不损失 $1/t$。

写 $w=v\cdot\xi$。恒等式
$$
\widehat V-e^{-itw}\widehat U=2i\sin(tw)\widehat A_1
$$
给出
$$
\widehat{\partial_v A_1}=p(\xi)\widehat U+q(\xi)\widehat W,\qquad
q=\frac{tw}{2\sin(tw)},\qquad p=\frac{1-e^{-itw}}{t}q.
$$
在 $w=0$ 处按解析延拓直接相乘。没有在分布等式中约去有零点的乘子。

在各复坐标 $|\Re\xi_j|\le\pi+1/4,\ |\Im\xi_j|\le3$ 上，置
$$
 L=(\pi+1/4)/\sqrt2,\quad K_q=\frac{L}{2\sin L},\quad
 K_p=K_q\sqrt2(\pi+1/4+3)e^{3/\sqrt2}.
$$
因 $|\Re(tw)|\le L<\pi$，$|\sin(x+iy)|^2=\sin^2x+\sinh^2y\ge(\sin L/L)^2|x+iy|^2$ 于 $|x|\le L$，故 $|q|\le K_q$。对指数差沿直线积分给出 $|p|\le K_p$。这些常数同时覆盖两种维数。球外扩到方形不会碰到斜方向的额外极点。

## 2　系数界及其端点幂次

先在略大的 $B'\in(B,\pi)$ 上推导，以下第 2、3 节的 $a,b,c,r$ 都暂以 $B'$ 计算。写 $\rho=1/r$。取 $F=p$ 或 $q$，对应的上界记为 $K_F$。按每个坐标的独立正负反射作奇偶分解，得到
$$
 F(\xi)=\sum_{J\subset\{1,\ldots,d\}}
   \left(\prod_{j\in J}\sin\xi_j\right)F_J(x),\qquad x_j=\cos\xi_j .
$$
每个奇分量在相应零坐标超平面为零。除去正弦后各轴为偶函数。用主值反余弦取回 $\xi$，在 $x=1$ 附近由偶幂展开消除分支，跨越 $x>1$ 时两支仅差符号。故每个 $F_J$ 在各轴割去 $(-\infty,-1]$ 后解析。这里只在下述有限复域中使用其界。

作复变量变换
$$
 x=a+b(z+z^{-1})/2,\qquad 1\le|z|\le2\rho .
$$
$-\rho$ 对应 $x=-1$，所去割线的外侧原像为 $[-2\rho,-\rho]$。有 $|x|\le a+b(\rho+1/(4\rho))<6$，因 $b\rho=(1+c)^2$。故反余弦满足 $|\Re\xi|\le\pi,|\Im\xi|<\operatorname{arsinh}(6)<2.5$。对每个奇坐标分别从零积分一次，用半径 $1/4$ 的复圆作混合导数估计，除正弦之前的奇偶分量模至多 $K_F\prod_{j\in J}4|\xi_j|$。又
$$
 |1-x|=2|\sin(\xi/2)|^2\ge 2|\xi|^2/\pi^2,\quad
 |\sin\xi|=\sqrt{|1-x|\,|1+x|}.
$$
偶坐标用 $|1+x|<7$，因此统一有
$$
 |F_J|\le K_F\,9^d\prod_j |1+x_j|^{-1/2}.
$$
这些界可在多个坐标同时逼近割线时相乘，未假定频域乘子可分离。

令 $s=(x-a)/b$。在 $[-1,1]^d$ 展成第一类 Chebyshev 多项式之积，系数记为 $\alpha_{\nu,J}$，$\nu\in\mathbb N_0^d$。它等于上述 $z$ 映射下对应非负 Laurent 系数乘以 $2^{\#\{j:\nu_j>0\}}$。每轴在 $|z|=1$ 取系数后，把圈拉到 $2\rho$，沿割线两侧返回。由
$$
 1+x=\frac b{2z}(z+\rho)(z+\rho^{-1}),\quad
 |1+x|\ge 2c\,|1+z/\rho|\quad(|z|\ge\rho),
$$
绕分支点小圆的贡献趋零。扣除 $9/\sqrt{2c}$，第 $n$ 阶单坐标积分的界为
$$
 \rho^{-n}\left[2^{-n}+\frac1\pi\int_0^1 u^{-1/2}(1+u)^{-n-1}du\right]
 \le \frac{2r^n}{\sqrt{n+1}} .
$$
最后用 $\log(1+u)\ge u/2$。逐轴变形由可积的乘积界控制，因而
$$
 |\alpha_{\nu,J}|\le K_F\left(\frac{36}{\sqrt{2c}}\right)^d
 \prod_{j=1}^d\frac{r^{\nu_j}}{\sqrt{\nu_j+1}}. \tag{1}
$$
级数收敛到原函数可由单位环附近的 Laurent 展开及反射对称性得到。

## 3　从系数转到有界场，消去幂次损失

仅用一致逼近误差作用在未知谱上，无法控制总变差无界的有界场类。改写基底
$$
 D_0=1,\quad D_1=s,\quad D_n=T_n-T_{n-2}\ (n\ge2).
$$
$T_n$ 为所有同奇偶低阶 $D_k$ 之和。多轴重排绝对收敛，所得系数满足 (1) 再乘 $(1-r^2)^{-d}$。在 $|\xi|\le B'$ 有 $s=(\cos\xi-a)/b$。将低阶两项用同一三角式定义在全轴，其逆变换为有限点质量，范数分别不超过 $1,(1+a)/b$。高阶将 $D_n(s)$ 在此区间外续零。这只是为估算尾项选择的延拓，保留的逼近多项式仍在全轴使用原三角式。

取 $s=\cos\theta$。由
$$
 D_n=-2\sin((n-1)\theta)\sin\theta,\qquad
 \left|\frac{d D_n}{ds}\right|\le4(n-1)
$$
可见延拓函数 $g$ 端点连续，模至多 2，弱导数模至多 $4n/b$。导数界用了 $|\sin(k\theta)|\le k|\sin\theta|$。用权 $n^2+x^2$ 作 Cauchy–Schwarz 和 Plancherel，有
$$
 \|\check g\|_1\le
 \sqrt{\frac{n^2\|g\|_2^2+\|g'\|_2^2}{2n}}
 \le\sqrt{n B'(4+16/b^2)}.
$$
故三类基元的逆变换总变差均不超过 $D\sqrt{n+1}$，其中
$$
 D=\max\{1,(1+a)/b,\sqrt{B'(4+16/b^2)}\}.
$$
回乘正弦相当于与总变差 1 的两点测度卷积，不增加范数。此估计与 (1) 的平方根因子逐轴抵消。

只保留每轴次数至多 $R-1$ 的项，回乘正弦后得到三角多项式 $L_F$，频率在整数窗内。所有尾项的延拓逆变换构成总变差绝对收敛的有限测度 $\mu_F$。计入 $2^d$ 种奇偶组合并对越界轴取并集界，
$$
 \|\mu_F\|_{\rm TV}\le K_F\,d
 \left(\frac{72D}{\sqrt{2c}(1-r^2)(1-r)}\right)^d r^R. \tag{2}
$$
在开盒 $(-B',B')^d$ 内有 $\widehat\mu_F=F-L_F$。特别地，尾项的具体外部延拓无须一致。

## 4　分布谱与常数

取光滑紧支撑截断 $\psi$，在闭球 $|\xi|\le B$ 的开邻域为 1，支撑于上述开盒。对 $X=U,W$，$X=\check\psi*X$。由有限测度与 $L^1$ 核的结合律，
$$
 \mu_F*X=(\mu_F*\check\psi)*X
 =\big[(F-L_F)\psi\big]^\vee*X.
$$
因此只在解析区域乘分布。没有假定 $\widehat X$ 为有限测度，也没有付出 $\|\check\psi\|_1$ 随 $B'\downarrow B$ 增大的代价。$L_F$ 在原点评价只使用窗内零样本。直接用 $\|\mu_F\|_{\rm TV}\|X\|_\infty$ 控制原点余量。

对每个固定整数 $R$ 令 $B'\downarrow B$，恢复 $B$ 下的 $a,b,c,r,D$，即得显式上界
$$
 M_R\le C_+(B,d)\,r^R,\qquad
 C_+=d(K_p+K_q/\sigma)
 \left(\frac{72D}{\sqrt{2c}(1-r^2)(1-r)}\right)^d .
$$
常数保守，尤其在 $B$ 接近端点时。可再与单点粗界 $1/(2\sigma)$ 取小。关键是对 $R,v,t$ 一致，允许方向和正位移模逐窗改变。
