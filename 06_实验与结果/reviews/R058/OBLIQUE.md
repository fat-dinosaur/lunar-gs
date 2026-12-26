# 任意小的两条正交斜位移，共用一个场

[R058](README.md) 追加题。连续光学场 $A=(K\otimes K)*f$，两帧在 $n\in\mathbb Z^2$ 和 $n+d$ 采样。中心差分按每轴单位步长，结构张量取未减均值的梯度外积平均。

**结论。** 每个 $0<t\le1/32$ 都有一个光滑辐射场 $f_t:\mathbb R^2\to[0,1]$，在

$$
d_1=t(1,2),\qquad d_2=t(-2,1)
$$

下给出完全相同的双帧读数。两帧彼此不同。在每一个整数起点的 $5\times5$ 窗内，两个中心差分张量都满足 $\sqrt{\lambda_{\min}}>0.0001044,\ \kappa<1.0031$。第一帧中心差分线性光流方程逐点成立，唯一解为 $d_1$。若实际位移为 $d_2$，估计方向相差直角，误差为 $\sqrt{10}t$。这组结论在每个 t 上使用同一个场比较两个位移，改变 t 时允许重新构造场。

## 构造与幅度

取 $q=4\pi/5,\ a=0.00018,\ k_s=(q,sq),\ s=\pm1$。目标为

$$
Y_n=\tfrac12+a\sum_s\cos(k_s\cdot n),\qquad
Z_n=Y_n+d_1\cdot D_cY_n .
$$

对每一项，第二帧的复乘子为 $E_s=1+\mathrm i t(1+2s)\sin q$。选三个二维频率 $k_s,\ k_s-2\pi e_x,\ k_s-2\pi s e_y$，各自的光学场复幅度依次为 $a(\alpha,\beta,\gamma)$，取实部并叠加半亮。令 $\alpha=1-\beta-\gamma$。三个频率投影到整数格时相同。在两次斜向位移后都要得到 $E_s$，只须解

$$
W_{\ell1}=e^{-2\pi\mathrm i d_{\ell x}}-1,\quad
W_{\ell2}=e^{-2\pi\mathrm i s d_{\ell y}}-1,\quad
W\binom\beta\gamma=
\left(E_s e^{-\mathrm i k_s\cdot d_\ell}-1\right)_{\ell=1,2}.
$$

一阶矩阵为 $-2\pi\mathrm it\bigl(\begin{smallmatrix}1&2\\-2&1\end{smallmatrix}\bigr)\mathrm{diag}(1,s)$。余项绝对值行和与列和均至多 $5(2\pi t)^2/2$，故
$\sigma_{\min}(W)\ge2\pi\sqrt5 t-5(2\pi t)^2/2>10.95t$。
右侧二范数至多 $t[q\sqrt{10}+\sqrt2|1+2s|\sin q]$。再乘 $\sqrt2$ 从二范数换为一范数，得
$|\beta|+|\gamma|<1.36$（正支），$<1.14$（负支）。

对每一频率 $(u,v)$ 将光学复幅度除以 $H(u)H(v)$ 得到辐射场，其中 $H(x)=e^{-9x^2/32}\sin(x/2)/(x/2)$。由 $H(q)>0.12,\ H(2\pi-q)>0.009$，每一点有

$$
|f_t-\tfrac12|<a\left(\frac{4.5}{0.12^2}+\frac{2.5}{0.12\cdot0.009}\right)<0.473 .
$$

这里的粗界只用 $3.14159<\pi<3.14160,\ 0.58<\sin q<0.59$，正弦和指数在 $[0,4]$ 上取 32 次 Taylor 多项式并按下一项控制交替尾部即足够。没有把反滤波后辐射范围留给数值抽样。

## 每窗唯一的线性光流

两个斜向频率的倍频与相互和差频，至少一轴在五个整数上正交。每窗 $J_Y=a^2\sin^2q\,I$。$J_Z$ 的两个特征方向为 $(1,\pm1)$，特征值分别为 $a^2\sin^2 q |E_s|^2$。所以两帧下界成立，条件数至多 $1+9(0.59)^2/32^2<1.0031$。中心差分计算时可使用窗外一格。$J_Y$ 正定，$d_1\ne0$，故 $Z-Y$ 的均方值为 $5t^2a^2\sin^2q>0$。位移趋小时，帧差本身也趋零。

[extension.py](extension.py) 用空间核数值积分重建辐射，核对真采样、线性最小二乘和张量。[记录](extension.json) 中 $t=2^{-5},2^{-7},2^{-10},2^{-14}$ 的最大 LS 坐标误差低于 $8\cdot10^{-14}$。连续区间的证明在上面，四个样点只查实现。

## 为什么不能同时保证真实连续梯度一致良态

下面的限制对任意共享场成立。设 $d_1\ne d_2$ 的第二帧可被同一读数逐点以误差 $\varepsilon$ 解释，$e=(d_1-d_2)/\|d_1-d_2\|$，$R=\max_\ell\|d_\ell\|$。沿位移之间线段积分，$\partial_e A$ 的平均值绝对值至多 $2\varepsilon/\|d_1-d_2\|$。光学场 Hessian 的谱范数一致有界。任一单位方向 u 上，先减去半亮，再把单位面积方箱看成平均，有

$$
|\partial_u^2 A|
\le\tfrac12\|\partial_u^2(G_\sigma\otimes G_\sigma)\|_1
=\frac{\mathbb E|X^2-1|}{2\sigma^2}
=\frac{2\varphi(1)}{\sigma^2},
\qquad X\sim N(0,1),\quad \sigma=3/4 .
$$

由于 Hessian 对称，这就控制梯度的 Lipschitz 常数。与线段平均比较，第一帧任一点均有

$$
|e\cdot\nabla A(n)|\le \frac{2\varphi(1)}{\sigma^2}R
+\frac{2\varepsilon}{\|d_1-d_2\|}.
$$

任何非负归一加权的第一帧真实连续梯度张量，其 $\sqrt{\lambda_{\min}}$ 也满足同一上界。无噪且 $t\to0$ 时该量必趋零。上面的离散张量可以一直保持正下界。这个差异取决于共享场和单位步长差分，若两世界换场则线段积分没有共同的 A。
