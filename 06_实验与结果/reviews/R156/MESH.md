# 两翼质心格与平方根边界

[参数](SCALE.md) · [上界](UPPER.md) · [下界](LOWER.md)

在 $[\beta,\infty)$ 和 $(-\infty,-\beta]$ 两翼分别从有限端点起，按 [式 (1)](SCALE.md) 的密度 m 分成质量为一的格。每格 $I_i$ 记长度 $w_i$，以
$v_i=\int_{I_i} v m(v)\,dv$ 为质心。节点集对称。允许把 $|v_i|\le2\ell$ 的节点对称移动至多 $C e^{4\ell}/R$，仍记 $v_i$。取偶乘积
$$
J(u)=\exp(-d\ell\operatorname{sech}u)
\prod_i \pm\tanh((u-v_i)/2),
\qquad Q_i(u)=\frac{J(u)}{\tanh((u-v_i)/2)} .
$$
两尾实符号令因子趋于一，成对取使 $J(0)>0$。固定 R 时两尾节点至少线性远离零，乘积局部一致收敛。开条带 $|\Im u|<L$ 内只有列出的简单实零点。有限条带边界上除 $u=\pm iL$ 外有连续延拓。以下比较常数不随 R 或节点变化。

## 格长

正翼自内向外编号 $i\ge1$。写 $y=v-\beta\ge0$，当 $0\le y\le1$ 时
$$
m(\beta+y)\asymp\ell\sqrt y\,(a+y)^{3/2},\qquad
\int_\beta^{\beta+y}m\asymp y\,m(\beta+y).
$$
当 $y\ge1$ 时 $m\asymp\ell$。于是
$$
w_i\asymp
\begin{cases}
a X^{-2/3}i^{-1/3},&1\le i\le X,\\
\ell^{-1/3}i^{-2/3},&X<i\le\ell,\\
1/\ell,&i>\ell .
\end{cases}
\tag{5}
$$
确实，累计质量在 $y=a,1$ 处分别可比于 $X,\ell$。求逆后，首格由第一段积分给出，其余在质量坐标 $[i-1,i]$ 上求逆函数导数的积分，跨段时两式同阶。格长非增，$w_j/w_i\lesssim(i/j)^{2/3}$ 对 $1\le j\le i$ 成立。格内密度上确界 $\lesssim1/w_i$，故质心到两端距离均 $\gtrsim w_i$，移动后仍然如此。还将用到对 $v\in I_i$ 的界
$$
\frac{h}{1+(v/a)^2}\lesssim w_i,\qquad
b(v):=\frac1{\ell(a^2+\tanh^2v)}\lesssim w_i\lesssim h_e .
\tag{6}
$$
这是因为当 $|\tanh v|\ge2a$ 时 $w_i\asymp1/(\ell\tanh^2v)$，其余格长至少常数乘 h。$h\le h_e$ 且 $h_e/a=X^{-2/3}\to0$。

## 实轴势

有
$$
\begin{aligned}
|J(x)|&\asymp e^{-D\ell-E(x)} &&(|x|\le\beta),\\
|Q_i(x)|&\asymp e^{-D\ell}/w_i &&(x\in I_i),\\
|J(x)|&\le C e^{-D\ell-E(x)} &&(x\in\mathbb R),\\
|J'(v_i)|&\asymp e^{-D\ell}/w_i .
\end{aligned}
\tag{7}
$$
为核对，比较 $\sum_jg_0(x-v_j)$ 与 $\int g_0(x-v)m(v)\,dv$。先不动节点。若 $x\in I_i$，本格积分为 $\log(1/w_i)+O(1)$，由密度上界和对数奇性缩放得到。删去本格节点后少了这一项。相邻格的积分、质心点值也各为 $\log(1/w_i)+O(1)$，差有界。若 x 在一翼外，该翼首格以到端点距离 z 计，积分和点值在 $z\le w_1$ 时同为 $\log(1/w_1)+O(1)$，在 $z>w_1$ 时由核在此格的振幅有界即可。

远格质心消去泰勒式的一阶项，误差至多
$C(w_j/\operatorname{dist}(x,I_j))^2$。同翼 $j\ge i+2$ 时括号内至多 $1/(j-i-1)$。当 $j\le i-2$ 时它至多 $C(i/j)^{2/3}/(i-j-1)$，平方和有界，因为 $j\le i/2$ 的部分至多 $C i^{-2/3}\sum_{j\ge1}j^{-4/3}$。对于翼外的 x，该翼 $j\ge2$ 的比值至多 $1/(j-1)$。这里仅用了 $|g_0''(x)|\lesssim1/x^2$。移动节点不改变近格的比较，远格中总变化 $\lesssim\ell^3e^{4\ell}/R=o(1)$，因为只动 $O(\ell^2)$ 个点，每点与 x 至少相隔常数乘 $1/\ell$。由 (1) 得 (7)，其中 $J'(v_i)=Q_i(v_i)/2$。

## 局部对数导数

对充分小的固定 $c_1>0$，
$$
|(\log|Q_i|)'(x)|\lesssim 1/w_i
\quad (\operatorname{dist}(x,I_i)\le c_1 w_i),\qquad
|(\log|J|)'(x)|\lesssim 1/h
\quad (|x|\le\beta).
\tag{8}
$$
第二个界也可延至越过端点 $c_1 w_1$ 的范围，酌减 $c_1$。

在第一个范围内删去本格后，其余节点离 x 至少常数乘 $w_i$。将离散对数导数同连续势 (1) 的导数比较。对 $|z|\le c_2w_i$ 有
$$
|m(x+z)-m(x)|\lesssim w_i^{-1}\sqrt{|z|/w_i}.
$$
在离端点 $O(w_i)$ 的格由平方根公式及 $w_1\asymp a X^{-2/3}$ 直接得到，延伸到缺口内取密度零。离端点更远用 $|m'|\lesssim m(1+1/\operatorname{dist}(x,\{\pm\beta\}))$ 及相邻尺度可比。故 $g_0'$ 的局部奇核主值积分为 $O(1/w_i)$，可通过对称截断再取极限求连续导数。两侧远段上 $g_0'$ 的总变差和端值为 $O(1/w_i)$，任意区间的实际点数与质量之差有界，分部积分给同阶误差。连续导数在翼上为零，在伸入缺口的 $O(w_1)$ 内由 (1) 得 $|E'|\lesssim\ell a^{3/2}\sqrt{w_1}=O(1/w_1)$。这证明第一式，也控制头一格边沿未删的 J，因为最近零点仍距端点常数乘 $w_1$。缺口更深处所有节点及连续密度均离 x 至少常数乘 $w_1$，直接用总变差界与 (2) 即得第二式。

## 不可随意平移全局分位格

若从两翼端点取质量坐标 $j+\theta$ 和 $j+1-\theta$（$j=0,1,\ldots$，固定 $0<\theta<1$），在正端点 $\beta$ 处一般有
$$
\log(1/|J(\beta)|)-D\ell
=\frac23(1/2-\theta)\log X+O_\theta(1).
\tag{9}
$$
这里 J 指这个替代格的乘积。令 V 为正翼累计质量的反函数。$f_\pm(s)=g_0(V(s)\mp\beta)$ 均递减且凸，因 V 递增且凹。对 $j\ge1$，每格点值与积分之差求和为
$(1/2-\theta_\pm) f_\pm(1)+O(|f_\pm'(1)|)$，其中 $\theta_+=\theta,\theta_-=1-\theta$。这由每段先减去连接端点的直线，再对导数变差求和得到。$|f_\pm'(1)|=O(1)$，零号格误差也有界，因 $V(s)-\beta\asymp w_1 s^{2/3}$ 对 $0<s\le1$ 成立。最后 $f_+(1)=\log(1/w_1)+O(1)$，$f_-(1)=\log(1/a)+O(1)$，即得 (9)。总点数误差小本身保不住本题所需的势误差。
