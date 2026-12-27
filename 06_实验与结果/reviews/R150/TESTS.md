# R150 · 两条独立下界

[审议结论](README.md) · [乘积、势和上界](FACTORS.md)。两条检验都从实奇样本出发，允许任意实插值函数。证明只用 [FACTORS 第 1–2 节](FACTORS.md) 的粗估计，无须相位振幅的可微余项。正密度区改用有界实部矩形，并以权重消除原点单点误差。缺口区直接对插值函数积分，用每个节点一个定向短块代替整段双符号覆盖。

## 1　公共估计

沿用 $L=\pi/2,\ \kappa=2/\pi,\ \ell=\log\log R,\ \delta=t/R,\ d=\delta A/\ell$，$z=A\tanh u$。带宽为 $\pi-\delta$。对实样本 $f_n=(-1)^na_n$，令

$$
 C_0(z)=\frac1\pi\sum_{|n|\le R}\frac{a_n}{z-n},
 \quad G(z)=\sin(\pi z)C_0(z),\qquad
 V(z)=g(z)/\sin(\pi z)-C_0(z).
$$

本页 $C_0$ 指所有样本的有理和。只需考虑 $\|g\|_\infty\le2\log R$。全轴增长界 $|g(x+iy)|\le\|g\|_\infty e^{(\pi-\delta)|y|}$ 来自 [R136/cardinal.tex](../R136/cardinal.tex) 末段或 [R143/main.tex](../R143/main.tex) 第 134–144 行。先用在闭带邻域恒为一的光滑截断给整延拓粗界，再在半圆上加微小指数余量和一次有理衰减，依次放大半径及去掉两项正则化。这个界对每个固定 R 成立，不需截断核导数对 R 一致。

对 $|\Im z|\ge1$，

$$
 |g(z)/\sin(\pi z)|\lesssim e^{\ell-\delta|\Im z|},\qquad
 |C_0(z)|\lesssim 1+\log(1+R/|\Im z|).
$$

$V$ 在全部记录整数可去。在 $|\Re z|\le R+1/2$ 上 $|V|\lesssim e^\ell$，低处用半整数竖边与高度 1 的矩形最大值原理。因此在离两竖边有固定比例 R 的实段上，$|V'|\lesssim e^\ell/R$。只有 V 可以低代价地从零点移动至相邻半格。

## 2　正密度区用有限矩形和局部周期比较

取 $0<c<\kappa,\ \alpha>\kappa,\ A=R+1/2$，$t/\ell\to c$。选 $\phi(u)=\alpha u-d\tanh u$，$D=L\alpha>1$，用 [PRODUCT (4)](../R146/PRODUCT.md) 的实节点乘积 J，$\ell\phi(v_j)=j\pi$。实轴上 $\phi'\ge\alpha-d$ 有固定正下界，取 $J'(0)>0$，则 $\operatorname{sgn}J'(v_j)=(-1)^j$。

**固定高度。** 选常数 $0<y_0<y_1<L$，使 $\alpha y_1>1$，$\alpha y_0-d\tan y_0>0$，后式对所有大 R 有固定裕量。取固定小 $\tau>0$ 使

$$
 \alpha y_1>1+\tau y_1^2,\qquad
 \alpha y_0-d\tan y_0>\tau y_0^2.
$$

选固定大 $U_0$，使 $\tau(U_0^2-y_1^2)>2$ 且在 $|x|\ge U_0,\ 0\le y\le y_1$ 上 $\Im\phi(x+iy)\ge0$。这是因为 $\Im\tanh(x+iy)=\sin(2y)/(\cosh(2x)+\cos(2y))$。取 $U\in[U_0,U_0+1]$ 使 $\ell\phi(U)\in\pi(\mathbb Z+1/2)$，其对称竖边也远离节点。积分

$$
 \frac{u^2 e^{-\tau\ell u^2} V(A\tanh u)}{J(u)}
$$

于 $|\Re u|\le U,\ |\Im u|\le y_1$ 的矩形。除 $v_j$ 外无极点。因 $u^2$，$v_0=0$ 不贡献留数。紧矩形下列估计的常数可以依赖 $U_0,y_0,y_1$，与 R 无关。

1. 水平边上 $|\Im z|\gtrsim R$，拆出 $g/\sin$ 和 $C_0$。由 $C(x,y)=D-\Im\phi(x+iy)$ 对 $y>0$ 成立，$1/J$ 的 $d\ell\Im\tanh u$ 正好抵消 $g/\sin$ 的衰减。上边后者积分至多 $\exp((D+1-\alpha y_1+\tau y_1^2)\ell+O(1))$，下边由共轭同理。
2. 仅把有理项的水平线移到同侧高度 $y_0$。中间无极点，$C_0=O(1)$。其积分至多 $\exp((D-\alpha y_0+d\tan y_0+\tau y_0^2)\ell+O(1))$，另加竖向连接段。
3. 竖边上有 $1/|J|\le\exp(D\ell+O(\log\ell))$，在 $|y|\le1/\ell$ 用离点截平界。$|y|\le\pi/4$ 时 $|\Re z|\le A$，更高处 $|\Im z|\gtrsim R$，故 $|V|=O(e^\ell)$。所有竖边及连接段均至多 $\exp((D+1-\tau(U_0^2-y_1^2))\ell+O(\log\ell))$。

以上每项都小于 $e^{(D-\nu)\ell}$，$\nu>0$ 固定且可减小。令

$$
 W_j=v_j^2e^{-\tau\ell v_j^2}/|J'(v_j)|,\qquad
 W=\sum_{0<|v_j|<U}W_j .
$$

删点粗估计给 $|J'(v_j)|^{-1}=\exp(D\ell+O(\log\ell))$。单取 $j=1$ 就有 $W\ge\exp(D\ell-O(\log\ell))$。留数定理遂给

$$
 \frac1W\sum_{0<|v_j|<U}(-1)^j W_j V(x_j)=o(1),\qquad x_j=A\tanh v_j .
 \tag{1}
$$

节点总数 $O(\ell)$，归一化后 $\sum W_j v_j^2/W=o(1)$，因为任意固定正距离外都有指数抑制。此处未以 $o(1)$ 的小权重直接丢弃 $O(\log R)$ 的观测。

**重新计算全部保留节点的峰。** 取 $v_j$ 直到 $|v_j|\le U_0+2$。对正 j 令 $b_j=\lceil x_j\rceil-1/2$，$b_{-j}=-b_j,\ b_0=1/2$。连续两个断点之间的正整数取 $a_n=(-1)^j$，下标 j 对应左端 $b_j$。其余正整数取零，作奇反射并置 $a_0=0$。这些节点对应的实位置均距记录端点至少固定比例 R，虽比例可很小。对每个 $|v_j|<U$，

$$
 D_j=\frac{\pi A}{\ell(\alpha\cosh^2v_j-d)}\asymp R/\ell,\qquad
 |b_{j\pm k}-b_j|=kD_j+O(k^2D_j/\ell+1)
$$

对 $1\le k\le m=\lfloor\ell^{1/3}\rfloor$ 一致成立。由 $x_j$ 对连续下标的二阶导数 $O(R/\ell^2)$ 得此式，额外的固定宽度容纳全部 m 个邻居。$V(x_j)$ 换成 $V(b_j)$ 损失 $O(e^\ell/R)$。

暂取 $a_0=-1$ 补成变长方波。比较 $(-1)^{j+1}C_0(b_j)$ 与在此半格对齐的等宽方波，每块 $N_j$ 为 $D_j$ 最近整数，两侧首项符号均为正。第 k 个断点的整数误差至多 $O(k^2D_j/\ell+k)$，相应的倒距离误差至多 $O(k/\ell+1/D_j)$。前 m 块总误差 $O(m^2/\ell+m/D_j)=o(1)$。两种数组任一区间上的和均为 $O(R/\ell)$，因为未取整的变长块长度沿正轴递减，全部取整代价 $O(\ell)$。故两尾由分部求和均为 $O(1/m)$。

等宽方波按每侧距离 $r+1/2+kN$ 求和，$0\le r<N$。两侧配合 $r\leftrightarrow N-1-r$ 后用

$$
 \sum_{k\in\mathbb Z}\frac{(-1)^k}{s+k}=\pi\csc(\pi s),\qquad 0<s<1
$$

得到 $N^{-1}\sum_{r=0}^{N-1}\csc(\pi(r+1/2)/N)$。恒等式可由 $\pi\csc(\pi z)/(z+s)$ 在半整数大正方形上的留数得出，水平边指数小，竖边积分 $O(1/M)$，M 为半边长。逐侧先按完整块截断，故未任意重排条件收敛级数。恢复 $a_0=0$ 对 $j\ne0$ 仅损失 $O(\ell/R)$。按 [FACTORS 第 4 节](FACTORS.md) 的余割和复算，

$$
 (-1)^{j+1}C_0(b_j)
   =\kappa\{\log D_j+\gamma+\log(8/\pi)\}+o(1)
$$

对整个保留紧段的非零 j 一致。由于 $\log(D_0/D_j)=O(v_j^2)$，(1) 加权后给

$$
 \|g\|_\infty\ge
 H_R-\kappa\log(\alpha-c)+o(1).
$$

最后才取 $\alpha\downarrow\kappa$。这个独立下界不需要 [PRODUCT (8)](../R146/PRODUCT.md)、接近割口的取整估计或原点权重的精密归一化。

## 3　缺口区直接检验插值函数

固定 $\kappa<c<1$，沿用 [GAP 7–18](../R146/GAP.md) 的记号。取 $0<s<\lambda$，取 $a<a_*$ 足够靠近 $a_*$，再取小的固定 $\epsilon>0$，令 $A=(1-\epsilon)R$。则对实际 $d=(1-\epsilon)t/\ell$ 有

$$
 D=Ld\sqrt{1-a^2},\quad F=d(a+\sqrt{1-a^2}\arccos a),
 \qquad F>1,\quad F>D+s ,
$$

两处都有固定裕量。取相位平移 $\theta=1/2$，节点对称，$J$ 在中央缺口取正号。配对正负因子可见 J 为偶函数。与原证明不同，以下不对辅助样本有理项单独移线。

### 3.1　只在积分需要的地方放置辅助数据

取固定 $\mu>0$ 使 $1+\mu L^2<F$ 且有固定裕量。选充分大的固定 $U_0$，再取 $U\in[U_0,U_0+1]$ 使 $\pm U$ 距全部实节点至少 $\eta/\ell$。由最小间距可办到。$U_0$ 也取到 $\tanh U_0>a$。在矩形 $|\Re u|\le U,\ |\Im u|\le L-1/\ell$ 上考虑

$$
 \mathcal I(u)=\frac{u e^{-\mu\ell u^2}}{J(u)}
               \frac{g(A\tanh u)}{\sin(\pi A\tanh u)}.
 \tag{2}
$$

设 $x_j=A\tanh v_j$，只用 $|v_j|<U$ 的 $O(\ell)$ 个实节点。它们距同侧竖边实交点及彼此均至少常数乘 $R/\ell$，因 $\operatorname{sech}^2 x$ 在这一固定区间有正下界。给定

$$
 h_0=R e^{-2\ell},\qquad w=\lfloor R e^{-4\ell}\rfloor,\qquad
 c_j=\frac{v_j e^{-\mu\ell v_j^2}}{J'(v_j)} .
$$

- 中央 $0<|n|\le aA/3$ 取 $a_n=\operatorname{sgn}n$。
- 每个正节点取距 $x_j+h_0$ 最近的半整数 $b_j$，平局选小者。令 $\sigma_j=-\operatorname{sgn}c_j$，在 $b_j$ 左右各 w 个整数上取 $a_n=\sigma_j\operatorname{sgn}(b_j-n)$。负侧奇反射。因 $c_j$ 在对称点同号，反射恰给负侧所需的相同 $\sigma_j$。
- 其余样本全为零，$f_n=(-1)^n a_n$。中心、各辅助块互不相交，全部落在积分矩形实交区间内。每个节点距对应辅助块为 $(1+o(1))h_0$。符号和位置都在假设存在低峰插值之前固定。

### 3.2　实节点只需单边限制

反设 $\|g\|_\infty\le\kappa\log R+e^{s\ell}$。与自身块相乘后，$\sigma_j C_0(b_j)$ 至少为 $\kappa\log w-O(1+\log(R/w))=\kappa\log R-O(\ell)$。因为自身块两侧倒距离同号，其余样本即使全逆向也只能损失对数尾。因此

$$
 \sigma_j V(b_j)\le e^{s\ell}+O(\ell),
 \qquad
 \sigma_j V(x_j)\le e^{s\ell}+O(\ell).
$$

第二式由 $V'=O_\epsilon(e^\ell/R)$ 及位移 $O(h_0)$ 得出。若 $x_j$ 恰为整数，那里样本为零，$g/\sin$ 取可去值。此处 $C_0$ 的中央部分因相距正比例 R 为 $O_a(1)$，各辅助块总计 $O(\ell w/h_0)$。于是 (2) 在所有节点的留数下界为

$$
 \sum_j c_j\frac{g(x_j)}{\sin\pi x_j}
 \ \ge -\exp((D+s)\ell+O(\log\ell)).
 \tag{3}
$$

此处利用 $|J'(v_j)|^{-1}\le e^{D\ell+O(\log\ell)}$ 及 $\sigma_j=-\operatorname{sgn}c_j$。未证明双侧小量，也无需双侧小量。

### 3.3　整数样本的留数

其余可能的极点在 $u_n=\operatorname{artanh}(n/A)$，非零样本的留数为

$$
 \frac{u_n e^{-\mu\ell u_n^2}a_n}
      {\pi A\operatorname{sech}^2 u_n\,J(u_n)} .
 \tag{4}
$$

分母中的导数因子不可省去。中央样本的留数同为正。只保留 $A/\sqrt\ell\le n\le 2A/\sqrt\ell$，有 $u_n\asymp\ell^{-1/2}$，$e^{-\mu\ell u_n^2}\gtrsim1$，$\ell C(u_n,0)\ge F\ell-O(1)$。因此中央留数和至少为 $\exp(F\ell-O(\log\ell))$。

对节点 j 旁的一个辅助样本有 $|u_n-v_j|\asymp e^{-2\ell}$，且 $u_n$ 仍在势为 D 的支撑上。正节点对应的块都向外偏，负节点反射后也向外偏。删去此节点的因子，其余点距 $u_n$ 至少常数乘 $1/\ell$。由 [FACTORS 第 2 节](FACTORS.md) 得

$$
 |1/J(u_n)|\le \exp((D+2)\ell+O(\log\ell)).
$$

这里 $2\ell$ 是把该因子放回的代价。因所有点在固定紧区间，$A\operatorname{sech}^2u_n\gtrsim R$。乘以 $O(\ell w)$ 个辅助样本后，辅助留数绝对和至多 $\exp((D-2)\ell+O(\log\ell))$，远小于中央正项。故 (3) 和辅助样本均不足以抵消 (4) 的中央部分。

### 3.4　围道积分

实窗外未指定的整数对应割线外实点，不进入矩形。对水平边，$|\Im z|\gtrsim R/\ell$。由 $P=O(1/\ell)$ 及 $\Re S-|\Im\tanh u|=O(1/\ell)$，增长界与乘积约去 $e^{\delta|\Im z|}$，积分至多

$$
 \exp((1+\mu L^2)\ell+O(\log\ell)).
$$

竖边不能把 $g/\sin$ 在每个近实点都当作有界函数。这里 $\Re\tanh(U+iy)\ge\tanh U$，故竖边距全部非零样本至少常数乘 $R/\ell$，$C_0=O(\ell)$。对足够大的固定 $U_0$，$|\Re z|\le A\coth U_0<R$，所以 $V=O(e^\ell)$。同时 $1/|J|\le e^{K\ell}$，常数 K 可对所有充分大的 $U_0$ 统一取值，因为竖边 $\Re S$ 有统一上界，密度有界且离点截平误差为 $O(\log\ell)$。取 $U_0$ 使 $\mu(U_0^2-L^2)>K+2$，竖边积分可忽略。选参时先固定 $a,\epsilon,\mu$，再定 $U_0$，最后让 R 增大即可。

由于 $F>\max(1+\mu L^2,D+s)$，围道积分除以 $2\pi i$ 的模长严格小于留数总和的下界，矛盾。由此独立排除 $\mathcal M_R\le\kappa\log R+e^{s\ell}$ 量级的低峰解。若将最小峰值定义为下确界，不要求取到，先换成任意 $s'\in(s,\lambda)$ 即得严格下界。
