# 交替权和常数的闭式

沿用[一维稿第 2、3 节](../../../01_基础知识/bandlimited_noise/THEOREM.md) 的记号。固定 $0<B<\pi$。直接由两个 Laplace 主项乘积可知 $c_k J_k-1/k=O_B(k^{-2})$，因而
$$
\kappa_B-\gamma_E=\lim_{\delta\downarrow0}
\left(\sum_{k\ge0}c_k J_k(1-\delta)^k+\log\delta\right).
$$
将 $J_k$ 的积分代入，$\delta>0$ 时绝对收敛。设
$$
z(y)=(\cos y+1-L)/L,\qquad
I_\delta(y)=\frac{1+\cos y}{\pi}
\sum_{k\ge0}c_k(1-\delta)^k T_k(z(y)).
$$
在任意 $[a,\pi]$、$a>0$ 上，收敛一致且可令 $\delta=0$。由频带内公式解析延拓到 $0<y<\pi$ 得
$$
I_0(y)=\frac{(\pi-y)\cot(y/2)}{\pi},\qquad
\int_a^\pi I_0(y)\,dy=-2\log a+o(1)\quad(a\downarrow0).
$$
最后一步分部积分，用 $\int_0^\pi\log\sin(y/2)\,dy=-\pi\log2$，此式由正余弦对称和倍角立即得到。

零端小固定邻域内 $z>1$。写 $g=\operatorname{arcosh}z$，
$\lambda=-\log(1-\delta)+g(0)-g(y)$。代入
$c_k=q^k\sqrt{\pi/(hk)}(1+O_B(1/k))$、
$T_k(z)=\cosh(kg)$，衰减支与余项的和一致有界。因 $u^{-1/2}e^{-\lambda u}$ 正且递减，积分与正整数和的差至多 $\int_0^1u^{-1/2}du$。所以
$$
I_\delta(y)
=\frac{1+\cos y}{2\sqrt{h\lambda}}+O_B(1)
=\frac{2}{\sqrt{y^2+4h\delta}}+O_B(1).
$$
最后一步用了 $\lambda=\delta+y^2/(4h)+O_B(\delta^2+y^4)$。这里的误差对 $\delta,y$ 同时趋零一致有界。因此对小固定 a，有
$$
\int_0^a I_\delta(y)\,dy
=2\operatorname{arsinh}\frac{a}{2\sqrt{h\delta}}+O_B(a)
=2\log a-\log(h\delta)+o_{\delta\to0}(1)+O_B(a).
$$
先令 $\delta\downarrow0$，再令 $a\downarrow0$，得到
$$
\boxed{\kappa_B=\gamma_E-\log\cos(B/2).}
$$
例如 $B=\pi/2$ 时约为 $0.9237892552$。当 $B\uparrow\pi$ 时此项发散。固定带宽的余项不能直接拿去交换带宽和窗宽极限。
