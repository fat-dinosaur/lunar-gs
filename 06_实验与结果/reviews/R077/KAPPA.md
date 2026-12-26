# R077　微分器常数的独立化简

总控在本审查期间转告了 $\kappa_B=\gamma_E-\log h$ 这一候选值。下面不使用其他审稿文件，从频带外的端点过渡区复核。记 $P_R,c_k,A_R$ 如[目标定理第 2、3 节](../../../01_基础知识/bandlimited_noise/THEOREM.md)，$h=\cos(B/2)$。

由交替符号和余切积分，
$$
 A_R=\frac1\pi\int_0^\pi P_R(\pi-y)\cot(y/2)\,dy .
$$
记 $D_R(y)=\pi-y-P_R(\pi-y)$。在零端小邻域，令
$$
 \gamma(y)=\operatorname{arcosh}\frac{1-L+\cos y}{L}
  =-\log q-y^2/(4h)+O_B(y^4).
$$
利用该邻域内 $T_k(\cosh\gamma)=\cosh(k\gamma)$，对 $0<y$ 有
$$
 D_R(y)=\sin y\sum_{k\ge R}c_k\cosh(k\gamma(y)).
$$
将 $\cosh(k\gamma)$ 写回 $T_k((1-L+\cos y)/L)$ 后，级数在 $0<y<\pi$ 成立，理由同 [SPLIT 第 3 节](SPLIT.md)。$c_k=q^k\sqrt{\pi/(hk)}(1+O_B(k^{-1}))$。故对固定 $u>0$，置 $a_R=2\sqrt{h/R}$，由 Riemann 和
$$
 \lim_{R\to\infty}D_R(a_Ru)
 =\sqrt\pi u\int_1^\infty z^{-1/2}e^{-u^2z}dz
 =\pi\operatorname{erfc}(u).
$$
对小 $y$ 有 $|D_R(y)|\le C_B e^{-c_B R y^2}$，由 $y\sum_{k\ge R} k^{-1/2}e^{-c k y^2}$ 得到。远离零的尾项一致指数小。而 $|P_R(\pi-y)|\le C_B\sqrt R\,y$ 控制 $u\downarrow0$。

先从积分中扣除在 $y\ge a_R$ 保留的完整锯齿部分。分部积分及 $\int_0^\pi\log\sin(y/2)\,dy=-\pi\log2$ 给
$$
 \frac1\pi\int_{a_R}^\pi(\pi-y)\cot(y/2)\,dy
 =-2\log a_R+o(1).
$$
余项按上述支配界取极限得到
$$
 2\int_0^1\frac{\operatorname{erf}u}{u}du
 -2\int_1^\infty\frac{\operatorname{erfc}u}{u}du
 =-\frac4{\sqrt\pi}\int_0^\infty e^{-u^2}\log u\,du
 =-\psi(1/2)=\gamma_E+2\log2.
$$
最后一步由 Gamma 倍增公式或半整数调和和得到。合并即
$$
 A_R=\log R+\gamma_E-\log h+o(1).
$$
若保留目标定理 $c_kJ_k=1/k+O_B(k^{-2})$ 的尾和估计，余项为 $O_B(1/R)$。这里的 $h$ 是 $\cos(B/2)$，不能漏掉过渡区尺度中的 $2\sqrt h$。
