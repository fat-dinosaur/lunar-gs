# 有限正交族的最优临界窗

**结论。** 对所有 $n\ge1,\ 0\le r\le1$，取 $a_i=\sqrt{1-r^2}e_0+r e_i$，$1\le i\le n$，$e_0,\ldots,e_n$ 正交归一。令 $K\to\infty,\ K=O(\log c)$。用 [R181 记号](../R181/README.md)，则

$$
\sup_{n,r:\ cV\le K}(R-J)_+
=(e^{-\gamma}+o(1))\,\frac{K e^{K/2}}{c^2}.
$$

其中 $\gamma$ 为欧拉常数，所有对数均为自然对数。特别 $K=4\log c-2\log\log c+s+o(1)$ 时，上确界趋于 $4e^{s/2-\gamma}$。若希望这个极限为给定 $p>0$，需 $s=2\gamma+2\log(p/4)$。这是归一尾比的绝对差，不是误报概率本身。

## 1. 极值中心、尺度和漂移

设 $H_m$ 为 $m$ 个独立标准正态的最大值，$\mu_n=\mathbb EH_n$，$b=cr,\ L=b\mu_n$。$n\to\infty$ 时取 $u=Q^{-1}(1/n)$。对 $m=n,n-1$ 均有

$$
G_m=u(H_m-u)\ \Longrightarrow\ G,\quad
\Pr(G\le x)=\exp(-e^{-x}),\qquad
\mathbb EG_m=\gamma+o(1),\qquad
\mu_n=u+\gamma/u+o(1/u).
$$

固定 $x$ 时 $nQ(u+x/u)\to e^{-x}$，由直接乘积得分布极限。对 $x\ge0$，右尾由风险率积分至多 $e^{-x}$。对 $0\le x\le u^2$，左尾至多 $\exp(-e^{x/2}/2)$，因为 $Q(u-x/u)/Q(u)\ge e^{x-x^2/(2u^2)}$。更远处写 $x=u^2+uv$，$v\ge0$，左尾至多 $(e^{-v^2/2}/2)^m$，其中 $Q(v)\le e^{-v^2/2}/2$ 也由风险率积分得出。因此任意固定正阶绝对矩都收敛。极限均值为 $\mathbb E[-\log E]=-\int_0^\infty e^{-x}\log x\,dx=\gamma$，$E$ 为单位指数随机变量。Mills 公式还给

$$
n=(1+o(1))\sqrt{2\pi}\,u e^{u^2/2},\qquad
\log n=u^2/2+\log u+\tfrac12\log(2\pi)+o(1).
$$

这里保留 $u$ 因子，不能直接用 $\log n\sim u^2/2$ 反推常数。

## 2. 正交竞争相的逐项计算

[一维核](KERNEL.md) 的 $\Lambda(x)=n\Phi(x)^{n-1}$，故 $(R-J)/n=\mathbb E D_b(H_{n-1})$。设 $d=u(b-u)$ 有界，$u=o(c)$，则 $L=u^2+d+\gamma+o(1)$，$b(H_{n-1}-b)=(b/u)(G_{n-1}-d)$。由核的紧集展开和全实轴一次增长控制，截尾后有

$$
\frac{c^2(R-J)}{n u\phi(0)}
=1+\frac{d-\gamma}{2}+o(1).
$$

这里的 $1$ 来自 $c(S_c-c)$ 的均值，$-\gamma/2$ 来自训练竞争者的极值漂移。两者与 $d/2$ 同阶。代回点数和预算，

$$
\frac{c^2(R-J)}{L e^{L/2}}=
e^{-\gamma}(1+z)e^{-z}+o(1),
\qquad z=(d-\gamma)/2.
$$

有界漂移的上界为 $e^{-\gamma}$，唯一最优漂移 $d=\gamma$。在精确预算 $K$ 下，取 $n$ 为 $1/Q(\sqrt{K-2\gamma})$ 的最近整数，$b=K/\mu_n$。相对取整误差趋零且 $h(u)\ge u$，故 $u^2=K-2\gamma+o(1)$，从而 $d=\gamma+o(1)$，$b^2=K+o(1)$。若需额外限制 $b^2\le K$，用 $b=\min(K/\mu_n,\sqrt K)$ 仍有 $L=K+o(1)$，漂移极限不变。最优位置满足

$$
\log n=K/2+\tfrac12\log K+\tfrac12\log(2\pi)-\gamma+o(1).
$$

## 3. 排除全部其他漂移

对任意预算内序列取子列。$n=1$ 或 $r=0$ 时差为零。$L$ 有界时由 [R181 小宽度界](../R181/BOUNDS.md#L119) 得 $O(c^{-2})$，对增长预算可略。故只需 $L\to\infty$。$n\ge2$ 时 $\mu_n\ge\mu_2>0$，总有 $b=O(\log c)$，故最终 $r<1$。

- 若 $n$ 有界，核的全轴第二界给 $O_n((b+b^2)/c^2)$，除以 $L e^{L/2}/c^2$ 后趋零。
- 若 $n\to\infty$ 且 $d=u(b-u)\to+\infty$，则 $L\ge bu$ 最终成立。对 $G=G_{n-1}$，$b(H_{n-1}-b)=(b/u)(G-d)$。全轴第一界和 Mills 公式给
  $c^2|R-J|/(L e^{L/2})\le C e^{-d/2}[1+(b/u)(1+d)]\to0$，因为 $b/u\le1+d$。
- 若 $n\to\infty$ 且 $h=u(u-b)\to+\infty$，则 $bu\to\infty$。当 $b\le u/2$ 时 $b(u-b)\ge bu/2$，否则 $b(u-b)\ge h/2$。两种情况都趋于无穷。由一次交叉，正贡献只可能来自 $H_{n-1}\le b+4/b$，即 $G\le-h+4u/b\le-h/2$。这里若 $b$ 既不有界也不趋无穷，可再取子列。在正贡献区，$c^2(D_b)_+/b\le C(1+|G|)$，因为 $b/u\le1$ 且 $b(H_{n-1}-b)=(b/u)(G+h)\le4$。故归一化后至多为
  $C e^{h/2}\mathbb E[(1+|G|)\mathbf 1_{\{G\le-h/2\}}]\to0$。最后用 Cauchy 不等式和第一节的双指数左尾，$h/2\le u^2$。

余下漂移有界，此时 $u^2=O(\log c)$，第二节适用。最后 $L e^{L/2}\le K e^{K/2}$。这完成全族上界，未要求最优序列预先满足 $b\sim u$。
