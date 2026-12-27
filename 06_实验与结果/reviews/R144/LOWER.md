# R144 · 留数下界、局部峰值和取整

以下行号对应 `3448281` 的 [R136/lower.tex](../R136/lower.tex)。固定 $0\le Rh\le C\ell$，$\ell=\log\log R$，$\kappa=2/\pi$，$\mathcal H(s)=\kappa(\log(1/s)+\gamma+\log8)$。估计允许依赖固定的 $C$。本页用实奇数据检验**任意**实延拓。证明所用的商、中心样本和尾权分别是三个容易产生常数误差的位置。

## 1. 两个可复现的反例及其作用域

- **第 28–29 行的割点须按本节重设。** 令 $g=G_d+\operatorname{sinc}(z-R-1)$，带宽 $\pi$，满足窗口数据，峰值至多 $\kappa\log R+O(1)<2\log R$。此时 $V=(-1)^{R+1}/(\pi(z-R-1))$。若把 “the slit plane used above” 读成 [upper.tex 第 7 行](../R136/upper.tex) 的 $A=R(1+1/\ell)$，域内出现真极点。按本节第 5 行 $A=R+1/2$ 则极点在割线上。建议直接写 “on the plane cut along the real rays starting at $\pm(R+1/2)$ and extending outwards”。后文实际使用正确的 $A$。
- **第 18–20 行的跳点不能量化到所有整数 $j$。** 固定 $R$ 后 $x_j\uparrow R+1/2$，故充分大的 $j$ 同有 $b_j=R+1/2$，那里没有两个窗内样本可分。只应称 $J$ 和所需相邻块的边界为样本间跳点，适用性由第 96–103 行证明。正轴零点若恰在整数 $n$，规定该整数属于右块，故跳在 $n-1/2$。负轴用镜像，不能两边都独立向右取值。

这两个反例针对扩大后的读法。下面核实实际积分和求和都留在有效区域。

## 2. 第 22–82 行的轮廓和移点

$g-G_d$ 在规定整数均为零。$|\Im z|\ge1$ 时 $|\sin\pi z|\gtrsim e^{\pi|\Im z|}$，在 $\Re z=\pm A$ 上绝对值为 $\cosh(\pi\Im z)$。其余矩形用最大模，得 $|V|\lesssim\log R\,e^{h|\Im z|}$。商在远处实整数未必可去，因此不把这条界推向整条实轴。

令 $u=x+iy$。在开条带中
$$
 A\tanh u=A\frac{\sinh 2x+i\sin 2y}{\cosh 2x+\cos 2y}.
$$
$\Im q$ 与 $y$ 同号，$|\Im q|=h|\Im z|+\omega|y|$。只有实轴零点，且 $q'(u_j)=hA\operatorname{sech}^2 u_j+\omega\asymp_C\ell$。在长度一的实区间 $[\ell-1,\ell]$ 上相位增长超过 $\pi$，可选所需的 $U$。相邻零点间距 $\asymp_C1/\ell$。只看 $|u_j|\le\beta^{-1/2}$ 已有 $\gtrsim_C\ell/\sqrt\beta$ 个权重 $\gtrsim_C1/\ell$。分层 $k\le\sqrt\beta|u_j|<k+1$ 可得
$$
 P\asymp_C\beta^{-1/2},\qquad
 p_0/P=O_C(\sqrt\beta/\ell),\quad
 P^{-1}\sum_{|u_j|\ge r}p_j=O_C(e^{-\beta r^2/2}),\quad
 P^{-1}\sum_jp_ju_j^2=O_C(1/\beta)
$$
（均只对 $J$ 求和）。

逆时针积分除以 $2\pi i$，每个留数是 $(-1)^jp_j V(x_j)$，没有额外 $A\operatorname{sech}^2u_j$，因为积分变量已经是 $u$。取 $\beta=\ell^{1/3},\ v=\pi/2-1/\ell$。

| 位置 | 可用估计 | 积分绝对值除以 $P$ 的量级上界 |
|---|---|---|
| 水平边 | $\vert \Im z\vert \gtrsim A e^{-2\ell}/\ell>1$，$\vert \sin q\vert \ge\sinh\vert \Im q\vert$，实方向高斯积分 $O(1/\sqrt\beta)$ | $O_C(\exp(-\ell^{3/4}+O(\ell^{1/3})))$ |
| 竖边 | $\vert y\vert \le\pi/4$ 有 $\vert \Re z\vert \le A$，其余有 $\vert \Im z\vert >1$。$\Re q(\pm U+iy)-q(\pm U)=O_C(\ell e^{-2U})$，故 $\vert \sin q\vert \gtrsim e^{\vert \Im q\vert }$ | $O_C(\ell^{1/6}\exp(\ell-\ell^{7/3}+O(\ell^{4/3})))$ |

两条边上 $e^{h|\Im z|}$ 均被精确抵消，包括 $h=0$。实节点到割点至少 $c A e^{-2\ell}$。对 $[x_j,b_j]$ 上每点取半径 $\rho=c'A e^{-2\ell}/\ell$ 的小圆，$h\rho=O_C(1)$。半格替换的误差至多 $O_C(\ell(\log R)^3/R)$。此步只能直接移 $V$，例如 $g(z)=\sin(\pi z)$ 在半格平移时可以改变 1。

## 3. 第 84–151 行的符号、Wallis 因子和截尾

设 $X(s)=A\tanh(q^{-1}(\pi s))$。则 $X'(j)=D_j=\pi A/(hA+\omega\cosh^2u_j)$，$|\partial_u\log X'|\le2$，$|du/ds|\le\pi/\omega$。因此 $r\le m=\lfloor\ell^{1/3}\rfloor$ 时
$$
 L_r^\pm=|b_{j\pm r}-b_j|
    =rD_j(1+O_C(r/\ell))+O(1).
$$
因为 $|u_{j\pm r}|\le\ell+O(m/\ell)$，相邻真实间距 $\gtrsim_C R e^{-2\ell}/\ell\to\infty$，到边界尚有 $\gtrsim R e^{-2\ell}$，不会有取整碰撞。这个论证限定了第 1 节中真正使用的跳点。

暂补 $a_0=-1$，使 $b_0=1/2$ 左块为负、右块为正。$b_j$ 左右的块号分别为 $j-1,j$，配合分母符号后乘 $(-1)^{j+1}$，两侧均正起交替。恢复 $a_0=0$ 的绝对改变量是 $1/(\pi |b_j|)$，原点为 $2/\pi$，其余为 $O_C(1/D_0)$。若把原点与别的点一起假设成一致 $o(1)$ 就会漏项。

任意连续整数区间的 $\sum a_n=O_C(D_0)$ 还可直接离散证明。在正轴把区间按未取整的 $x_j$ 切分，完整块的连续长度单调递减且至多 $D_0$，故交替和不超过首块长。两个不完整块也各至多 $D_0$。每块长度换成整数计数仅差 $O(1)$，所经块数不超过 $O(1+q(\operatorname{atanh}(R/A)))=O_C(1+\ell\log R)=o(D_0)$，包括近端点的空块。负轴反射后仍成立。于是分部求和对从距离 $L$ 开始的任一侧给 $O_C(D_0/L)$，无须把无限多取整跳点视为有效样本。

**独立核常数。** 可把原稿的小中心改作 $|u_j|\le1$，此时先保留 $D_j\asymp_C D_0$，暂不以 $D_0$ 替换。每侧首 $m$ 块的倒数和用 $2\mathsf h_{2L}-\mathsf h_L=\log L+\gamma+2\log2+O(1/L)$（$\mathsf h_n$ 为调和数），再用上面的 $L_r^\pm$，得到
$$
 \log D_j+\gamma+2\log2+
 \sum_{r=1}^{m-1}(-1)^r\log\frac{r+1}{r}
 +O_C(m^2/\ell+m/D_0).
$$
两两配对后乘积为 $\prod_{k=1}^{p}(1-1/(4k^2))\to2/\pi$，交错级数余项 $O(1/m)$。实际更远数据以 $L_m^\pm\asymp_C mD_0$ 截尾，也只损失 $O_C(1/m)$。故两侧除以 $\pi$，得
$$
 H_j=\kappa(\log D_j+\gamma+\log(8/\pi))
       +O_C(\ell^{-1/3})+O(1)\mathbf 1_{\{j=0\}} .
$$
$\log(D_0/D_j)\le 2\log\cosh u_j\le u_j^2$，加权替换误差为 $O_C(1/\beta)$。这给出另一条不需要缩小中心区的核验路径。原稿的中心 $|u_j|\le\ell^{-1/12}$ 直接替换也有 $o(1)$ 精度。

## 4. 第 122–126、153–163 行的非中心权重

粗估会给出发散的控制量 $(\log R)e^{-\ell^{1/6}/2}$。首块有长度 $\gtrsim D_j$，每侧先得到 $\log D_j-O_C(1)$，余下最坏损失至多 $\log(2R/D_j)+O_C(1)$。从而
$$
 H_j\ge B_*-O_C(1+\log\ell+|u_j|).
$$
原稿中心外的加权损失至多 $O_C((1+\ell)e^{-\ell^{1/6}/2})$。采用本页 $|u_j|\le1$ 的核法时同理替换指数为 $-\beta/2$。原点只损失 $O_C(\ell^{-5/6})$。由 $|\sin\pi b_j|=1$ 和第 2 节的交替和，
$$
 \|g\|_\infty\ge
 \frac1P\sum_{j\in J}(-1)^{j+1}p_j\frac{g(b_j)}{\sin\pi b_j}
 \ \ge\ B_*-O_C(\ell^{-1/3}).
$$
最后 $D_0=\pi/(h+\omega/A)$，$B_*=\mathcal H(h+\omega/A)$，换成 $\mathcal H(h+\kappa\ell/R)$ 的代价为 $O_C(\ell^{-1/4})$。此速度只在固定 $C$ 的过渡区整理得出，未作最优性判断。
