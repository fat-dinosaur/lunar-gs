# R131　三个有限窗下界

沿用 [R128 的模型](../R128/main.tex)。设 $R$ 是正整数，$0<B\le\pi$，$X_B$ 为全实轴有界、实值、分布谱支撑于闭带 $[-B,B]$ 的函数，取连续代表元。以下给出奇样值立方体的最坏最小峰值 $M_R^{\rm o}(B)$ 的下界，用奇部投影也就给出一般样值与两种实线性常数的下界。各界对每个有限窗独立成立。给定窗外没有附加样值限制，全轴峰值始终包括窗外。

## 1　多点线性证书

取整数 $0=m_0<m_1<\cdots<m_k\le R$，$k\ge1$。记
\[
 s_i=m_i+\tfrac12,\quad P(v)=\prod_{i=0}^k(v-s_i^2),\quad
 w_i=\frac{1}{P'(s_i^2)},\quad W=\sum_i|w_i|.
\]
权重可同乘任意正常数。先按未放大的权写式。部分分式给出 $\sum w_i=0$，且
\[
 Q(z)=\sum_i w_i\frac{z}{z^2-s_i^2}=\frac z{P(z^2)},\qquad
 c_n=\sum_i w_i\left(\frac1{s_i-n}-\frac1{s_i+n}\right)=-2Q(n).
\]
对任何奇 $g\in X_B$ 有
\[
 \sum_i w_i\frac{g(s_i)}{\sin\pi s_i}
 =\frac1\pi\sum_{n\ge1}(-1)^n c_n g(n). \tag{1}
\]
直接在半边长 $D=N+1/2>\max s_i$ 的正方形积分 $Q(z)g(z)/\sin\pi z$。由[复增长复核](REVIEW.md)，在竖边后两个因子的商至多为 $M=\|g\|_\infty$，在横边至多为 $M\coth(\pi D)$。固定有限节点令 $N\to\infty$，$Q=O(|z|^{-2k-1})$，积分趋零。在 $\pm s_i$ 两留数之和为左式第 $i$ 项，在 $\pm n$ 合为 $2(-1)^n Q(n)g(n)/\pi$，零点处无极点。级数绝对收敛。这一步同时处理 $B=\pi$ 和频带端点原子，没有把非光滑的频域函数乘到一般分布上。

令 $N_R=\sum_{n=1}^R|c_n|$，$T_R=\sum_{n>R}|c_n|$。以下 $T_R$ 专指尾项，非限制算子。取正侧数据 $d_n=(-1)^n\operatorname{sgn} c_n$，奇延拓。左式至多 $WM$，右式至少 $(N_R-MT_R)/\pi$。故
\[
 \boxed{\quad M_R^{\rm o}(B)\ \ge\ \frac{N_R}{\pi W+T_R}.\quad} \tag{2}
\]
数据对所有 $0<B\le\pi$ 同时可用。任一有限样值可由频带内正弦和插值，例如选取 $R$ 个互异 $\theta_i\in(0,B)$，用 $\sin(n\theta_i)/\sin\theta_i$ 为不同次数的余弦多项式得到可逆矩阵。

### 精确结尾

写 $U(h)=\sum_{r=0}^{h-1}1/(r+1/2)$，包括 $U(0)=0$。逐项相消得
\[
 A_m(h)=U(m)+U(m+1)-U(|m-h|)-U(m+h+1),\qquad
 S(h)=\sum_i w_i A_{m_i}(h)=\sum_{n=1}^h c_n.
\]
$A_m(h)$ 正是把括号中的两串倒数从 1 累加至 $h$。相邻节点之间 $P(n^2)$ 符号不变。设 $m_{k+1}=R$，最后一段允许空。于是
\[
 N_R=\sum_{j=0}^k|S(m_{j+1})-S(m_j)|,\qquad
 T_R=\left|\sum_i w_i\{U(R-m_i)+U(R+m_i+1)\}\right|. \tag{3}
\]
后式用到 $n>R$ 符号恒定，且对每个固定 $m_i$，$U(h-m_i)+U(h+m_i+1)-2U(h)\to0$，公共项乘 $\sum w_i=0$。这里没有舍掉未观测样值。因 $s_i^2-s_j^2=(m_i-m_j)(m_i+m_j+1)$，权重可直接通分为整数。

### 独立重证三重对数下界

取 $m_j=j\ell$，$N=(k+1)\ell\le R$。设 $a_n=(-1)^i$ 于 $i\ell<n\le(i+1)\ell$，$i=0,\ldots,k$，其余正整数为零。取奇延拓。记
\[
 F_j=\sum_{n=1}^N a_n\left(\frac1{s_j-n}-\frac1{s_j+n}\right).
\]
$j\ge1$ 时正半轴相邻两块恰给 $(-1)^{j-1}2U(\ell)$。左、右余块及反射块各自交替递减，首块绝对值至多 $\ell/(\ell+1/2)$。$j=0$ 时首块合计为 $-2U(\ell)+2-1/(\ell+1/2)$，余下两串各至多 $\ell/(\ell+1/2)$。故 $F_j$ 符号为 $(-1)^{j+1}$，包括 $\ell=1$，且
\[
 |F_j|\ge 2U(\ell)-4,\qquad
 N_R\ge\left|\sum_{n=1}^R a_n c_n\right|
       =\left|\sum_{j=0}^k w_j F_j\right|\ge W(2U(\ell)-4). \tag{4}
\]
最后一步用 $w_j$ 的符号为 $(-1)^{k-j}$。在 $s_k<R$ 时 $W\ge |w_0|\ge s_k^{-2k}$，并且 $2x/(x^2-s_k^2)^{k+1}$ 在 $x>s_k$ 递减。比较积分得
\[
 \frac{T_R}{W}\le\frac{1}{k}
 \left(\frac{s_k^2}{R^2-s_k^2}\right)^k. \tag{5}
\]
取 $k=\lceil\log\log R\rceil$、$\ell=\lfloor R/(2(k+1))\rfloor$，充分大时 $\ell\ge1$ 且 $s_k\le R/2$。右端至多 $3^{-k}/k$，乘 $\log R$ 后趋零。代入 (2)–(4)，由 $U(\ell)=\log\ell+O(1)$ 及 $\log\ell=\log R-\log\log\log R+O(1)$，得到所需下界。这里不要求某个插值器的零点位置，也不需要先限制 $M$ 的量级。上界仍需 R128 的独立构造。

## 2　旧两点法的公平比较

[R120 的两点差](../R120/edge.tex)取 $s_0=1/2,s_1=j+1/2$。令两权为 $1,-1$，只改变整体符号和公因子。对 $1\le j\le R$，(3) 化为
\[
 V_j=3\{U(j)+U(j+1)\}-2U(2j+1)-2,\qquad
 T_j=U(R)+U(R+1)-U(R-j)-U(R+j+1),
\]
\[
 N_j=V_j-T_j,\qquad D_j=\frac{V_j-T_j}{2\pi+T_j}. \tag{6}
\]
其中 $V_j$ 是全正半轴绝对和，$T_j$ 为该两点的尾。$j>R$ 时固定 $n\le R$，$|c_n|$ 等于一个固定正数加 $2n/(s_1^2-n^2)$，故 $N_j$ 递减。全和 $V_j$ 递增，尾项随之递增，窗外更大的 $j$ 不会改善结果。

可严格夹住所有整数间距中的最大值。以 $h=j+1$，直接相减得
\[
 \Delta V_j=\frac{6h}{h^2-1/4}-\frac{2h}{h^2-1/16},\qquad
 \Delta T_j=\frac{2h}{(R+1/2)^2-h^2},\qquad 1\le j<R.
\]
第一式是 $4h/(h^2-1/4)$ 加 $3h/[8(h^2-1/4)(h^2-1/16)]$，正且严格递减。第二式正且严格递增。因此 $r_j=\Delta V_j/\Delta T_j$ 递减。$1+D_{j+1}$ 是 $1+D_j$ 与 $r_j$ 的加权平均。一旦转降就不会重新上升，可按 $r_j$ 与 $1+D_j$ 的比较二分。

若定向区间不足以决定比较，直接用凹折线支撑线。对所有 $i$，$V_i\le V_j+r_j(T_i-T_j)$，故
\[
 1+D_j\ \le\ 1+\max_i D_i
 \ \le\ r_j+\frac{\max(0,V_j+2\pi-r_j(T_j+2\pi))}{2\pi}. \tag{7}
\]
这样无需断言浮点极近的两个值谁大。表中的旧界指 (6) 在固定第一点的这一整族的最佳**下界数值**，不是 $M_R$ 的上界，也未比较任取两个实点的全部可能证书。

### 旧两点族即使优化也有更大的对数损失

还可以不靠表格比较。由调和和估计，$V_j=4\log j+O(1)$ 一致成立。令 $A=R+1/2$，$s=j^2/A^2$，$L=\log A$。把上面的 $\Delta T$ 从 0 累加（$T_0=0$），得
\[
 s\le \frac{j(j+1)}{A^2}\le T_j
 \le\frac{j(j+1)}{A^2(1-s)} .
\]
设 $D_*=(4L-2\log L)/(2\pi)$。由 (6)，当 $R$ 充分大时
\[
 (2\pi+s)(D_j-D_*)\le
 2\log(Ls)-\frac{4-2(\log L)/L}{2\pi}\,Ls+O(1)\le C_0.
\]
最后一步只需 $2\log v-cv$ 在 $v>0$ 有统一上界，其中 $c$ 有正常数下界。下侧取 $j=\lfloor A/\sqrt L\rfloor$，此时 $T_j=O(1/L)$。合得
\[
 \max_{j\ge1}D_j
 =\frac2\pi\log R-\frac1\pi\log\log R+O(1).
\]
因此 (4)–(5) 中随 $R$ 增大的点数构造，较最佳旧两点界**至少**获得 $\pi^{-1}\log\log R-2\pi^{-1}\log\log\log R-O(1)$ 的加性改善，最终超过任意常数。这里比较的是特定证书族。此推断不要求表中预先截到 $k\le6$ 的搜索也具有同样结论。

## 3　方形最大模与成对零点

这一证书针对 (4) 的截断奇数据 $d_n=(-1)^na_n$。它与 (2) 的尾段数据可以不同，因此只在最坏代价层面比较。设 $A=R+1/2$，$G$ 为有限基数和。对奇插值器作偶修正 $h=(g-G)/\sin\pi z$，方形内整数均可去，半边长取 $A$。方形边界上 $|z|\ge A$ 且
\[
 \left|\frac{\pi G(z)}{\sin\pi z}\right|
 \le \sum_{n=1}^N\frac{2n}{A^2-n^2}
 =U(R)-U(R-N)-U(R+N+1)+U(R+1)=:C_S.
\]
结合竖边与横边的正弦模，整个方形内
\[
 |h|\le\beta M+C_S/\pi,\qquad
 \beta=1+\frac2{2^{\min(6R+3,150)}-1}\ge\coth(\pi A).
\]
用 $e^{2\pi A}\ge 2^{6A}$ 即可。若 $M<\min_j|F_j|/\pi$，由 (4) 的交错符号，$h$ 在每个 $(s_{i-1},s_i)$ 内存在零点，且因偶性还有其镜像。在半径 $A$ 的圆盘中除掉每个零点和对应镜像的 Blaschke 因子；单因子为 $A(z-y)/(A^2-yz)$，边界模 1。对于 $s_j$，成对因子模为 $A^2|s_j^2-y^2|/(A^4-s_j^2y^2)$。对 $y$ 在 $s_j$ 每一侧分别单调，由区间较远端点控制。因此
\[
 P_j=\prod_{i\ne j}\frac{A^2|s_j^2-s_i^2|}{A^4-s_j^2s_i^2},\qquad
 |h(s_j)|\le(\beta M+C_S/\pi)P_j.
\]
于是无论上述严格条件是否成立，
\[
 \boxed{\quad M_R^{\rm o}(B)\ge
 \frac1\pi\min\left\{\min_j |F_j|,
       \max_j\frac{|F_j|-C_SP_j}{1+\beta P_j}\right\}.\quad} \tag{8}
\]
外层取最小值不能省去。这里 $s_k<A$，分母均正。若只需求渐近，取 (5) 后同样的 $k,\ell$ 时 $P_j\le(s_k/A)^{2k}\le 4^{-k}$，$C_S=O(1)$，由 (4) 得第二条下界途径。
