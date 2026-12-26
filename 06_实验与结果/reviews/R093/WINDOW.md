# R093　独立复核 R088 的小噪声边界与权向量

**审查结论。** [第一版独立证明](LIMIT.md) 及[载波引理](CARRIER.md) 已于 `1f8a806` 提交，此后才读取 R088 的 `f621add`（PROFILE、CARRIER）和 `00a1c2f`（WINDOW）。支持 WINDOW (1)–(7) 及其所声明的量词。特别是零端 (6) 必须扣除精确 $D_R(0)$。以下将独立证明延伸到移动参数，给另一条不依赖无噪权先验估计的论证，还可确定最优**整列**的 $\ell^1$ 渐近。三篇待审稿按给定 Git 对象读取，本文不要求把它们合入当前目录。

## 1　数值尺度与统一截面

本节按 R088 令 $T=\tau_*=\pi(1-q^2)/\sqrt q$，$C_*=\pi\sqrt q$，$x_R=\epsilon_R/(Rq^R)$，$\kappa_B=\gamma_E-\log h$。为避免与 (1) 中的比值混淆，以下 $x=\lim x_R$ 就是 R088 的 $\tau$。令
$$
 \pi_n=2hn e^{-hn^2/R}/R,\qquad M_R(d)=\sum_{n=1}^R\pi_n d_n,\qquad
 G(s)=C_*\{1-(s/T)^2+2(1-q)s/T\}.
$$
$\pi_n$ 是权，圆周率 $\pi$ 不带下标。$\lambda_n=\lambda_{Rn}$ 为普通微分器 $P_R$ 交替改号后的非负系数，$A_R=\sum\lambda_n$。

令 $H_R(d)$ 为单位球奇函数中，固定 $g(n)=(-1)^{n-1} Rq^R d_n$ 时 $[g'(0)-S_{P_R}(g)]/q^R$ 的上确界，空截面取 $-\infty$。由独立证明 (5)、(9)、(10) 及其可达性，对每个固定 $K<\infty,\ \delta>0$ 有
$$
 H_R(d)=G(M_R(d))+o(1),\qquad
 \|d\|_\infty\le K,\quad |M_R(d)|\le T-\delta. \tag{13}
$$
误差对上述集合一致。否则取违反者并沿子列使 $M_R(d)$ 收敛，取固定 $\tau=K>0$、$v=d/K$ 即与截面上、下界矛盾。$K=0$ 是零样本。此处不要求 d 非负或 d 本身逐坐标收敛。尤其 $H_R(d)$ 可能为负，不能在固定样本后任意再调场的总符号。

(9) 还给单位样本立方体插值代价的**最大值**为 $(1/T+o(1))/(Rq^R)$，因为 $\sum\pi_n\to1$ 且全正达到上限。取倒数得 WINDOW (1)。奇样本像的紧性由光滑频域截断产生的全域等度连续性、对角局部一致收敛和分布闭谱而来。对凸对称像取支撑函数即可将最大插值代价换成绝对权与样本泛函范数的最大比值。

## 2　一次证明覆盖极小正噪声和零噪声

所有正弦微分器按交替改号记成向量 b，$b_n=(-1)^{n-1}[p]_n$，使正向样本贡献为 $Rq^R b\cdot d$。记 $E_R(b)=\|g\mapsto g'(0)-S_p(g)\|$，范数在实带限奇函数球上取。有限窗对偶为
$$
 D_R(\epsilon)=\min_b\{ E_R(b)+\epsilon\|b\|_1\}.
$$
正噪声时，可把带限空间嵌入它与样本空间的直积，取域范数与样本最大值除以噪声二者的最大值。在图上延拓导数泛函，直积对偶范数为两项之和。零噪声时先从零样本核等范延拓，再将剩余泛函经有限样本像分解，即得最小值。不存在系数唯一性的前提。

定义
$$
 G_R(x)=D_R(xRq^R)/q^R-x R A_R.
$$
若 $x_R\to x\in[0,T)$，则 $G_R(x_R)\to G(x)$。下界取 $d=x_R\mathbf1$ 用 (13)。上界任取 $o(q^R)$ 近最优场，$|d_n|\le x_R$，则其归一余量减 $R\sum\lambda_n(x_R-d_n)$ 逼近 $G_R(x_R)$。余量一致有界，故 $\sum\lambda_n(x_R-d_n)=O(1/R)$。在 $y_n=hn^2/R\le L$ 上 $\pi_n\le L(2/n)e^{-y_n}$，据主文 (7) 可将其换为 $\pi$ 权损失 $o(1)$，余段以 $\sum_{y_n>L}\pi_n\to e^{-L}$ 控制。故 $M_R(d)\to x$，(13) 给上界。$x=0$ 时更直接由 $|M_R(d)|\le x_R\sum\pi_n$ 得到。这一步只涉及正尺度 $q^R$，没有除以趋零的 $x_R$。

现在令 b 为 $x_R$ 处任意最优微分器，$N_R=\|b\|_1$。对任意可实现的测试向量 d（允许超出当前噪声盒），残差对偶给出
$$
 G_R(x_R)\ge H_R(d)- R(b-\lambda)\cdot d+x_R R(N_R-A_R). \tag{14}
$$
取固定小 $s>0$，令 $d=x_R\mathbf1+s u$，$\|u\|_\infty\le1$。只要 $s<T-x$ 留有固定裕度，(13) 就对这些测试一致成立。由 $N_R-\sum b_n\ge0$，
$$
 sR(b-\lambda)\cdot u \ge H_R(d)-G_R(x_R)
       +x_R R\left(N_R-\sum b_n\right)
 \ge sG'(x)\pi\cdot u-\frac{C_*s^2}{T^2}(\pi\cdot u)^2+o(1).
$$
这里 $\pi$ 在点积中代表权向量。再用 $-u$，对全部 u 取上确界，先取 R 极限后令 $s\downarrow0$。于是
$$
 \boxed{\displaystyle
 \|R(b-\lambda)-G'(x)\pi\|_1=o(1),\quad 0\le x<T,\qquad
 G'(x)=\frac{2q}{1-q^2}(1-q-x/T).} \tag{15}
$$
即使 $x_R=0$，测试也在原点两侧，零端不存在单边凹性遗留的斜率缺口。这里是随 R 增维的整个系数列，非逐个固定坐标的结论。

转回绝对权和时须防止 b 的负尾。令 $J=\{n:b_n<0\}$，$\sum_J\lambda_n\le\|b-\lambda\|_1=O(1/R)$。仍用上面的分段法，得 $\sum_J\pi_n=o(1)$。再由 (15)，$R\sum_J |b_n|\le R\sum_J|b_n-\lambda_n|=o(1)$。所以
$$
 R(N_R-A_R)\to G'(x).
$$
这也说明把改号后的权和直接当作绝对权和只在控制负尾之后合法。$G'(x)$ 在 $x=(1-q)T$ 变号，该处结论为 $\|b-\lambda\|_1=o(1/R)$，不代表有限窗精确相同。

当 $x_R>0$ 且 $x_R\to0$，由最小仿射函数族的斜率夹逼，
$$
 R(N_R(\epsilon_R)-A_R)\le
 \frac{G_R(x_R)-G_R(0)}{x_R}
 \le R(N_R(0)-A_R).
$$
两端均趋于 $G'(0)$。当 $0<x<T$，中间量直接趋于 $(G(x)-G(0))/x$。结合 (8)，统一得到
$$
 \boxed{\displaystyle
 \frac{D_R(\epsilon_R)-D_R(0)}{\epsilon_R}
   =\log R+\kappa_B+
   \frac{1+2h-h^2-(1-h^2)x/T}{4hR}+o(1/R),\qquad x_R>0,\quad x_R\to x\in[0,T).} \tag{16}
$$
这证明 WINDOW (6)、(7)，也包含 $x_R$ 任意快趋零。恒等式用到 $C_*/T=q/(1-q^2)=(1-h^2)/(4h)$ 和 $2q/(1+q)=1-h$。

**反例边界。** 若把 (16) 左边误换为 $D_R(\epsilon_R)/\epsilon_R$，取 $\epsilon_R=q^R/R^2$ 就会额外出现 $(C_*+o(1))R^2$。只把 $D_R(0)$ 换成 $C_*q^R$ 也无同阶误差保证。这正是小噪声端不能用两条分开的首项极限相减的原因。

## 3　负值补偿与原构造逐项核对

- **负实样本。** WINDOW 原证明取无噪最优 b 的符号 $\sigma=\operatorname{sgn} b$，令 $d=-s\sigma$。此时 $b\cdot d=-s N_R(0)$，$\lambda\cdot d=-s(A_R-\Delta_R)$，故 (14) 变成 $G_R(0)\ge H_R(-s\sigma)+sR[N_R(0)-A_R+\Delta_R]$。$\Delta_R$ 前的正号正确。$\pi\cdot\sigma\to1$ 用原 $O(1/R)$ 估计或上面的分段论证。先取固定 s 再令 s 降到零即可。从 (14) 还可直接用 $d=-s\mathbf1$ 控制有符号和，但若不控制负尾就漏掉绝对权。原证明用 $-s\sigma$ 正好绕开此陷阱。
- **负频折返。** R088 CARRIER (9) 保留了整个 Laurent 尾，故第 k 矩是 $(-1)^R\sqrt R(a_{k-R}+a_{-k-R})$，$k=0$ 两项相同也正确。不能漏去 $a_{-k-R}$。将误差矩改写成半整数前缀 $\Delta u_0+2\sum_{1\le i\le k}\Delta u_i$ 后，UNIFORM (4) 的反射半整数都在绑定范围外，确能精确补齐。按 (7) 的 $q^j\sqrt{1+j}$ 界乘 $(1+j)^2$ 仍可和，补偿的全轴范数为 $o(1)$。固定 $\lambda<1$ 后有裕量。这与 [R093 的 Hermite 修正](CARRIER.md) 是两种不同的可行构造。
- **极点常数。** R088 的 $\alpha=-s/(\lambda G_\rho(-q))$ 中 s 是归一矩，不能少 $G_\rho(-q)$。它确保 $F(-q)=-s$。由 $(1-q^2)O'(-q)/O(-q)=-(2-q)$ 与 $(1+qz)'=q$，正则项线性系数为 $2(1-q)s$。若误取绝对值，会错误地把 $G(-s)$ 变成 $G(s)$，甚至使零端的割线符号相反。
- **临界点。** $x_R\to T$ 时任意固定大截点翻尾后再放宽截点，给出常数零损失；不能从 $F(-q)=-1$ 构造严格内点裕量。WINDOW 没有宣称等号处 $1/R$ 展开，处理得当。

## 4　超过阈值后的整列变化

主文 (1) 对任意 $x_R\to x>0$ 同样成立，只需把有界数组换为 $d=x_R v$。当 $x=0$，增量由 (16) 处理。对 $x>0$ 设 $\mathcal L(x)$ 为主文 (1) 中的损失，$J_R(x)=G_R(x)/R$。由凹性及固定邻近割线，因 $-x\mathcal L(x)$ 在 T 也可微，任意最优权满足
$$
 N_R-A_R\to -\mathcal L(x)-x\mathcal L'(x).
$$
$x>T$ 时设 $a=\log(2/(1-T/x))$，则 $x\mathcal L'(x)=T/(xa)$，与 WINDOW (5) 一致。

进一步设 $x\ge T$ 有限，$c=1/a$，约定 $x=T$ 时 $c=0$。有
$$
 \boxed{\displaystyle \|b-\lambda+c\pi\|_1=o(1).} \tag{17}
$$
证明：令 $r=b-\lambda$。由 (14) 对任意固定 K、$\|d\|_\infty\le K,\ |M_R(d)|\le T-\delta$ 一致得到
$$
 r\cdot d\ \ge\ -J_R(x_R)+x_R(N_R-A_R)+H_R(d)/R=-Tc+o(1).
$$
在 $\pi\cdot u=0,\ \|u\|_\infty\le1$ 上取 $d=\pm K u$，再令 K 增大，得 $r\cdot u=o(1)$ 一致。对一般单位立方体向量减去其 $\pi$ 加权均值，得到 $\|r-d_R\pi\|_1=o(1)$，其中 $d_R=(\sum r_n)/(\sum\pi_n)$。取 $d=\pm(T-\eta)\mathbf1$ 后令 $\eta\downarrow0$，得每个聚点 $d_*$ 落在 $[-c,c]$。

沿对应子列，(7) 和 Riemann 和给出
$$
 N_R-A_R\longrightarrow
 \Psi(d_*)=\int_0^\infty (|1/y+d_*|-1/y)e^{-y}\,dy .
$$
差的绝对值由 $|d_*|$ 控制，零端可积。对 $d<0$，$\Psi'(d)=1-2e^{1/d}$，对 $d\ge0$ 导数为 1。在 $[-c,c]$ 上斜率至少为 $T/x>0$。又 $\Psi(-c)=-2E_1(a)-Tc/x$，正是已知权和极限，故唯一可能为 $d_*=-c$。$c=0$ 时由聚点界直接得证。

所以超临界极限的最优**系数**由普通列减去一条 $p$ 型列，近端与远端的符号在 $hn^2/R=a$ 两侧不同。结论仅按全列绝对误差衡量，不能用它锁定某一有限 R 的首个变号槽。
