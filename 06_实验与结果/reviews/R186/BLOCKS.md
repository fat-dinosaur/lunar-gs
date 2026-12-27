# 多级检验与有限共享扰动

本页取 $u\to\infty,\ u^2=O(\log c)$，$nQ(u)=1$，$\gamma$ 为欧拉常数。证明三种不同的组合不会提高 [正交族](ORTHOGONAL.md) 的绝对系数。这里没有把固定块的估计当成随规模一致的估计。

## 一、共用的高斯换测度计算

取任意固定维度的 Lipschitz 函数 $f$，令 $\nu(dy)=e^{f(y)}\varphi(dy)/Z$，$\varphi$ 为标准高斯测度，$D=\mathbb E_\nu f-\log Z$。下列两个应用中的 $f$ 是有限线性最大值或有限指数和的对数，几乎处处有梯度。将标准高斯写成 $N$ 个独立 $N(0,I/N)$ 增量之和 $Y$，整条路径按 $e^{f(Y)}/Z$ 加权。加权后期望记为 $\mathbb E_*$。给定第 $j$ 步之前的历史，置 $m_j=\mathbb E_*[\nabla f(Y)\mid\mathcal F_{j-1}]$。原测度下对第 $j$ 个增量作高斯分部积分，得

$$
\mathbb E_*[\Delta Y_j\mid\mathcal F_{j-1}]=m_j/N,\qquad
\sum_j\mathbb E_*\|m_j\|^2/N\le 2D.
$$

第二式由路径密度比分解为条件密度比的乘积。各步相对熵至少为同均值的移位高斯对原高斯的相对熵 $\|m_j\|^2/(2N)$，差就是对移位高斯的非负相对熵。

记 $W_N=Y-\sum_j m_j/N$。加权下 $W_N$ 收敛于标准高斯。确实给定任一步历史，$\sqrt N\,\Delta Y_j$ 的密度相对标准高斯之比在相差任意 $z$ 的两处，倍数至多 $e^{\operatorname{Lip}(f)\|z\|/\sqrt N}$，因为可先把未来独立增量积分掉。与零点比较并归一，得条件协方差 $I+O_f(N^{-1/2})$ 和一致有界的三阶绝对矩。故中心化增量的条件特征函数为 $1-\|\xi\|^2/(2N)+O_{f,\xi}(N^{-3/2})$。逐次取期望，误差相加仍趋零。二阶矩由中心化增量正交而一致有界，线性增长的连续函数期望也收敛。

**有限最大值。** 若 $f(y)=sH(y)$，$H$ 为单位向量对应的高斯最大值，$s>0$，则 $f(W_N)\ge\nabla f(Y)^\top W_N$。取期望和极限，

$$
\ell=s\mathbb E H\ \ge\ \mathbb E_* f(Y)-2D
=2\log Z-\mathbb E_* f(Y).
$$

故 $F(s)=\log\mathbb E e^{sH-s^2/2}$、$m=sF'(s)$ 满足

$$
2F(s)\le\ell+m,\qquad m\ge0.
$$

非负性由 [R181 条件胜率](../R181/BOUNDS.md#L5) 的单调性得到。本式对每个有限集合和正 $s$ 成立。

**有限混合。** 令 $I$ 按概率 $p_i>0$ 取有限多个标签，$Y=b_I+G$，$G$ 独立标准高斯。写

$$
d_i(y)=b_i^\top y-\|b_i\|^2/2,\quad
f(y)=\log\sum_i p_i e^{d_i(y)},\quad
\mathcal I=\sum_i p_i\mathbb E_G[d_i(b_i+G)-f(b_i+G)] .
$$

这是同一换测度，$Z=1$，且 $D=\mathbb E\|b_I\|^2/2-\mathcal I$。在路径构造中只按终点的后验 $p_i e^{d_i(Y)-f(Y)}$ 抽取 $I$，则 $\nabla f(Y)=\mathbb E_*[b_I\mid Y]$，推出 $\mathbb E_* b_I^\top W_N\ge\mathbb E\|b_I\|^2-2D=2\mathcal I$。以该后验作为权重对 $\log\sum_i p_i e^{\kappa_i+b_i^\top W_N}$ 用 Jensen，取极限得到

$$
D_0:=\mathbb E_G\log\sum_i p_i e^{\kappa_i+b_i^\top G}
\ge \sum_i p_i\kappa_i+\mathcal I .
$$

两式只依赖上述高斯分部积分、条件熵和独立增量构造。

## 二、正交族外加固定独立块

取 $H_n$ 为 $n$ 个独立标准正态的最大值。另取独立的固定有限单位方向最大值 $H$。笛卡尔积的最大值为

$$
M=\sqrt{1-(b^2+s^2)/c^2}\,Z+(bH_n+sH)/c,\quad b=u+d/u ,
$$

其中 $d,s$ 固定，$s\ge0$，$Z$ 独立标准正态。记 $D_s=\sqrt{1-s^2/c^2}$，$\tau=\sqrt{1-(b^2+s^2)/c^2}$。宽度成本为 $L=u^2+d+\gamma+\ell+o(1)$。给定 $H$，令 $z=(c-sH/c)/D_s$。由条件胜率分解，

$$
\frac{R}{n}=\mathbb E\left[
  \frac{Q(z)}{Q(c)}\Phi\left(\frac{bS_z/(cD_s)-H_{n-1}}{\tau/D_s}\right)\right],
\qquad
\frac{J}{n}=e^{F(s)}\mathbb E\Phi(b-H_{n-1}).
$$

在 $|H|\le C\log c$，Mills 展开给
$Q(z)/Q(c)=e^{sH-s^2/2}[1+O_s((1+H^2)c^{-2})]$。更远部分若 $z\ge c/2$，同一尾比至多 $C'e^{sH-s^2/2}$，因为 $(c^2-z^2)/2\le sH-s^2/2$。若 $z<c/2$，事件概率为 $e^{-\Omega_s(c^4)}$ 或零。用固定有限高斯最大值的双尾可见这些截尾代价在所需尺度可忽略。

把 $\Phi$ 的输入与 $b-H_{n-1}$ 比较。上式中 $b z/(cD_s)-b=b(s^2-sH)/(c^2D_s^2)$，条件超量部分的均值贡献为 $(1+o(1))b/c^2$。分母的贡献按 $u/c^2$ 归一为 $(d-G_{n-1})/2+o_{L^1}(1)$，此处 $G_{n-1}=u(H_{n-1}-u)$。超量二阶矩由 [核界](KERNEL.md) 控制，$G_{n-1}$ 的二阶矩有界，故 $\Phi$ 的二次 Taylor 余项为 $o(u/c^2)$。以 $e^{sH-s^2/2}$ 加权后 $sH-s^2$ 均值为 $m$。因此

$$
\frac{c^2(R-J)}{L e^{L/2}}
\longrightarrow e^{F(s)-(\ell+d+\gamma)/2}
\left[1+(d-\gamma)/2-m\right].
$$

对 $d$ 优化，在 $d=\gamma+2m$ 取最大，数值为 $e^{-\gamma+F(s)-\ell/2-m}\le e^{-\gamma-m/2}$。所以任何固定独立块均不能提高常数。

## 三、有限组共用扰动与不同半径

将 $n$ 个独有坐标分成固定数目的组，各组大小 $n_i/n\to p_i>0$。对第 $i$ 组第 $j$ 项取

$$
a_{ij}^\top g=t_i Z_0+(b_i^\top G+s_i Z_{ij})/c,\quad
s_i=u+\kappa_i/u,\quad B_i=s_i^2+\|b_i\|^2,\quad
t_i=\sqrt{1-B_i/c^2}.
$$

这里 $Z_0,G,Z_{ij}$ 互相独立且标准高斯，$b_i,\kappa_i$ 固定。下文把平方半径简写为 $B_i=s_i^2+\|b_i\|^2$，勿与第一节的对数密度 $d_i(y)$ 混用。各组 $s_i H_{n_i}-u^2$ 独立趋于 $\kappa_i+\log p_i+G_i^*$，其中 $G_i^*$ 是标准 Gumbel 随机变量，固定阶矩有界，见 [极值尾界](ORTHOGONAL.md)。有限组的最大值条件于 $G$ 后由 Gumbel 分布函数相乘，得到位置参数 $\log\sum_i p_i e^{\kappa_i+b_i^\top G}$。$c(t_i-t_1)=O(1/c)$。故

$$
L=u^2+\gamma+D_0+o(1).
$$

固定一位组 $i$ 的选手，各组除去此人的最大值记为 $H_l$，置 $A_l(y)=s_l H_l+b_l^\top y$。各组极限不受删去一人影响。令 $Y=b_i+G$，并设

$$
N_i=s_i^2+b_i^\top Y-
\max_l\{A_l(Y)+c^2t_i(t_l-t_i)\}.
$$

这里 $c^2t_i(t_l-t_i)=(B_i-B_l)/2+o(1)$。由上述极值极限，$N_i$ 二阶矩有界，且

$$
\mathbb E N_i\longrightarrow
\kappa_i-\gamma+\mathbb E[d_i(Y)-f(Y)] .
$$

**指数矩中的获胜概率。** 高斯平移 $ca_{ij}$ 后，独有坐标均值为 $s_i$，公共向量变为 $Y$。故单人贡献 $J_i$ 为 $\mathbb E\Phi(N_i/s_i)$，但最大值各项还应加 $c(t_l-t_i)Z_0$。该附加项在期望中只付 $O(1/(u c^2))$。确实，若赢家不变，线性项对 $Z_0$ 的无条件均值为零，二阶项为 $O(1/(u^2 c^2))$。换人时的线性近似误差至多 $C|Z_0|/(uc)$，且需两项差在 $C|Z_0|/c$ 内。条件于 $Y,Z_0$ 时各 $s_l H_l$ 独立且密度一致有界，故该概率至多 $C|Z_0|/c$。密度界可由 $m\phi(t)\Phi(t)^{m-1}/s_l$ 分段核对。在 $t<0$ 用 $2^{1-m}$，在 $0\le t\le2u$ 用 $h(t)\le C(1+t)$ 和 $mQ(t)e^{-(m-1)Q(t)}=O(1)$，更右用 $m\phi(2u)/s_l=o(1)$。

**真实尾中的获胜概率。** 给定当前投影 $x=S_c=c+W/c$，公共向量分布为
$Y_x=b_i x/c+(I-b_i b_i^\top/c^2)^{1/2}G$，与 $Y$ 的差为 $O_{L^2}(c^{-2})$。再给定 $Y_x$，当前独有标准坐标的条件均值和方差为

$$
m_i=\frac{s_i(x-b_i^\top Y_x/c)}{c(1-\|b_i\|^2/c^2)},\qquad
v_i=1-\frac{s_i^2}{c^2-\|b_i\|^2}.
$$

消去 $Z_0$，其获胜条件为
$s_i Z_{ij}\ge\max_l[(t_i/t_l) A_l(Y_x)+cx(1-t_i/t_l)]-b_i^\top Y_x$。
在 $x=c,\ Y_x=Y$ 时，方括号和 $N_i$ 中对应项之差恰为

$$
(t_i/t_l-1)\,[A_l(Y)-c^2(1-t_it_l)] .
$$

第一因子 $O(c^{-2})$，第二因子 $O_{L^2}(1)$，因为 $2c^2(1-t_it_l)=B_i+B_l+c^2(t_i-t_l)^2$。恢复 $x,Y_x$ 只再付 $O_{L^2}(c^{-2})$。因此真实条件胜率的正态分布函数输入相对 $N_i/s_i$ 的增加为

$$
\frac u{c^2}\left(W-b_i^\top G+\tfrac12 N_i+o_{L^2}(1)\right).
$$

前两项来自 $m_i-s_i$，第三项来自 $v_i^{-1/2}-1$。因 $N_i/s_i\to0$，Taylor 一次展开并用二阶矩控制，即得单人差。按组比例求和，$n\sim\sqrt{2\pi}u e^{u^2/2}$，所以

$$
\frac{c^2(R-J)}{L e^{L/2}}\longrightarrow
e^{-(\gamma+D_0)/2}
\left[1+\tfrac12\left(\sum_i p_i\kappa_i-\gamma+\mathcal I\right)\right]
\le e^{-\gamma}.
$$

末步用第一节混合不等式和 $(1+x)e^{-x}\le1$。这覆盖固定组数的共享高斯扰动，包括不等半径。未控制组数发散、扰动向量无界或组间独有坐标再相关的情形。

## 四、多个同量级的增长块

这里独有坐标的组合方式改成笛卡尔积。固定 $k\ge2$，每块均增长，令

$$
M=\tau Z+c^{-1}\sum_{j=1}^k b_j H_{n_j},\quad
n_j Q(u_j)=1,\quad b_j=u_j+a_j,\quad
N=\sum_j b_j^2,\quad \tau^2=1-N/c^2.
$$

各块和 $Z$ 相互独立。设 $N=O(\log c)$，$b_j/\sqrt N\to\rho_j>0$，$a_j$ 有界。取子列使 $a_j\to A_j$。记 $\lambda_j=\phi(A_j)/\Phi(A_j)$。则

$$
\frac{c^2(R/J-1)}{N}\to
\frac12\sum_j\rho_j^2 A_j\lambda_j
-\sum_{i<j}\rho_i\rho_j\lambda_i\lambda_j,
\qquad
\frac{c^2(R-J)_+}{L e^{L/2}}\to0 .
$$

因此把预算拆给多个有固定比例、处在竞争区的独立大块，不会提高正交族的绝对系数。这里 $a_j$ 允许正负抵消，不能直接按单块的正负分别取正部。

**矩的核算。** 置 $T_j=b_j(H_{n_j}-b_j)$，$T=\sum_j T_j$。各块分别用 $e^{b_j H_{n_j}-b_j^2/2}$ 归一加权，乘积期望记为 $\mathbb E_*$，联合归一常数即 $J$。按赢家分解后，倾斜的 $T_j/b_j$ 恰服从标准正态 $G$ 给定 $b_j+G\ge H_{n_j-1}$ 的分布，右端竞争者独立。条件事件概率趋于 $\Phi(A_j)>0$，故尾由正常数倍的高斯尾控制。前两阶矩趋于截断正态矩 $\lambda_j,1-A_j\lambda_j$。各块仍独立。

给定块最大值，超限所需 $Z$ 阈值为 $x=c\tau-T/(c\tau)$。风险率 $h=\phi/Q$ 给出精确式

$$
R/J=\mathbb E_*\left[e^{-T^2/(2(c^2-N))}\frac{h(c)}{h(x)}\right].
$$

在 $|T|\le c^2/4$ 上 $x\asymp c$。由 $h(x)=x+1/x+O(x^{-3})$ 得 $h(c)/h(x)=1+(N/2+T)/c^2+O((1+N+|T|)^2/c^4)$。指数因子在期望中可换成 $1-T^2/(2c^2)$，误差 $O(N^2/c^4)$，因为 $\mathbb E_* T^4=O(N^2)$。余区在 $x\ge0$ 时被积函数至多 $C c$，用倾斜高斯尾即可。$x<0$ 时 $T>c^2-N$，改用等价被积函数 $Q(x)e^{-N/2-T}/Q(c)$，得到指数小上界。因而

$$
c^2(R/J-1)=N/2+\mathbb E_*T-\mathbb E_*T^2/2+o(N).
$$

代入矩就得第一式。

**为什么不能联合放大。** 写 $x_j=\rho_j\lambda_j>0,\ z_j=\rho_j A_j$。由截断正态均值 $x_j+z_j>0$。相对系数的两倍是
$\sum_j x_j(x_j+z_j)-(\sum_j x_j)^2$。若 $\sum_j z_j\le0$，第一项至多为 $(\max_j x_j)\sum_j x_j$，严格小于第二项，故最终 $R<J$。若 $\sum_j z_j>0$，则 $\log J=\sum_j\log n_j+O(1)$，用 $L=\sum_j b_j\mu_{n_j}$ 和[极值中心展开](ORTHOGONAL.md#L12)，有

$$
\log J-L/2=-\tfrac12\sum_j a_j u_j+O(\log N)
          =-\tfrac12\sqrt N\left(\sum_j z_j+o(1)\right).
$$

故 $J/e^{L/2}\to0$，而 $L\sim N$。所有收敛子列的绝对正偏差归一化极限均为零，完成论证。
