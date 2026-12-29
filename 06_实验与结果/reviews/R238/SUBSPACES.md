# R238　哪些灰度自由度会改变目标高差

[概要与证据](README.md) · [标量风险和稳健性](RISK.md) · [精确核验](check.py)

这是固定有限窗的一阶代数。下文从正交投影直接推导，未作优先权检索。目标是给灰度消融提供可检验的正反对照。结果不要求像素相互独立，涉及方差时才用白噪声假设。

## 1　模型和可辨性

把所有视图中有效的灰度堆成一列。线性化点、相机、可见性、波段、深度顺序、遮罩及白化变换都冻结。$y$ 是观测减去当前渲染得到的白化残差。$J\in\mathbb R^{n\times d}$ 是渲染对几何的白化雅可比，$B$ 是同点对可调灰度的白化雅可比。用

$$
y=J\theta+b+\varepsilon,\qquad E\varepsilon=0,\qquad
\operatorname{Cov}(\varepsilon)=\sigma^2 I
$$

表示真几何增量 $\theta$、相对锁定灰度的全部确定性亮差 $b$ 和噪声。$b$ 可含灰度初值误差、未建模反射、几何离散化失配和线性化余项。除非另说，不要求它落在 $\mathcal G=\operatorname{col}B$。拟合用

$$
\min_{u,\ a\in\mathcal S}\|y-Ju-a\|^2,\qquad
\{0\}\subseteq\mathcal S\subseteq \mathcal G .
$$

锁定取零空间 $\{0\}$，全释放取 $\mathcal G$，部分释放允许任意固定的灰度列组合。所有亮差无量纲，位置和目标深度按 m，向远为正。读出为 $C^T\theta$，$C\in\mathbb R^{d\times k}$。例如一列可以是坑内平均减外环平均的权向量。若渲染深度本身随所放开的外观参数变化，须另对读出求导并检查可辨性，不能把它直接当作 $C^T\theta$。

记 $P_V$ 为正交投影，$M_V=I-P_V$，$\mathcal H=\operatorname{col}J$。**共用的最小二乘事实**如下。

- 对固定 $u$，最优外观为 $P_{\mathcal S}(y-Ju)$，剩余问题只有 $M_{\mathcal S}y$ 和 $M_{\mathcal S}J$。
- 所有最优解的目标读数唯一，当且仅当 $\ker(M_{\mathcal S}J)\subseteq\ker C^T$，等价于 $\operatorname{col}C\subseteq\operatorname{col}(J^TM_{\mathcal S})$。若不满足，沿着 $Jv\in\mathcal S$ 且 $C^Tv\ne0$ 的方向改几何、反向改灰度，所有像元拟合完全一样。广义逆可以选解，不能恢复丢失的信息。
- 满足时读数为 $W_{\mathcal S}^Ty$，其中
  $$
  W_{\mathcal S}=M_{\mathcal S}J(J^TM_{\mathcal S}J)^\dagger C.
  $$
  它是满足 $J^TW=C,\ W\perp\mathcal S$ 的最小范数解，正交逐列理解。理由是该式满足约束且各列属于 $\mathcal H+\mathcal S$，任何两解之差垂直于这一空间。故 $W_{\mathcal S}^Ty$ 只读最优拟合的部分，将 $Ju+a$ 读成 $C^Tu$。

例如 $J$ 的两列为 $(1,0,1)^T,(0,1,-1)^T$，$B$ 的两列为 $(1,1,0)^T,(0,0,1)^T$。全释放后整体高程平移被第一列灰度吸收，两个绝对高度都不可辨，高差仍可辨。对 $c=(1,-1)^T$，锁定权向量为 $(1,-1,2)^T/3$，全释放为 $(1,-1,0)^T$。只释放第二个灰度就能复现高差，且保留了对绝对高度的约束。保留约束不代表绝对高度无偏。

## 2　精确复现目标所需的最少灰度组合

以下假设全释放时目标可辨，故任何子空间下也可辨。锁定和全释放的读数权矩阵记为 $W_0,W_1$。定义

$$
M=M_{\mathcal H},\qquad \mathcal E=M\mathcal G,\qquad
D=M\mathcal S,\qquad L=W_1-W_0.
$$

$M$ 先排除所有几何已能拟合的亮度变化，$\mathcal E$ 是灰度还能额外拟合的变化。$D$ 是选定灰度组合能额外拟合的部分。

**限制释放的恒等式。** 对每个固定 $\mathcal S$，

$$
\boxed{W_{\mathcal S}=W_0+P_D L},\qquad
\boxed{\mathrm{SSE}_0-\mathrm{SSE}_{\mathcal S}=\|P_D y\|^2}.
$$

这里 $\mathrm{SSE}$ 为最小残差平方和。证明只需把 $W_1$ 投影到 $\mathcal H+\mathcal S$。投影后仍满足 $J^TW=C,\ W\perp\mathcal S$，且在该空间内，故为 $W_{\mathcal S}$。取 $\mathcal S=\{0\}$ 得 $P_{\mathcal H}W_1=W_0$，于是 $L$ 各列都在 $\mathcal E$。利用 $\mathcal H+\mathcal S=\mathcal H\oplus D$ 即得两式。

**最少维数。** 要对每个输入 $y$ 都复现全释放的 $k$ 个读数，充要条件为 $\operatorname{col}L\subseteq D$。所需最少灰度线性组合数为

$$
\boxed{r=\operatorname{rank}L=\operatorname{rank}(P_{\mathcal G}W_0)\le k}.
$$

下界来自 $\dim\mathcal S\ge\dim D$。取 $L$ 列空间的一组基，在 $\mathcal G$ 中逐个取其 $M$ 原像作为释放列，便达到下界。又 $P_{\mathcal G}L=-P_{\mathcal G}W_0$，而 $P_{\mathcal G}$ 限制到 $\mathcal E$ 是单射。若 $v=Mg$，$g\in\mathcal G$ 且 $v\perp\mathcal G$，则 $\|v\|^2=v^Tg=0$。由此得第二个等号。$r$ 是任意实线性组合的最小维数，若只准从原始参数中挑列，可能需要更多。

**不改变目标的最大灰度空间。** 对每个 $y$ 都复现锁定读数，充要条件为 $\mathcal S\subseteq\mathcal G\cap\ker W_0^T$。这是因为 $W_0$ 已在 $\mathcal H$ 中，只需再检验其对 $\mathcal S$ 的正交约束。等价条件为 $D\perp\operatorname{col}L$。该最大空间在 $\mathcal G$ 内余维正好为 $r$，其 $M$ 像等于 $\mathcal E\cap(\operatorname{col}L)^\perp$。它与上面的 $r$ 维复现空间构成直和，经 $M$ 后正交。这两部分对像差下降的贡献可以相加。

因此，一个可辨高差若受外观影响，存在**一个**产生全释放读数的灰度组合。若 $\dim\mathcal E\ge2$，还存在一个保留锁定读数且能拟合额外亮差的组合。第二个组合是否真的降低本次残差，取决于 $y$ 在其方向上的分量。两组宜按 $M$ 后的单位长度配平。在原灰度参数上，组合可用 $MBv=\ell$ 求取，$\ell$ 为 $L$ 的非零列。计算这一方向可能已需一次全模型求解，不保证节省求解成本。

白噪声下还有精确的方差关系。任取目标权重 $h$，

$$
\sigma^2\|Lh\|^2=
\sigma^2\|(W_{\mathcal S}-W_0)h\|^2+
\sigma^2\|(W_1-W_{\mathcal S})h\|^2 .
$$

右一项是相对锁定增加的方差，右二项是与全释放读数之差的噪声方差，来自正交分解。在此模型内，若要对所有输入精确复现全释放读数，也会一并复现它的噪声代价。

## 3　同样的像差下降，几何能差多少

只看一列目标，记 $\ell=W_1-W_0$，$g=P_{\mathcal E}y$，$T=\|g\|^2$，$\delta=\ell^Tg$。$T$ 是全释放相对锁定能降低的残差平方和，$\delta$ 是相应几何改变量。某个受限释放获得下降 $A$，几何相对锁定变化 $u$。若 $T=0$，则所有受限释放均有 $A=u=0$。若 $T>0$，

$$
0\le A\le T,\qquad
\boxed{\left|u-\frac A T\delta\right|
\le
\sqrt{A(1-A/T)\left(\|\ell\|^2-\delta^2/T\right)}} .
$$

取 $z=P_Dg$。因 $z^Tg=\|z\|^2=A$，可写 $z=(A/T)g+v$，其中 $v\perp g$，$\|v\|^2=A(1-A/T)$。再用 $u=\ell^Tz$ 和柯西不等式即得。

**两个端点可以达到。** 若 $\dim\mathcal E\ge2$ 且 $0<A<T$，在 $\mathcal E$ 中选 $v$ 沿 $\ell-(\delta/T)g$ 的正反向，取上式要求的长度。该方向为零时取任一垂直 $g$ 的单位方向。令 $D=\operatorname{span}(z)$，因为 $g^Tz=z^Tz$，确有 $P_Dg=z$。选 $z$ 在 $\mathcal G$ 内的一个原像即可。$A=T$ 可取 $D=\operatorname{span}(g)$，$A=0$ 可取零空间。若 $\dim\mathcal E=1$ 只有两端可取。二维时，中间 $A$ 一般仅有上下两个端点，不能把包络内所有值都当作可达。这里按 $y$ 构造方向只是存在性证明，若实际用同一个带噪输入选方向，不可套用固定方向的方差公式。

特别地，若 $\delta=0$ 且 $\ell\ne0$，两端在 $A=T/2$ 达到 $\pm\sqrt{T}\|\ell\|/2$。此时两种选择的额外方差也相同，均为 $\sigma^2\|\ell\|^2/2$。**锁定和全释放对同一输入给出相同几何，部分释放仍能把几何推向相反两边。** [四像元反例](README.md) 用预先列明的两个组合达到这两个端点。这个结论涉及从多个灰度方向中挑选子空间，不能和[同一投影上逐步减弱惩罚](RISK.md)的标量插值混用。
