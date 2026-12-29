# 边缘投影的充分性、必要性和阶数

本节只用 [R303 的解析题](../R303/IDENTIFICATION.md) 第 7–20、34–72 行。以下是复核和加强的推导。对照[独立初判](PLAN.md)，真实题面多了未知三维中心误差。它本身可以吸收一部分展宽，故不能把图上水平协方差直接当作面内足迹。

## 1　固定观测接口

长度以 m 计，坡度和视向参数无量纲。每次独立重抽三个独立中心高斯量 $U\in\mathbb R^2,D\in\mathbb R^3,G\in\mathbb R^2$，协方差各为 $S\succ0,T\succeq0,V\succ0$。令
$$
 X=U+D_x,\quad Z-h=D_z+(b+G)^TU,\quad
 B=\begin{pmatrix}I_2\\ b^T\end{pmatrix},\quad e=(0,0,1)^T .
$$
$b$ 任意。$S$ 是面内抽点的物理铺展，$V$ 是坡度扰动的协方差。相机另有独立的、已知的像元卷积核。投影 $p_q=P_q(X,Z-h)^T=X+q(Z-h)$，$P_q=[I_2\ q]$。观察每一视口**各自**的归一化点分布，无跨眼配对。目标是 $(S,b,V,T)$，没有把被平移消去的 $h$ 列入目标。允许逐阶减去独立卷积核在每个方向的已知累积量。以下所有投影矩均已校正。

**结论。** 在这个全参数族上，观测映射对所有参数一一对应，当且仅当可用视向中至少有三个互异且非零的 $q$。允许三个向量共线。此断言同时适用于完整边缘和截至六阶的边缘矩。若不超过五阶，即使任意多视向也不能保证一一对应。这里的必要性针对全族保证，特定参数或附加约束可降低要求，见[两视的进一步分类](TWO_VIEWS.md)。

## 2　单独核算高阶系数

记 $C=BSB^T+T+ee^T\operatorname{tr}(SV)$。沿图上方向 $a$，置 $\eta=a^Tq$、$\ell=a+\eta b$、$u=(a^T,\eta)^T$。给定 $G$，标量 $Y=a^Tp_q$ 是零均值高斯，方差
$$
 W=u^TTu+(\ell+\eta G)^TS(\ell+\eta G).
$$
所以 $K_Y(t)=K_W(t^2/2)$。在零点附近展开，$\kappa_{2j}(Y)=(2j-1)!!\,\kappa_j(W)$，奇阶全零。高斯平方项配方给出
$$
 K_W(s)=s u^TTu-\tfrac12\log\det(I-2s\eta^2 SV)
     +s\ell^T(S^{-1}-2s\eta^2 V)^{-1}\ell .
$$
只需到 $s^3$。例如对数行列式贡献 $s^k 2^{k-1}\eta^{2k}\operatorname{tr}((SV)^k)/k$。令 $M=SVS,N=SVSVS$，得到
$$
\begin{aligned}
\kappa_2 &=u^TCu,\\
\kappa_4 &=12\eta^2\ell^TM\ell+6\eta^4\operatorname{tr}((SV)^2),\\
\kappa_6 &=360\eta^4\ell^TN\ell+120\eta^6\operatorname{tr}((SV)^3).
\end{aligned}
$$
系数与原文第 46–56 行一致。每视口只需方向累积量，不必观察 $W$。直接给 $\eta=0$ 的四、六阶式恒为零，不能拿它们除以零。

### 三张平面足够的原因

把后三个量依次除以 $1,12\eta^2,360\eta^4$，得到三个三变量齐次二次型
$$
 Q_0=u^TCu,\qquad Q_1=\ell^TM\ell+\tfrac12\eta^2\operatorname{tr}((SV)^2),
 \qquad Q_2=\ell^TN\ell+\tfrac13\eta^2\operatorname{tr}((SV)^3).
$$
对非零 $q$，观测给出它们在平面 $\eta=a^Tq$ 上的限制。除法时缺的一条直线可由同平面二次多项式连续延拓。正视 $q=0$ 整面都缺高阶约束，不能这样补。

若两个候选二次型限制相同，差在某平面上消失。将 $\eta$ 换元为 $\eta-a^Tq$ 即知差含该线性因子。三个不同平面给出三个不成比例的因子，非零二次式不可能含全，故三个完整二次型都唯一。有限方向也可实现。每个斜视选三个互不平行且不垂直于 $q$ 的 $a$，就足够确定该平面上的二次型。不要求所有视口选相同方向。原例三组固定方向也满足条件。

由 $Q_0$ 读 $C$，由 $Q_1,Q_2$ 的水平块读 $M,N$，由 $Q_1$ 的交叉块读 $Mb$。利用 $N=MS^{-1}M$ 和正定性，
$$
 b=M^{-1}(Mb),\qquad S=MN^{-1}M,\qquad
 V=S^{-1}MS^{-1},\qquad T=C-BSB^T-ee^T\operatorname{tr}(SV).
$$
至此给出充分性。该证明利用高阶式中已知的公共因子。任意分布的四阶齐次多项式可含三个平面因子的乘积，不能照此推广。

## 3　为何两斜视外加正视仍不能保证识别

**手算例。** 取 $q=\pm e_1,0$，令 $(r,s)$ 为 $(2,1)$ 或 $(1,2)$。独立标准高斯向量 $\xi,\zeta$ 与 $D$ 独立。设
$$
 U=(r\xi_1,\xi_2)^T,\quad b=(s/r,0)^T,\quad
 G=(\zeta_1/r,\zeta_2)^T,\quad T=\operatorname{diag}(s^2,1,r^2).
$$
两组均满秩。深度为 $Z-h=s\xi_1+\xi_1\zeta_1+\xi_2\zeta_2+D_z$。在 $q=t e_1$，第一图坐标为
$$
 (r+ts)\xi_1+t(\xi_1\zeta_1+\xi_2\zeta_2)+D_1+tD_z .
$$
第二坐标 $\xi_2+D_2$ 不变。$t=1$ 时 $r+s$ 相同，$t=-1$ 时 $r-s$ 反号，可同时反转 $\xi_1,\zeta_1$ 保持乘积。两斜视的平移方差都为 5。正视水平点都是协方差 $\operatorname{diag}(5,2)$ 的高斯。故三张图的各自**完整分布**一致，尽管平均坡度分别为 $1/2$ 和 2。两组联合点的二阶量也相同，
$$
 C=\begin{pmatrix}5&0&2\\0&2&0\\2&0&7\end{pmatrix}.
$$
两眼用的反号规则不同，未构成同一个联合配对变换。若额外要求两斜视的平均投影都不翻转，此例第二组不合格。

**任意两斜视。** 给定任意互异非零 $q_1,q_2$，取非零 $\alpha,\beta$ 使
$$
 d=q_1-q_2,\quad r=\beta q_1-\alpha q_2,\quad
 r'=-\beta q_1-\alpha q_2,\quad s=\alpha-\beta,\quad s'=\alpha+\beta
$$
中的 $r,r'$ 均非零。只需避开有限种比例。再选同时不平行于两者的 $l$。写 $R=[r\ l]$，令 $R^Tb=(s,0)^T$，$W=BR$，另一组加撇。取任意正对角 $\Lambda$，并取
$$
 U=R\xi,\qquad G=R^{-T}\Lambda^{1/2}\zeta,\qquad T=L I_3-WW^T
$$
及对应的加撇版本。$L$ 大于两矩阵 $WW^T,W'W'^T$ 的最大特征值。这样两组 $S=RR^T,V=R^{-T}\Lambda R^{-1},T$ 都正定。$r'\ne\pm r$ 保证 $S'\ne S$。两组均有 $G^TU=\sum_j\sqrt{\lambda_j}\xi_j\zeta_j$。

投影 $P_1W$ 的第一列为 $\alpha d$，加撇后不变。$P_2W$ 的第一列为 $\beta d$，加撇后反号。第二列均为 $l$。因此每眼的投影平移协方差也不变，第二眼同时翻转第一对高斯坐标即保持边缘同分布。正视的水平协方差一律为 $L I_2$，点为高斯。只观察两斜视时，还可直接为两组指定同一个已知 $T$。少于两斜视的设计是此构造的子集。这就排除了任何只含两个不同非零视向的全族保证。

## 4　六阶与满秩条件各自管什么

**二维五阶仍不足。** 取 $S=\operatorname{diag}(1,2)$ 或 $\operatorname{diag}(2,1)$，$V=\epsilon S^{-2}$，$b=0$，
$$
 T=\operatorname{blockdiag}(3I_2-S,1-3\epsilon/2),\qquad 0<\epsilon<2/3 .
$$
此处数字按 m 计。两组均有 $C=\operatorname{diag}(3,3,1)$，$M=\epsilon I_2$，$\operatorname{tr}((SV)^2)=5\epsilon^2/4$，且所有奇阶为零。即使获得完整三维点至五阶的联合矩也无法区分。$N=\epsilon^2 S^{-1}$，在 $a=q=e_1$ 的六阶差为 $180\epsilon^2$。仅靠矩且给全族保证时，六阶确有必要。[误差分析](STABILITY.md)给出这对例子的样本尺度。若独立知道 $T_{xx}$，便能从 $C_{xx}$ 取回 $S$，四阶可恢复其余参数。水平方向只有一维时，四阶还能从正数 $M=S^2 V$ 和 $(SV)^2$ 反解 $S$。上述最低阶结论不可移到这些子族。

**坡度扰动秩亏。** 对任一奇异 $V$，选非零 $H\succeq0$ 满足 $\operatorname{im}H\subseteq\ker V$ 且 $S-H\succ0$。分解 $U=U'+\delta$，两个独立高斯的协方差为 $S-H,H$，均独立于 $D,G$。因 $G^T\delta=0$ 几乎处处，$B\delta$ 可整体移入高斯中心误差。替换 $S\mapsto S-H,T\mapsto T+BHB^T$ 后，完整三维点分布仍相同。允许任意 $T$ 时，任何秩亏点都不能唯一恢复全参数。

若 $V=vv^T$ 为秩一，仍可从高阶二次型恢复 $\lambda=v^TSv=\operatorname{tr}N/\operatorname{tr}M$，因为 $N=\lambda M$。令 $S_*=M/\lambda$，则 $S_*b$ 可读，且 $b^TMb=(Mb)^TM^+(Mb)$，其中 $M^+$ 为伪逆。可识别的组合还包括
$$
 T_*=C-\lambda ee^T-BS_*B^T=T+B(S-S_*)B^T.
$$
$S-S_*\succeq0$ 且 $V(S-S_*)=0$，这是沿未受坡度扰动的方向仍与平移混合的部分。不能由秩亏直接推成所有量均不可知。
