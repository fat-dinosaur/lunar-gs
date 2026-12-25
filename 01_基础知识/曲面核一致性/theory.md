# PT02　中心线性化的曲面核与交点高斯平滑何时一致

**结论。** 在单支、非退化、充分致密的二维欧氏地面坐标中，给每个材料中心套用它自己的逆投影微分，归一后通常仍有一个二阶漂移。以核算子减交点目标为正向，固定像点 $q$，令 $y=X_t(q)$。

$$
S_{\sigma,t}c(q)-T_{\sigma,t}c(q)
=\sigma^2\, b_t(y)\cdot\nabla c(y)+O(\sigma^4),\qquad
b_t=\tfrac12(DP_t)^{-1}\Delta P_t+\nabla\log|\det DP_t|.
$$

第二项含有混合二阶导，即使 $\Delta P_t=0$ 也可能非零。固定 $q$ 对 $t$ 求导时，$b_t$ 和 $\nabla c$ 都要跟随交点移动。下文给出两种只改几何的四阶候选，另见[适用范围和反例](limits.md)与[先行检验方案](plan.md)。全文从局部坐标推导，不使用观测或项目实验输入。

## 1　对象和必要假设

$P_t$ 从地面材料坐标 $x=(x_1,x_2)$ 投到二维像面。采用固定地面欧氏长度和面积 $dx$，带宽 $\sigma$ 固定于地面。$c(x)$ 随材料冻结。标量结果逐通道适用。令

$$
w_t(x)=DP_t(x)^{-1}\{P_t(x)-q\},\qquad
S_{\sigma,t}=\frac{\int c(x)e^{-|w_t(x)|^2/(2\sigma^2)}dx}
{\int e^{-|w_t(x)|^2/(2\sigma^2)}dx},\qquad
T_{\sigma,t}=(G_\sigma*c)(y).
$$

这里 $G_\sigma$ 是二维协方差 $\sigma^2 I$ 的归一高斯。$w$ 与题设残差 $r=DP_t(x)^{-1}(q-P_t(x))$ 反号，平方范数相同。后文给出两种符号下的修正式。全程无 alpha、裁剪、额外低通或中心依赖的幅度因子。

取一段紧参数区间，假设 $P_t$、$c$ 充分光滑，下面取一致有界的光滑导数作为充分条件。交点支唯一、远离边界，支附近最小奇异值一致远离零。还要求其余部分的积分及一阶参数导数与局部主量相比指数小。例如在固定有界片上，$DP_t$ 与逆一致有界，片外缘到像点的像距有正下界，且片内无别根。全平面可以用远场增长及可积尾界替代。对孤立支插入一个随交点平移、固定物理尺度的光滑局部窗，窗改变原积分的量及其变分都指数小。只给出局部可逆性不能保证整个算子存在或选中这一支。

## 2　从每个中心的逆微分直接展开

记 $s=x-y$，$A=DP_t(y)$，$H=A^{-1}D^2P_t(y)$，$K=A^{-1}D^3P_t(y)$，$L=A^{-1}D^4P_t(y)$。它们的首指标是地面向量分量，其余为地面输入指标。以下未标明位置的导数均取于交点。左乘 $A^{-1}$ 后，恒等式 $DP_t(y+s)w=P_t(y+s)-P_t(y)$ 给出

$$
\left(I+H[s,\cdot]+\tfrac12 K[s,s,\cdot]+\tfrac16 L[s,s,s,\cdot]+\cdots\right)w
=s+\tfrac12 H[s,s]+\tfrac16 K[s,s,s]+\tfrac1{24}L[s,s,s,s]+\cdots.
$$

依次数同次幂，$w=s+U_2+U_3+U_4+O(|s|^5)$，其中

$$
\begin{aligned}
U_2&=-\tfrac12 H[s,s],\\
U_3&=-\tfrac13 K[s,s,s]-H[s,U_2],\\
U_4&=-\tfrac18 L[s,s,s,s]-H[s,U_3]-\tfrac12 K[s,s,U_2].
\end{aligned}
$$

特别是二次项的负号来自滑动的中心逆微分。若误用固定在交点的逆微分，符号会反。

置 $s=\sigma z$，取 $Z\sim N(0,I_2)$，下文 $E$ 均指对 $Z$ 取期望。基准高斯之外的权重首项为 $1+\sigma a_1(z)+O(\sigma^2)$，其中

$$
a_1=-z\cdot U_2(z)=\tfrac12 \sum_{i,j,k}H^i_{jk} z_i z_j z_k.
$$

把分子先减去 $c(y)$ 倍的分母。常数项全部消掉，分母除以 $2\pi\sigma^2$ 后为 $1+O(\sigma^2)$。由奇偶性，积分中只留偶次幂。有

$$
S=c(y)+\sigma^2\big(\tfrac12\Delta c+\nabla c\cdot E[Z a_1]\big)+O(\sigma^4),\qquad
T=c(y)+\tfrac12\sigma^2\Delta c+O(\sigma^4).
$$

高斯四阶矩为 $E[Z_l Z_i Z_j Z_k]=\delta_{li}\delta_{jk}+\delta_{lj}\delta_{ik}+\delta_{lk}\delta_{ij}$。三种缩并都要计入，得

$$
 b_l=\tfrac12\sum_i H^l_{ii}+\sum_i H^i_{il},\qquad
 \sum_i H^i_{il}=\mathrm{tr}(A^{-1}\partial_l A)=\partial_l\log|\det A|.
$$

直接列出两维分量，

$$
b_1=\tfrac32 H^1_{11}+\tfrac12 H^1_{22}+H^2_{12},\qquad
b_2=\tfrac12 H^2_{11}+\tfrac32 H^2_{22}+H^1_{12}.
$$

平面仿射投影下 $w=s$，两个算子精确相同。一般非仿射情形下，局部 Jacobian 消掉了一阶各向异性，但权重并未围绕交点严格对称。归一能消去常数，不能消去这一阶矩。左复合任意非奇异仿射像坐标变换且同步变换 $q$，$w,H,b$ 都不变。只按投影行列式修正幅度至多直接抵消上述行列式梯度，通常还剩迹项。

**余项与导数。** 取局部窗后写 $w(y+\sigma z)/\sigma=\int_0^1 D_x w(y+\theta\sigma z)z\,d\theta$，在 $\sigma=0$ 光滑延拓。局部 $|w|\ge k|s|$，故所需阶数的 $\sigma$ 导数及再一次 $t$ 导数均被多项式乘 $e^{-k^2|z|^2/2}$ 控制。可以逐项积分和求导。换 $\sigma$ 为 $-\sigma$ 并换 $z$ 为 $-z$，积分不变，奇次项为零。这个论证先把中心移到 $y(t)$，避免在固定 $x$ 的单个核导数中误判多出一个带宽负幂。下文的 $O(\sigma^j)$ 在说明的光滑条件下均包含一次随 $t$ 的余项控制。

**若首项恰为零。** 可继续算四阶，不能据零二阶项断言精确一致。令 $c_j=D^jc(y)[z^j]/j!$，$U_j$ 在 $z$ 处取值，定义

$$
\begin{aligned}
v_2&=-z\cdot U_3-|U_2|^2/2,\quad v_3=-z\cdot U_4-U_2\cdot U_3,\\
a_2&=v_2+a_1^2/2,\qquad a_3=v_3+a_1 v_2+a_1^3/6,\\
D_4&=E[c_3a_1+c_2a_2+c_1a_3]-E[a_2]\,E[c_2+c_1a_1].
\end{aligned}
$$

这是 $S-T$ 的 $\sigma^4$ 系数，余项 $O(\sigma^6)$。二者共有的 $E[c_4]$ 已抵消。对该表达式取沿交点的全导数即得变分四阶系数。

## 3　固定像点的高度变分

点号表示随 $y(t)$ 的全导数，$\delta P$ 表示固定材料点时的 $\partial_t P_t$。由 $P_t(y)=q$，

$$
v=\dot y=-A^{-1}\delta P(y),\quad
\dot A=D\delta P+D^2P[v,\cdot],\quad
\dot H=A^{-1}\{D^2\delta P+D^3P[v,\cdot,\cdot]-\dot A H\}.
$$

这里 $\dot A H$ 作用于 $H$ 的输出。$\dot b$ 将上节的 $H$ 全部换成 $\dot H$ 后缩并。若 $P_t(x)=\pi(x,h(x)+t\eta(x))$，在 $t=0$ 取 $\delta P=p(x)\eta(x)$，$p(x)=\partial_h\pi(x,h(x))$。所以 $D_i\delta P=p_i\eta+p\eta_i$，$D_{ij}\delta P=p_{ij}\eta+p_i\eta_j+p_j\eta_i+p\eta_{ij}$，$p_i,p_{ij}$ 均沿原高度图取导，包含相机非线性。固定地面带宽下

$$
\begin{aligned}
\dot T&=v\cdot(G_\sigma*\nabla c)(y)
       =v\cdot\nabla c+\tfrac12\sigma^2 v\cdot\nabla\Delta c+O(\sigma^4),\\
\dot S-\dot T&=\sigma^2\big(\dot b\cdot\nabla c+b^\top D^2 c\,v\big)+O(\sigma^4).
\end{aligned}
$$

材料冻结仅排除了固定 $x$ 时的显式 $\partial_t c$。交点移动仍产生 Hessian 项。即便某点 $b=0$ 或 $\nabla c=0$，也不能据此断言变分误差首项为零。

用于数值核对的独立恒等式来自**固定** $x$ 的商法则。以当前归一权重为概率，任意残差 $u$ 都满足 $\partial_t S=\mathrm{Cov}(c,-u\cdot\partial_t u/\sigma^2)$，前提是测度和支持固定。对未修正核，$\partial_t w=DP_t(x)^{-1}\{\delta P(x)-D\delta P(x) w\}$。这里的参数导数不随交点移动。修正核须连同修正项一起微分。

**地面面积的约定。** 若在同一欧氏坐标用共同光滑正密度 $\rho_t(x)dx$ 对两个核分别归一，两者二阶系数都再加 $\nabla\log\rho_t\cdot\nabla c$，差和差的变分不变。若只有 S 按曲面面积，T 按平面面积，就必须把 $\nabla\log\rho_t$ 加入差的漂移并相应取全导数。若长度本身采用变动度量或目标为测地热核，则需另行推导。

## 4　只使用每个中心几何量的两种候选

下式中 $H_x,b_x$ 在**地面中心 x** 处计算，无需已知交点、材料梯度或真值。

**方案 A，平移投影核中心。** 保留原协方差，换用

$$
w_A=w+\sigma^2 b_x,\quad r_A=r-\sigma^2 b_x,\qquad
P_{\rm center}(x)=P_t(x)+\sigma^2 DP_t(x)b_x.
$$

仍用原始 $DP_t(x)$，不能把改后的中心位置当作新的基准投影。此时 $a_1$ 改为 $a_1-z\cdot b(y)$，其与 $Z$ 的交矩为 $b-b=0$。因此 $S_A-T=O(\sigma^4)$，$\dot S_A-\dot T=O(\sigma^4)$。投影中心作正向偏移，在固定像点产生反向的地面采样偏移。对任意非常数材料，这种方法依赖完整高斯的二阶、四阶矩，采样或窗口改变后不能原样照搬证明。

**方案 B，带幅度限制的逆投影二次修正。** 令 $d=1+\|H_x\|_F^2\|w\|^2$，其中 Frobenius 范数对两个相等的混合输入位置都计数。取

$$
w_B=w+\frac{H_x[w,w]}{2d},\qquad
r_B=r-\frac{H_x[r,r]}{2d}.
$$

由 $\|H_x[w,w]\|\le\|H_x\|_F |w|^2$，修正量与 $|w|$ 之比最多为 $a/(2(1+a^2))\le1/4$，$a=\|H_x\|_F |w|$。故 $|w_B|\ge3|w|/4$，远场尾界保留，也不会因二次多项式额外引入零点。局部 $H_x=H+O(|s|)$，$d=1+O(|s|^2)$，二次项逐点相消，$w_B=s+O(|s|^3)$，从而 $a_1=0$。奇偶性与第 2 节的余项论证给出同样的点值和变分四阶误差。代价是每个像点上的核不再严格具有高斯形状。

只乘一个依赖中心的正光滑幅度 $a(x)$ 也会新增漂移 $\nabla\log a$。要对所有材料消掉 $b$，必须有 $\nabla\log a=-b$。例如 $P=(x_1+\lambda x_2^3,x_2)$ 时 $b=(3\lambda x_2,0)$ 的旋度非零，局部就没有这种幅度函数。

## 5　两个解析检查

- **纯混合项与移动交点。** $P_t=(x_1-t,(1+\beta(t)(x_1-t))x_2)$，$q=0$。记 $s_1=x_1-t$。在 $1+\beta s_1>0$ 的局部片上，$w=(s_1,x_2/(1+\beta s_1))$。积分掉第二维后，第一维权重为高斯乘 $1+\beta s_1$，固定远边界只给指数小项。交点处 $H^2_{12}=\beta$，$\Delta P=0$，$b=(\beta,0)$。对 $c=x_1+\alpha x_1^2$，点差首项是 $\sigma^2\beta(1+2\alpha t)$，变分首项是 $\sigma^2[\beta'(1+2\alpha t)+2\alpha\beta]$。忽略混合项会漏掉整个效应。
- **单位行列式剪切与四阶锐度。** $P=(x_1+\kappa x_2^2/2,x_2)$，$q=0$。$w=(x_1-\kappa x_2^2/2,x_2)$，$b=(\kappa/2,0)$。在全平面上，给定 $x_2$ 时第一维是均值 $\kappa x_2^2/2$、方差 $\sigma^2$ 的高斯，第二维为标准尺度 $\sigma$ 的高斯。对 $c=x_1$，点差精确为 $\kappa\sigma^2/2$。对 $c=x_1^2$，点差为 $3\kappa^2\sigma^4/4$，方案 A 后仍有 $\kappa^2\sigma^4/2$。方案 B 下 $w_{B,1}=x_1-\kappa^3 x_2^2|x|^2/2+O(|x|^5)$。对 $c=x_1$，高斯矩 $E[Z_1^2 Z_2^2 |Z|^2]=6$，故点差为 $3\kappa^3\sigma^4+O(\sigma^6)$。令 $\kappa$ 随参数变化即可检验变分的四阶锐度。

两个候选都没有恢复全尺度精确卷积。验证四阶要求分离连续极限、几何非退化和积分误差，有限密度上的直接套用见[显式反例](limits.md)。
