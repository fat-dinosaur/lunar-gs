# R077　有噪常数式的一致性边界

[主报告](README.md) · [固定步长的分离](SPLIT.md) · [无噪极限](LIMIT.md) · [常数公式](FORMULA.md)

进一步问步长 $t=t_R$ 可以多小。这里以减去全部已知项后的**绝对余项**为准，非相对误差。保留 $B$ 在 $(0,\pi)$ 的任一紧集，$0<t\le1/2$，$\epsilon=q^R$。记
$$
 \Delta_R=\frac{M_R(\epsilon)}{\epsilon}
   -\log R-\gamma_E+\log h-C(t)-K(B,t).
$$
则
$$
 \boxed{\qquad \Delta_R\longrightarrow0
       \quad\Longleftrightarrow\quad
       \log(1/t_R)=o(R).\qquad} \tag{1}
$$
同时，全部正步长上一致有 $\Delta_R\le o_B(1)$。更定量地，若 $t\le e^{-cR}$，$c>0$ 固定，取
$$
 \delta=\min\{1/2,(\pi-B)/4,\sin^2(B/2)c^2/16\},
$$
则 $\Delta_R\le-\delta^2/16+o_B(1)$。这只是严格缺口，未算指数小步长下的精确新极值。证明分别利用仅首帧的奇部约束、接近 Nyquist 频率的窄缺口和一条由测量窗产生的必要条件。

## 1　不除以小步长的上界

由 [SPLIT](SPLIT.md)，步长远离零时 (1) 的充分性及上界已成立。以下沿任意 $t\to0$ 的序列工作。约定第一世界目标导数为正，否则对两物面同时取补。记两组光学差场为 $D=F-G,\ E=F(\cdot+t)-G(\cdot-t)$，数据为 $d_n,e_n$。设
$$
 s_n=d_n/(2\epsilon),\qquad
 r_n=(-1)^n(e_n-d_n)/(4\epsilon),\qquad
 s_n^*=\operatorname{sign}(n)(-1)^{|n|-1},\quad
 \eta_n=1-s_n^*s_n\ \ (n\ne0).
$$
则 $|s_n|,|r_n|\le1$，$0\le\eta_n\le2$。重要的是
$$
 \operatorname{sign}(n)r_n\ge-\eta_n/2,\qquad n\ne0. \tag{2}
$$

**仅首帧的界。** 令 $N_R$ 为单张有符号奇物面 $p$ 在 $|p|\le1/2$ 下，光学场 $P$ 满足 $P(n)=0,\ |n|\le R$ 时的原点导数模上确界。则
$$
 N_R/q^R\le K(B,0+)+o_B(1).
$$
可直接复用 [LIMIT 第 1、2 节](LIMIT.md)。奇性使 (5) 对避开零的正频测试函数变成
$2\mathcal P[\varphi]=-iU_R[\varphi(\omega)/(H(\omega)\sin\omega)]$，因为正频、负频贡献相反。只需 $u_j=0,j<R$，其余系数界与 (4) 不变。高谐波消失的相位检验完全相同，(7) 中的分式为 $-iA/(H\sin\omega)$，故 $|A|\le H\sin\omega\,k$。用同一端点排除论证和 [VALUE](VALUE.md) 的外函数界即得结论。单约束下的多项式逼近仍用 LIMIT 第 3 节，零端权幂降为 $3/2$。反向界也可取 $C=A$ 并抽取所合成物面的奇部。

现在从原物面差的一半扣除按 [SPLIT 第 1 节](SPLIT.md) 的 $Z_d/(2H)$ 合成的增量。该增量全轴范数 $O_B(R^{-1/2})$，完全不涉及 $t$。扣除后光学首帧为零，取奇部不改原点导数且不增范数。因此
$$
 \frac{D'(0)}{2\epsilon}
 \le (1+O_B(R^{-1/2}))\frac{N_R}{\epsilon}
       +A_R-\sum_{1\le |n|\le R}\frac{|a_{|n|}|}{2}\eta_n
       +O_B(R^{-1/2}). \tag{3}
$$
其中 $a_n$ 为 $P_R$ 正弦系数，$A_R=\sum |a_n|$。增量导数按 $iP_R$ 计算，余项只对提升本身使用谱总变差界。

剩余偶乘子项给
$$
 F'(0)-D'(0)/2=(e_0-d_0)/(2t)+O_B(t\epsilon).
$$
确实，抽去 $\mp1/(2t)$ 后，次数到 $R$ 的两列 Chebyshev 权的离散绝对和为 $O_B(t)$，因为 $\sum_{k\ge1}(k+1)^{-3/2}<\infty$。余尾作用于有界场后为 $O_B(tq^R/R)$，见 [LIMIT 第 1 节](LIMIT.md)。由 $C(t)=2/t+O(t)$ 及 $K(B,t)=K(B,0+)+O_B(t^2)$，合并可得对每个可行对
$$
 \frac{F'(0)}{\epsilon}-A_R-C(t)-K(B,t)
 \le -\frac{2(1-r_0)}{t}
      -\sum_{1\le |n|\le R}\frac{|a_{|n|}|}{2}\eta_n
      +o_B(1). \tag{4}
$$
此上界对趋零步长没有速率要求。$A_R$ 换成 $\log R+\gamma_E-\log h$ 只差 $o_B(1)$。

## 2　次指数小步长仍可达

只需处理 $t\to0$ 且 $\log(1/t)=o(R)$。取小量 $\sigma>0$，用固定光滑偶截断在圆周的 $\pi$ 点附近挖去宽 $2\sigma$ 的区间，在离 $\pi$ 至少 $2\sigma$ 处仍取值 1，过渡区取值于 $[0,1]$。除以平均值，所得非负偶函数 $p_\sigma$ 的傅里叶系数 $b_n$ 满足
$$
 b_0=1,\quad b_{-n}=b_n,\quad |b_n|\le1,\qquad
 |b_n|\le C\sigma(1+|n|\sigma)^{-2}\quad(n\ne0).
$$
最后一界由缩放截断并分部积分两次得到。置 $d_0=-2\epsilon,e_0=2\epsilon$，在 $n\ne0$ 取
$$
 \frac{d_n}{2\epsilon}=(1-|b_n|)s_n^*-b_n,\qquad
 \frac{e_n}{2\epsilon}=(1-|b_n|)s_n^*+b_n .
$$
两者都合规，$e_n-d_n=4\epsilon b_n$ 对全窗成立。首帧对应的奇权损失为
$$
 \sum_{n=1}^R |a_n||b_n|
 =O_B\big(\sigma\log(e/\sigma)+R^{-1/2}\big)
$$
（用 [SPLIT 第 3 节](SPLIT.md) 的 $|a_n|\le2/n+C_B/\sqrt R$）。两帧中心仍取满幅，所有其他偶权的影响仅 $O_B(t)$。

关键是该选择还让**精确提升**便宜。沿用 SPLIT 的 $s(\xi)=(\cos\xi-1+L)/L$ 和 $L=\sin^2(B/2)$。差数据 $e-d$ 的正弦矩为零，余弦矩由对概率 $p_\sigma(\xi)d\xi/(2\pi)$ 积分得到。支撑上有
$$
 |T_k(s(\xi))|\le \exp(k[\log(1/q)-c_B\sigma^2])
$$
其中 $c_B>0$ 可在带宽紧集统一选取。理由是 $|s|$ 在 $\pi$ 达唯一最大，$\operatorname{arcosh}|s(\pi-y)|=\log(1/q)-y^2/(4h)+O_B(y^4)$。因而第 $k$ 项的提升系数为
$O(\exp[-c_B R\sigma^2](q e^{c_B\sigma^2})^{R-k})$，括号内的比可统一小于 1。将 SPLIT 的提升分子写为
$$
 Z_e-e^{-it\omega}Z_d=Z_{e-d}+(1-e^{-it\omega})Z_d.
$$
后一项除 $\sin(t\omega)$ 时无小步长损失。前一项的振幅及导数多出指数小因子。由同一全轴振荡界，两个物面增量范数至多
$$
 C_B R^{-1/2}\big(1+e^{-c_B R\sigma^2}/t\big).
$$
取 $\sigma=\sqrt{\log(1/t)/(c_B R)}$ 即趋零且增量为 $O_B(R^{-1/2})$。围绕半亮收缩无噪近极值对再叠加，同一双世界精确实现所设差数据。导数按 SPLIT 式 (2) 复算，误差仍为 $O_B(\epsilon/\sqrt R)$。故损失为 $o_B(1)$，得 (1) 的充分性。这里没有要求在所有步长下都坚持原先第二帧的全窗交替误差。

## 3　指数小步长强制损失

取 $t\le e^{-cR}$ 及本文开头的 $\delta$。本节所有卷积及系数按圆周归一化测度计算。以
$$
 Q_R(\xi)=\frac{(-1)^R T_R(s(\xi))}
  {\displaystyle\frac1{2\pi}\int_{-\pi}^\pi (-1)^R T_R(s(u))du}
$$
为三角多项式，分母对充分大 $R$ 为正且 $\asymp_B q^{-R}/\sqrt R$。由上一节的端点展开，在 $\pi$ 附近它是正的高斯尺度峰，带内未归一化绝对值至多 1，远端贡献一致指数小。因此 $\|Q_R\|_1=O_B(1)$，每个固定 $n$ 有 $\widehat Q_R[n]\to(-1)^n$。

若 $|\xi|\le B+2\delta$，有 $|s(\xi)|\le1+2\delta/L$，故
$\operatorname{arcosh}\max(1,|s|)\le2\sqrt{\delta/L}\le c/2$。在这个区间，未归一化多项式及其前两阶导数均为 $O_B((1+R)^4 e^{cR/2})$。例如在 $s\in[-1-2\delta/L,1]$ 对 $T_R$ 作两次多项式 Markov 估计，再用链式法则。故对任一支撑在 $[-\delta,\delta]$ 的可积核 $\Psi$，有
$$
 \|Q_R*\Psi\|_{C^2([-B-\delta,B+\delta])}
 \le C_B\|\Psi\|_1(1+R)^5 q^R e^{cR/2}. \tag{5}
$$

差场 $E-D$ 的谱仍在 $[-B,B]$，全轴幅度为 $O(t)$（两张光学图导数一致有界）。将 (5) 的乘子先乘以光滑紧支撑截断，在闭带邻域取 1，带外延至 $B+\delta$ 以内。其逆变换的 $L^1$ 范数受 $C^2$ 范数控制，故谱配对后除以 $4\epsilon$ 为 $O_{B,c,\Psi}((1+R)^5 e^{-cR/2})$。而该三角多项式只含 $|n|\le R$ 项，配对就是
$$
 \sum_{|n|\le R}\widehat Q_R[n]\widehat\Psi[n](-1)^n r_n=o(1).
$$
特别地，只要 $\widehat\Psi$ 绝对可和，就有
$$
 \sum_{|n|\le R}\widehat\Psi[n]r_n=o(1) . \tag{6}
$$
这里先取有限项，再由 $|r_n|\le1$ 和 $\|Q_R\|_1$ 一致界控尾，无需任何窗外观测。

取 $w$ 为 $[-\delta/4,\delta/4]$ 上归一化均匀核的四次卷积，$\Psi=w-iw'$。它支撑在 $[-\delta,\delta]$，且
$$
 \widehat\Psi[n]=(1+n)\beta_n,\qquad
 \beta_n=\operatorname{sinc}^4(n\delta/4),\qquad \beta_0=1.
$$
系数绝对可和。所有非中心系数与 $n$ 同号或为零。代 (2) 入 (6) 得
$$
 1\le (1-r_0)+\sum_{1\le|n|\le R}
             |1+n|\beta_n\,\eta_n/2+o(1).
$$
因为 $|n||1+n|\beta_n/2\le n^2\beta_n\le16/\delta^2$，右侧至多
$$
 \frac{16}{\delta^2}
 \left(\frac{2(1-r_0)}{t}
 +\sum_{1\le|n|\le R}\frac{|a_{|n|}|}{2}\eta_n\right)+o(1).
$$
最后一步不能把逐项 $O(R^{-1/2})$ 差直接加到全窗。先把带 $\beta_n$ 的和截到固定 $N$，用 $|a_n|/2\to1/n$，再以 $\sum_{|n|>N}|1+n|\beta_n$ 一致控尾并令 $N\to\infty$。带宽在紧集变化时 $\delta$ 有共同正下界，所有核及尾估计仍一致。合并 (4) 得 $\Delta_R\le-\delta^2/16+o_B(1)$。若 $\log(1/t_R)/R$ 不趋零，则存在上述指数子列，从而常数式不可能有趋零的绝对余项。至此证毕。
