# 两份首轮判断与信息边界

[登记](PLAN.md)规定两个独立上下文。均报告仅见给定题设和继承的任务消息，首轮未读工作稿、其他复核者判断、文件或外部资料。首次调用中途暂停，之后在原上下文继续同一题。下列记录由主持人整理，先于开放正文。主持人的 [SMALL](SMALL.md) 已于两份完整回传之前落盘，其中准确的一阶系数来自读过原稿后的二阶展开。两名复核者没有收到这个推导。

## A · 熵差

给了中心矩断言和按格心指数匹配的生成法。独立得到正向条件协方差除以 $\varepsilon$ 为 $C=A+D$，其中 $A=DT,\ D=E[\operatorname{Cov}(Y\mid B)\mid G]/\varepsilon$。反向 Fisher 矩阵为 $N_j/\varepsilon$，$N_j=\varepsilon I+E[A\mid B=j]$。热流得分组合先给标量熵下界，线性变换后给矩阵下界。若 $f(u)=u-1-\log u$，则
$$
 E|Y-G-X|^2+2E[\max_i x_i\cdot G-X\cdot G]
 +E\operatorname{tr}\{f(C)+f(N_B)\}
 \le 2\Delta+(d+1)\varepsilon.
$$
对 $T-\mathrm{id}$ 作高斯旋转，另证条件方差趋零，得到 $\mathbb E|X-EX|\le(\pi+1)\sqrt{2\Delta}+4\pi\Delta$。分割内方差不能漏，正负半轴分格反例及两点 $\pm b$ 对两种增长阶的必要性见 [ENTROPY](ENTROPY.md)。初次中断前已给出标量版断点，恢复后独立给出双矩阵版。该证明未调用最优输运映射。

## B · 正侧

只给模型及 $R-J\le C e^L L/c^2$ 目标。对 $L\le1$，独立选择任一原方向 $u$，按轴分解 $G=Zu+Y$，记 $\rho_i=a_i\cdot u,\ b_i=a_i\cdot Y,\ \delta_i=1-\rho_i$，$B=\max b_i$。令
$$
 W=\max_i (b_i-c\delta_i)/\rho_i,\qquad 0\le W\le2B .
$$
以 $k$ 表所选索引。则 $R=E[Q(c-W)/Q(c)]$，而 $J\ge E\exp(c\rho_k W+c^2\delta_k^2/2)$。正态风险率递增且 $\lambda(c)\le c+1/c$，故
$$
 R-J\le (1+\pi)c^{-1}E[W e^{2cW}]\lesssim V/c .
$$
末步由 $EB\le V$、$B$ 的 Lipschitz 常数不超过 $\sqrt{2\pi}V$ 和高斯矩界。此路与主持人同取组内方向，用风险率一步上界替代轴向积分。

对 $L\ge1$，B 另给了平滑凸包投影方向场 $v(x)=E_Z\operatorname{Proj}_{\operatorname{conv} A}(2(x+Z)/c)$ 和沿 $\{M=c\}$ 各面双向积分的论证，拟以 $\operatorname{tr}Dv\le V$ 及倾斜律下 $E_*[1-a_{i(G)}\cdot v(G)]\le4V/c$ 传至边界。该支涉及面积公式、覆盖和单射区间。本文不需要它，未把这一路径当作已核验的证明。后续单独复验原稿的随机子集路线。
