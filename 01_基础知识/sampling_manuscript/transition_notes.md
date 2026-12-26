# 临界窗英文节整合说明

[transition.tex](transition.tex) 基于 [R088 截面定理](../../06_实验与结果/reviews/R088/CARRIER.md)、[双权极限](../../06_实验与结果/reviews/R088/PROFILE.md) 和 [临界窗结论](../../06_实验与结果/reviews/R088/WINDOW.md)。整合基线为 6c7a5d4。仅涉及标量限幅单位球，$B$ 固定，暂不对变带宽或双帧作等价断言。

## 引用接口

推荐顺序为 scalar、baseline、precision、kappa、transition。本文只用已有的 theorem、lemma、corollary、proof 环境和标准数学宏，未定义宏。以下标签可直接引用。

| 标签 | 结论 |
|---|---|
| tr:main、tr:loss、tr:second | $\tau_R=\epsilon_R/(Rq^R)\to\tau\in[0,\infty)$ 的归一增量与最优线性规则权和，阈值内含精确 $1/R$ 项。|
| tr:constants | $T_B=\pi(1-q^2)/\sqrt q$、$C_*=\pi\sqrt q$、$F_*(s)=1-s^2+2(1-q)s$。|
| tr:profiles、tr:densities | 窗边矩的概率密度 $p(x)=2hx e^{-hx^2}$，权重代价 $f(x)=2e^{-hx^2}/x$。后者只能在离零尾段上按绝对和收敛。|
| tr:prescribed、tr:sectionvalue | 任意一致有界目标数组的精确样本截面。仅当极限矩 $|m|<T_B$ 时证明精确插值和截面双侧极限。|
| tr:radius | 任意奇样本的最大统一可行半径 $\rho_R\sim T_B Rq^R$。给出 pr:ratios 中第二个比值的首常数。|
| tr:gamma、tr:limits | 同一弱星紧空间中的两个 $\Gamma$ 极限，约束在等号处按恢复列理解。|
| tr:profilelimit | 近最优奇样本的交替归一轮廓在任何可积非负权下强收敛。$\tau>T_B$ 时，翻转点位于 $n/\sqrt R=\sqrt{\log(2/(1-T_B/\tau))/h}$。|

## 需要总稿核实的接口

- 约定 ka:weights 给普通截断 $P_R=\sum_{j<R}c_j\sin\xi\,\mathcal T_j(-s(\xi))$ 的交替非负系数和绝对权展开 $A_R=\log R+\kappa_B+(1-2h+3h^2)/(4hR)+O_B(R^{-2})$。这里 $h=\cos(B/2)$，$s(\xi)=(\cos\xi-1+b^2)/b^2$，$b=\sin(B/2)$，$c_j$ 沿用 ba:series 的归一化。若总稿只保留 $o_B(1/R)$ 余项，同样足够。此处普通截断与 sc:filter 的 $p_*$ 不要求相同，tr:tail 及 tr:bridge 使用 pr:ratios 给出严格衔接。
- 引用 ba:boundary 的推导时已补入负下标低阶矩。对每个谐波及内紧支撑先选角度间隔，再选 $\eta$，从 $k\ge(1-\eta)R$ 求和。余项 tr:negtail 处理 $k<R$ 的新贡献。端点分布的消去只需要负频趋零。
- 用 ba:synthesis 时，边界振幅乘上固定的光滑相位和缩放。反向构造含第二个 Laurent 系数 $a_{-k-R}$，零阶也不丢因子。用 pr:coordinate、pr:osc 补齐有限 R 的全部低阶矩，避免归一化后破坏目标。
- 阈值点 $\tau=T_B$ 只确定常数损失为零，不断言 $1/R$ 项。$\tau=0$ 的次项由反号样本和零噪最优权推出，不需要无噪首常数的余项速度。$\tau_R\to\infty$ 仍应引用标量任意预算的加法常数阶控制。
- 若引言需要说明方法，可区分圆盘内单点 Schur 约束的 Schwarz–Pick 极值、弱星 $\Gamma$ 收敛和带约束的权重重排。正文使用基本复分析和紧性结论，未做新一轮文献查新，不作优先权主张。

## 复核范围

临时 article 入口依次输入 scalar.tex、baseline.tex、precision.tex、ka:weights 的临时公式及 transition.tex，使用 pdfLaTeX draftmode 和禁用 shell escape。10、11、12 pt 各编译两遍，transition 节无溢行、未解析引用或重复标签。11 pt 的上述入口无溢行。10 pt 的 baseline，以及 12 pt 的 baseline 与 precision 各有原有宽度警告。未修改这些章节。尚未用实际 kappa.tex 及总稿版心复排。临时入口和编译产物已移除。只做解析推导与排版检查，未以有限窗拟合检验临界阈值。
