# E023　临界窗优先权复核（阶段收尾）

[英文稿](../../01_基础知识/sampling_manuscript/transition.tex) · [核查范围](PLAN.md) · [独立 BibTeX](sources.bib) · [前轮有噪证据](../有噪局部恢复/原文证据.md)。截至 2026-12-26，依收尾指令停止扩检。以下是已核正文的范围判断，未对英文稿全文完成证明审查。

**保守判断**　有限窗锐指数、带噪标量恢复对偶、调和级数放大、有限点强制交替和同时指定样值及导数都有直接先例。本表所核定理没有同时给出下列三项。不能由此承诺优先权。

- [baseline.tex](../../01_基础知识/sampling_manuscript/baseline.tex) 的目标为全实轴实函数限幅 1、闭分布谱 $[-B,B]$、整数 $[-R,R]$ 零读数下的中心导数。$q=\tan^2(B/4)$。可区分点是 $q^{-R}D_R(0)\to\pi\sqrt q$，并要求对带宽内紧集一致。
- [scalar.tex](../../01_基础知识/sampling_manuscript/scalar.tex) 先扣除**精确**无噪半径再除以正噪声预算。设 $\ell=\log_+(\epsilon/q^R)$、$W=\log(1+R/(1+\ell))$。待审的是归一增量与 $W+\log(1+\min(\ell,W))$ 的差一致有界。前轮同阶界不能吸收以加法精度衡量的 $\log\log R$。当主项有界时也不能宣称相对渐近等价。
- [transition.tex](../../01_基础知识/sampling_manuscript/transition.tex) 的 $T_B=\pi(1-q^2)/\sqrt q$ 同时出现在任意奇样本立方体内半径 $\rho_R\sim T_B Rq^R$ 和权重损失的转折处。固定 $\tau=\lim\epsilon_R/(Rq^R)$ 时，增量常数损失在阈值以下和等号为零，以上为 $2E_1(\log(2/(1-T_B/\tau)))$。最优权和另有 $\tau\Delta'(\tau)$ 的扣项。等号不含 $1/R$ 次项保证。这个阈值不同于噪声项和无噪项开始同阶的位置。给定数组在极限矩取边界值时，也未断言逐个数组最终可插值。

## 来源简表

按链接版本的原文页码。BibTeX 中两篇以 arXiv 版本引用并附期刊 DOI，页码勿在不同版本间直接搬用。

| 引用键及原文 | 核验位置 | 最接近之处与缺口 |
|---|---|---|
| [Slepian1978Discrete](https://www.math.ucdavis.edu/~saito/data/ONR15/PSWF-V.pdf#page=17) | 式 (13)、(21)、(23)，印刷页 1387 §2.5 式 (58) | 固定序号的离散 prolate 极端谱。用互补带宽得到同一 q。按 (23)，奇长窗最小本征向量为偶，奇子空间须换序号。 |
| [KempfFerreira2004Particles](https://sweet.ua.pt/pjf/PDF/Ferreira2004g.pdf#page=8) | pp.12073–12074，式 (16)–(17) 及其前本征向量讨论 | 固定间距、增长点数的最难归一化超振荡，已有交替符号和中间幅度较大的数值观察。以全局能量及数据向量二范数计费，未给任意奇数据的限幅立方体半径。 |
| [AdcockHuybrechs2014Resolution](https://arxiv.org/pdf/1105.3426#page=11) | 作者稿 pp.9–11，定理 2.2–2.3，式 (9)、(12)–(13) | 取延拓参数 $\pi/B$ 得 $E^{-1}=q$。余弦坐标和最近障碍不能再作为新意。 |
| [LeeFerreira2014Derivative](https://sweet.ua.pt/pjf/preprints/deriv-superosc.pdf#page=4) | 作者稿 p.4 定理 1、式 (2) | 给两组位置任意实样值与导数，求最小能量插值。令整数样值全零、中心导数为 1 再取最小范数的倒数，直接得到能量球版无噪问题。全实轴峰值约束不能由此等同。 |
| [OlevskiiUlanovskii2015Irregular](https://numdam.org/item/10.1016/j.crma.2014.10.018.pdf#page=2) | pp.47–48，空间定义、定理 1 和前文 | 同类 Bernstein 限幅空间，研究无限采样集固定密度、带宽趋临界时的对数增长。有限窗固定带宽的插值方向、导数目标和极限参数均有差异。 |
| [Chen2020Derivative](https://link.springer.com/content/pdf/10.1186/s13634-020-00668-5.pdf#page=4) | pp.1、3–4，式 (3)–(5)、例 1 | 逐点误差按符号攻击 Shannon 微分公式，出现调和级数。不能据指定核推出所有最优规则的精确权和。 |
| [EttehadFoucart2020Observation](https://arxiv.org/pdf/2004.00192#page=10) | pp.8–11 式 (36)、(42)–(49)，定理 4 | 零子空间、单位球、误差取最大模，直接给任意恢复法的标量对偶及系数一范数罚项。没有计算本稿的临界值。 |
| [Barnett2020Contiguous](https://arxiv.org/pdf/2004.09643#page=6) | pp.5–6，Remark 4，式 (1.6) 前 | 连续截块极限联系 prolate，明确 $\cot^2(\pi\alpha/4)$。前因子有待复核的冲突，见下。 |
| [HuangZhang2026Localized](https://arxiv.org/pdf/2611.11461v2#page=14) | pp.2–3 式 (1.4)，pp.12–15 定理 2.3–2.5 式 (2.24) 及 remark | 最接近的有限局部最优恢复。全局二范数单位球，取 $-n+1,\ldots,n$ 样本，最坏区间点值误差与 $n^{-1/2}q^{n+1/4}$ 同阶。不同目标及约束，不可将误差不等式求导。按预印本引用。 |

**奇偶复核。** Slepian 用周每格，取 $W_0=B/(2\pi)$、$N=2R+1$。式 (13) 把 $\lambda_{N-1-k}(N,W_0)$ 化为 $1-\lambda_k(N,1/2-W_0)$。按式 (58) 文本，其阶为 $N^{k+1/2}q^N$，固定 k。式 (23) 给中心反射符号 $(-1)^{N-1-k}$，故奇块最小值用 $k=1$。开方为 $N^{3/4}q^{N/2}$，仍是能量到二范数的量。把窗长当 R、漏掉奇偶、直接用它标定 $T_B$ 都会改变结论。

## OCR 及版本疑点

1. **存在实质冲突，不能简单归咎 OCR。** Slepian 式 (58) 的可检索文本中 $\alpha_S=1-\cos(2\pi W)$，代互补带宽后为 $1+\cos B$。因此 k 为零的带宽因子读作 $(1+\cos B)^{1/4}/(1-\cos B)^{1/2}$。[Barnett v3 HTML 的 Remark 4](https://arxiv.org/html/2004.09643v3) 令 $\alpha=B/\pi$ 后两处正负号相反，其 PDF 提取文本也如此。两者的指数底数相同。尚未看清 Slepian 原版图像或核对勘误，不判谁误，不据此前因子定稿。
2. **疑似转录。** Slepian 式 (24) 的检索文本把互补带宽的向量关系读成与格点无关的符号乘反序向量。由 (21) 非对角元直接计算，互补矩阵应与 $I-P$ 相差逐格 $(-1)^j$ 对角共轭。故只用式 (13)、(23) 判序号和奇偶，暂不引用 (24) 的符号。
3. **可排除的抽取歧义。** Huang–Zhang 的 PDF 纯文本会把上下标及根式分母打散。[HTML 定理 2.5 式 (2.24)](https://arxiv.org/html/2611.11461v2) 确认为除以 $\sqrt n$ 且正切幂为 $2n+1/2$。Olevskii–Ulanovskii p.48 的临界参数以显示公式 $\sigma\uparrow\pi$ 为准，紧邻叙述提取出 1，两者不一致。

**未完项。** 依收尾指令不再扩查。1948 年 Bernstein 原篇及 Boas–Schaeffer 原篇未核，未入库。未完成所有历史极值文献、近期后续及勘误的追踪。未逐行验证英文稿的极限证明，也未进行 BibTeX 编译。未下载或收录论文原件。
