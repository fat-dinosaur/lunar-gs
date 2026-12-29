# R256 定向检索记录

2026-12-29 · [已核原文及结论边界](README.md) · [预登记](../../06_实验与结果/reviews/R256/PLAN.md)

目标是找能覆盖 R252 的已知等价定理。使用公开网页、作者稿、期刊及 arXiv，按引用追到其他语言文献。下表保留代表检索式或其关键词组合，便于改写重查。没有把网页排序、转述次数当作证据，也没有将未能阅读的结果记为排除。未执行引文数据库全量普查。

| 检索入口 | 追溯或排除过程 |
|---|---|
| Jung constant · hyperplanes · polyhedral · linear programming · finite dimensional · Bohnenblust · Chebyshev radius | 从 Amir 1985 [原文第 1 页](https://msp.org/pjm/1985/118-1/pjm-v118-n1-p01-s.pdf#page=2) 辨认两倍归一化。该文命题 1.1 要求紧空间非极端不连通，有限离散集合不满足。再查 Grünbaum 原刊与 Alimov–Tsar’kov 综述，追 Hadamard、极值集合、相对常数。 |
| О константе Юнга · Дольников · матрица Адамара · Относительная константа Юнга пространства · Бердышев | 按综述文献 [36] 与 [57] 追至 MathNet 的 timm469 和 mzm5015。俄文原作可核。另核 Li v2 前两页，四角平台无需援用其新维数结果。 |
| expansion constant · hyperconvex · variable radii · ball intersection · conditional Chebyshev center · relative Jung constant | 区分容许每球半径不同、中心限于原凸集、中心限于整个子空间和逐坐标限额。Grünbaum 原件定义 1 的半径运算符在文字提取中不可靠，本文仅用其“两两相交”的文字定义、定义 2 与定理 1。 |
| restricted range · simultaneous approximation · interpolation · discrete Chebyshev approximation with linear constraints · 最优恢复 · 受限一致逼近 | 重查 R246 的 Watson、Brannigan、Rockafellar、Casini 等。补查 Foucart–Powers，Ettehad–Foucart。直接复核 Casini 作者稿第 4 页定理 1 和式 (20)，固定集合和全局辨识有别。 |
| affine interpolation · Lebesgue constant · barycentric · square grid · lattice triangle · simplex volume · maximal determinant · circuit imbalance | 查到 Nevskii 的插值行和与 Ekbatani 等的最大单系数公式。分别代回完整矩形和五点组，确认两种参数不足以直接替代保护证明。 |
| non-worsening · safe regression · robust baseline regret · robust satisficing · forecast reconciliation · squared error · individual series | 追至 Monash 的线性一致预测工作。该文明确指出平方和下降不能保护每条序列。R246 已讨论的单点风险、半监督回归及安全策略不重复作为新命中。 |
| no-harm · do no harm · minimax Pareto · group fairness · maximin relative improvement · harm budget | 分别核查 Pareto 前沿、相对收益与最坏期望损害。向量风险、分母消失以及确定性两点例见[原文对照](README.md)。 |
| corrigendum · erratum · correction · исправление 与相关题名、作者组合 | 定向查了 Grünbaum、Dol’nikov、Berdyshev、Rockafellar、Casini 等。已见记录中未发现影响本次用式的更正。没有完成所有语言、所有版本或逐刊撤稿核查。 |

## 读取限制

- [Bohnenblust 1938](https://www.jstor.org/stable/1968786) 页面无可核正文，仅书目。[Watson](https://epubs.siam.org/doi/10.1137/0711056) 和 [Brannigan](https://epubs.siam.org/doi/10.1137/0722001) 仅核出版方摘要。[Achieving Fairness Without Harm via Selective Demographic Experts](https://pmc.ncbi.nlm.nih.gov/articles/PMC13056391/) 打开时要求浏览器核验，不用作排除证据。
- Casini 的同一 PDF 直接复访一度失败。改从公开检索的页内结果读取定理陈述，未复核附录的完整证明。俄文扫描件部分数学符号识别不清，以原刊条目、可辨正文及综述交叉核对。数学见证另用有理数检查。MathNet 的直达 PDF 路径若失效，可经所列稳定入口点全文。
- 限已列原文的相关章节。没有核到完整的通用受保护斜段、整点格网正小预算紧性或同一五点反例的同题陈述。这个结论只说明定向检索的范围。不同单位球嵌入、俄德文老论文、未开放的早期限幅逼近及其他名称下仍可能有等价或更强结果。
