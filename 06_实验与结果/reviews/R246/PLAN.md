# R246　保真代价与共享平面的查新计划

2026-12-29，起点 cc6f185c。登记前已知分工描述、[R239 摘要](../R239/README.md)所列先例与 R244 审稿预案，知道 R244 正在写的几何倍率猜想和等距直线候选；未读其证明。下列检索与数学复核先登记后执行。本项是定向的内部文献与理论复核，不是盲审或系统综述。

1. 先读 R239 的保真约束和 R244 成稿，锁定信息、动作、真值、约束和最坏化的顺序。分别用原文可定位的定理、公式和算例对照。解释含有参考平面、真值是否共面、动作是否限于可行集、是否逐点或整体比较、是否对不同输入共用固定线性规则等区别。
2. 英文检索顺序。先查 optimal recovery、set-membership estimation、conditional radius、baseline safety、safe improvement、minimax regret 和 side constraints。再查 restricted Chebyshev center、simultaneous approximation、constrained uniform approximation、interval data、subspace projection、Hoffman constants、minimal support dependencies、interpolation norm、condition numbers 与 sharp bounds。再查 stereo disparity plane、inverse depth、multiview triangulation 和 bounded errors。沿最接近工作的参考文献或引用方向追查更直接的结论。遇到仅摘要、书目或不能打开的原件单列，优先作者或期刊全文；记录版本、位置、链接、适用范围和重要更正线索。
3. 固定三级对应标准。若代入变量即得同一量词下的公式或 sharp constant，明确给出已有依据。若须另证桥接引理、最坏构造或成像可实现性，写出剩余推理。若只有相似用词，尝试给出反例并指出失配的前提。精确常数的上界和达到分开核对；优先在小维度实数线性成像和稳健估计例上反证，区分给定设计与设计类。必要时独立写有理数核查，不运行原作者程序。
4. 主判据是清楚列出哪些论点应降为标准事实、哪些可作为应用推论、哪些尚需另证。任何未命中都不能证明首创。保留失败检索和未核实项。无实拍、无保留样本、无模型训练、无外部模型、无统计抽样。若有数值仅作确定性理论核算，以原文指定单位为准，注明无量纲倍率。PowerShell 7，按需 conda py312 单线程 CPU。

交付本目录的审稿意见和 03_参考文献/保真与共享几何/ 的原文对照，提交前检查相对链接、暂存范围及 git diff --check。R244 以实际核读版本标记，跨工作树未合入的稿件不建悬空链接。
