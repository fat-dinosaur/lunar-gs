# 文献与主张边界

截至 2026-12-31 UTC。先锁定[独立推导](FIRST.md)，后按问题查找图形合成、归一深度、区间权重的比值、条件概率及不精确马尔可夫模型、线性分式规划。只引用直接核对的范围。未见足以判定首创的证据。

## 最接近的数学问题

- **区间归一加权平均。** [Liu 与 Mendel，2008，`III.A，式 (8)–(12) 后](https://sipi.usc.edu/~mendel/publications/LiuMendelTFS2-08FWA.pdf)（作者原文，已核推导段）。自变量是各自独立的权重。对一个权重的导数符号由其样本值减当前加权均值决定。排序后的最优权重存在单切换结构。该文承接 [Karnik 与 Mendel，2001](https://sipi.usc.edu/~mendel/publications/Karnik%26Mendel%20IS%202001.pdf) 的广义质心工作（原文，已核定理 2.1 与区间情形部分）。这是本题最应排除的“已知答案直接套用”。本题独立的是进入透射链之前的 $a_i$，第 $i$ 个有效权 $w_i$ 会受所有更近的 $a_j$ 改变。把各 $w_i$ 放入独立盒可能只给松界。甚至 $z_i>D$ 时提高 $a_i$ 仍可能降低 $D$，见[反例一](opponent/PROOF.md)。本题单切换的充分理由是固定总覆盖后的前缀质量同时极化，或由反向递推的增益符号只变一次得到。
- **线性分式规划。** [Charnes 与 Cooper，1962，Programming with linear fractional functionals](https://onlinelibrary.wiley.com/doi/10.1002/nav.3800090303)（出版者书目信息，未核全文）。本题按首命中量换元后落入这类模型。具体变换在下文自证，不借书目声称其已给出本题的最快算法。
- **比值改写为阈值判断。** [Dinkelbach，1967，On Nonlinear Fractional Programming](https://pubsonline.informs.org/doi/10.1287/mnsc.13.7.492)（出版者摘要已核，未核正文）。该文将分式问题与参数规划相联系。反方的 $N-sB$ 证明有这种结构，不能称这一步为新意。这里无需迭代试根，零覆盖还要单列。
- **不确定转移概率与首次命中。** [de Cooman、Hermans 与 Quaeghebeur，Imprecise Markov chains and their limit behaviour，定理 3.1](https://arxiv.org/pdf/0801.0980)（原稿，核对算子递推及式 (21)–(22)）。[Krak、T’Joens 与 De Bock，2019，Hitting Times and Probabilities for Imprecise Markov Chains](https://proceedings.mlr.press/v103/krak19a.html)（PMLR 原摘要已核）。前者给出反向合成上期望的结构，后者研究命中概率与时间。此处有单次遍历、中心深度可重排、未命中被归一掉、成功位置给非均匀回报等特殊条件。不能把未条件化的平均时间等同于这里的归一深度。

**线性分式对照，自含推导。** 对固定次序，令 $w_i$ 为第 $i$ 个首命中量，$p=\sum_iw_i$。约束为
$$
 l_i(1-\textstyle\sum_{j<i}w_j)\le w_i\le
 u_i(1-\textstyle\sum_{j<i}w_j).
$$
当余量正时按 $a_i=w_i/(1-\sum_{j<i}w_j)$ 唯一回代，为零时其后权重全零，任取合法剩余不透明度。加 $p$ 的上下界仍为多面体。有答时置 $t=1/p$、$y=w/p$，则 $\sum y_i=1$，目标为 $z^\top y$。把约束乘 $t$，将 1 换为 $t$、$w$ 换为 $y$ 即得线性问题。见[独立顶点枚举](checks.py)。这说明多项式可解本身不是足够的新颖性主张。

## 渲染与实现

- [Porter 与 Duff，1984，Compositing Digital Images，第 2–3 页](https://www.keithp.com/~keithp/porterduff/p253-porter.pdf)（论文 PDF，已核合成算子段）给出带透明度的前后层合成语义。[Kerbl 等，2023，3D Gaussian Splatting，第 3 节式 (3)、第 6 节及附录数值稳定性段](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_low.pdf)（原文，已核相关段落）描述排序后的高斯合成与阈值。这里给的是题定轴深统计，并非对所有渲染器的统一定义。
- [gsplat 官方栅格化文档，Gaussian Depth Modes](https://docs.gsplat.studio/main/apis/rasterization.html)（已核在线文档）区分未归一深度、“ED”按总贡献归一后的投影深度和沿射线命中距离。公式相近不表示其覆盖判断、排序与本地 CPU 实现相同。
- [GraphDeco 原始光栅器 forward.cu，renderCUDA 的合成循环](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/cuda_rasterizer/forward.cu#L311-L327)（核对在线主分支原始源码，行号可能变化），先试算下一透射率，过线则跳过当前核并停止。`0.99` 封顶、`1/255` 以下剔除及 `0.0001` 停止线的顺序决定了[提前终止界](APPLICATION.md)。未运行或复制该外部实现。
- [Radl 等，2024，StopThePop](https://r4dl.github.io/StopThePop/static/paper/StopThePop.pdf)（原文，核对摘要及排序策略部分）讨论单一视空间深度及细化排序。若排序键与报告的 $z$ 不同，“成功深度最小”表示不再自动成立。
- 本仓优先核实 [R370 代码](../../../05_算法代码/ellipsoid_gs/recenter76.py) 的 `project`、`transport`、`views` 和冲突撤回循环。另对照 [ray.py](../../../05_算法代码/ellipsoid_gs/ray.py) 的稀疏足迹与训练辅助读数，两者并不相同。未读取外部训练输入或实拍原件。

**归属。** 现有方法足以解释归一合成、分式阈值化、一次切换的邻近问题及反向决策结构。本次保留为候选的是条件首命中模型的可实现切分端点、覆盖窗口、双像素共享扰动和撤回动作的局部可算界。检索不是系统综述，没有把未检得相同陈述当成首创性证据。
