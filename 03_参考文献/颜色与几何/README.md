# 固定、释放和消去颜色能否改善几何

2026-12-29 定向审查　[问题与停止准则](../../06_实验与结果/reviews/R240/PLAN.md) · [等价性核对和双目实验建议](../../06_实验与结果/reviews/R240/README.md)

**已有工作直接覆盖颜色消元、限制视角自由度和单个回归系数的复现。** 仍需实证的是，在一对照片初始化的高斯椭球上，能否提前构造两种同维的灰度调整，让指定高差分别跟随全释放解和锁定解，并在有限步渲染中看见这种分离。两端都可能错。

以下十篇均打开可公开查阅的原文全文，定点核对列明的节、公式或附录。同行评议按正式期刊、主会论文集或大会接收记录判断。年份按所引公开版本，表号以链接文本为准。数字为原作者报告，未重跑。每条末句是与 [R238](../../06_实验与结果/reviews/R238/) 的比较。

## 最接近的成像证据

**1　Nam 等，2026 年 12 月 23 日，[VCSplat](https://arxiv.org/html/2612.38456v1)。** [arXiv v1](https://arxiv.org/abs/2612.38456) 预印本，同行评议未核实。§3.1–3.3 式 (1)–(4) 在固定几何和相机下去掉逐高斯颜色裁剪，堆叠多视图的合成权重与球谐基，联合求各核颜色。先验取源像素的常数项及零高阶项。用带岭惩罚的法方程，预条件共轭梯度近似求解，隐式求导训练几何。§4.1、4.4 表 4–5 分开比较直接预测、仅事后求色及训练穿过求解器，默认 16 次迭代。附录 A.2 固定几何换求色方案，较弱惩罚更贴输入，却未给出最好的目标视图。附录 D 指出姿态错投无法单靠改色纠正。**最直接的联合求色先例**。外层在目标视图监督，评价以 PSNR、SSIM、LPIPS 等为主。岭解唯一不能证明无惩罚几何可辨。

**2　Wang 与 Miller，2026，[When 3D Gaussian Splatting Recovers Real Surfaces](https://arxiv.org/html/2608.30054v1)。** [ECCV 2026 接收名单](https://eccv.ecva.net/Conferences/2026/AcceptedPapers)，同行评议，查读 arXiv v1。§4 命题 1 对固定表面逐点投影角向外观。§6–7 定理 7.1 在特定纹理、错位及反射残项条件下比较真面与错面，需上界低于下界。模型取第一交点，省去多核透明混合。§8、表 1、附录 F 另在实际 3DGS 优化中改变最高球谐阶数，最高至 24。合成形状出现图像拟合好却远离表面的失败。十个实景数据集未触发作者的严重失败判据。该判据要求 PSNR 距该对象最佳值不超过 2 dB，同时归一化双向 Chamfer 距离至少为最佳的 5 倍。几何量取对齐后核中心到真表面的双向距离，截至第 99 百分位。**有真实几何对照，也有反方向证据**。连续视角下的条件界不能移植到只有两条视向的混合模型，配准后距离也不能代替原坐标系的高差。

**3　Fang 等，2023，[Reducing Shape-Radiance Ambiguity in Radiance Fields with a Closed-Form Color Estimation Method](https://arxiv.org/pdf/2312.12726#page=4)。** [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b87738474533cab76c7bee4e08443aca-Abstract-Conference.html)，同行评议。§4.1–4.2 从密度场和有位姿的照片估计逐点球谐颜色，处理可见性及采样方向不均，式 (11) 将另一次渲染的光度误差作为附加约束。§5.3 表 2 中 DVGO 在 NeRF Synthetic 上的深度 PSNR 从 25.46 升至 26.36 dB，另加畸变损失为 26.68 dB。DTU、LLFF 同表没有这列深度真值成绩。§6 指出强反光恢复与偏差校正的局限。**可从影像反求颜色来约束几何已有深度实验**。逐点估计加损失与消去所有重叠核的线性系数有区别。

**4　Kerbl 等，2023，[3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_low.pdf#page=8)。** ACM TOG 42(4)，同行评议。§5 式 (7) 联合优化位置、协方差、不透明度和球谐颜色，使用 L1 与 D-SSIM，并调整核密度。§7.1 为缓解角度覆盖不足，先优化零阶，每 1,000 步再加入一带，直至四带。表 3 的球谐消融比较 PSNR。**零阶仍有可训练颜色**。标准流程、只学灰度和完全锁色应分列。R238 的精确平方损失解不能充当原算法训练结果。

**5　Xiong 等，2026，[Intrinsic Geometry-Appearance Consistency Optimization for Sparse-View Gaussian Splatting](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiong_Intrinsic_Geometry-Appearance_Consistency_Optimization_for_Sparse-View_Gaussian_Splatting_CVPR_2026_paper.pdf#page=3)。** CVPR 2026 主会接收版，同行评议。§3.1、图 3 明说调色和不透明度可掩盖位置错误。§3.2–3.4 先加多视特征一致性和深度平滑，再通过循环检查筛可靠深度，给虚拟视角加外观监督。§4.4–4.5、表 4 主要比较新视图与组件消融，强视角相关反射会让虚拟视角监督出错。**延迟增加监督项与冻结参数是两种操作**。不能把这项结果归为只变颜色自由度的几何收益。

## 消去外观和保留指定读数的先例

**6　Matthews 与 Baker，[Active Appearance Models Revisited](https://publications.ri.cmu.edu/storage/publications/pub_files/pub4/matthews_iain_2004_2/matthews_iain_2004_2.pdf#page=26)。** [2003 技术报告](https://publications.ri.cmu.edu/active-appearance-models-revisited)另有记录，查读 [2004 IJCV 期刊版对应作者稿](https://publications.ri.cmu.edu/active-appearance-models-revisited-2)，期刊同行评议。§4.1.5 式 (37)–(41) 把形状配准的图像误差分解到外观空间及其正交补，在补空间更新形状，按需再恢复外观。**直接覆盖图像拟合中消去整组线性外观再估几何的思路**。原模型在基准网格上定义外观，对高斯跨步变化的遮挡、投影权重没有相同保证。

**7　O’Leary 与 Rust，[Variable Projection for Nonlinear Least Squares Problems](https://www.cs.umd.edu/~oleary/software/varpro.pdf#page=4)。** 2012 在线公开，2013 [Computational Optimization and Applications 54，579–593](https://doi.org/10.1007/s10589-012-9492-9)，同行评议，查读作者稿。§1–2 式 (5)–(7) 与步骤 1a–1c，在每个需要的非线性参数处重解加权线性子问题，并处理约化残差的导数。该文将经典算法追溯到 Golub 与 Pereyra 1973，此处未以 1973 原文作逐式依据。**固定线性窗内的投影只是一个层次**。几何变化时投影矩阵也可能变化，单次消元与完整可分离非线性求解须分别评估。

**8　Rosenbaum 与 Rubin，1983，[The Central Role of the Propensity Score in Observational Studies for Causal Effects](https://www.math.mcgill.ca/dstephens/SISCR2017/Articles/Rosenbaum-Rubin-Bka83.pdf#page=13)。** Biometrika 70(1)，同行评议。§3.4，页 53–54，在协方差调整和判别分析使用同一样本协方差矩阵时，多协变量调整可由一个样本线性判别分数替代。其余正交分量在两组均值相同。**同时给出复现全调整和不影响组差的方向分解**。这里只借用有限样本回归恒等式，没有把因果解释带入成像。

**9　Guo 与 Dawid，2010，[Sufficient Covariates and Linear Propensity Analysis](https://proceedings.mlr.press/v9/guo10a/guo10a.pdf#page=5)。** [AISTATS 2010，PMLR 9](https://proceedings.mlr.press/v9/guo10a.html)，同行评议。§4.1 定理 4 与推论 1 将上述结论明确写成二元处理变量的总体与样本回归系数不变。判别向量由组均值差和组内协方差决定，构造不依赖响应。**这正是重要的“固定方向，对任意观测成立”**。原文的二元设计限制和 R238 连续导数之间的代数联系见[审查说明](../../06_实验与结果/reviews/R240/README.md)。

**10　Cinelli 与 Hazlett，2020，[Making Sense of Sensitivity](https://carloscinelli.com/files/Cinelli%20and%20Hazlett%20-%20Making%20Sense%20of%20Sensitivity.pdf#page=16)。** [JRSS Series B 82(1)](https://doi.org/10.1111/rssb.12348)，同行评议，查读作者稿。§4.5 式 (23)–(24) 用多项遗漏变量的拟合贡献 $Z\hat\gamma$ 代替整组，保留目标回归系数与全拟合。**这个组合通常依赖响应**。在同一幅照片上得到一个复现方向，需要再区分它属于这里的事后压缩，还是第 8–9 项的预先构造。后者只要求保留目标读数。

## 范围和漏检

按[检索计划](../../06_实验与结果/reviews/R240/PLAN.md)用英文组合检索 shape–radiance ambiguity、Gaussian splatting + fixed colors / least squares / spherical harmonics、variable projection、project-out appearance、omitted variable bias、linear discriminant + covariance adjustment，并沿第 9 项追到第 8 项。原文与出版页未见所引版本撤回提示，未做全数据库更正、撤稿与各版差异审计。预印本版本可能变化。

检索没有穷尽摄影测量的辐射平差、回归中最小充分调整、矩阵数值域与投影极值等术语，也可能遗漏刚公开、未索引或非英文的先例。十篇中没有查到用同一高斯双目窗口、同一指定高差，联报最小复现维数、最大保锁定空间和固定残差收益下双向极值的完整实验。**这句话限定阅读范围，不能据此主张理论或算法优先权。**
