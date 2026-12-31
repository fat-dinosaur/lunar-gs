# 保序、正则运输和补拍检验分别能证明什么

下文沿用[双眼足迹的记号](GEOMETRY.md)。A 表示核读列明的原文段落，K 表示静态源码，D 表示本次推论。最强的先例来自**平衡高斯运输的闭式解**。如果把条件相关 $\rho$ 选成正数后用条件均值和宽度做局部对应，审稿人完全可以给出同样输出的非椭球算法。

## 1　从椭球到一行匹配的直接归约

固定一条局部极线 $V=v$。两侧横坐标边缘是均值分别为 $pv,qv$、标准差分别为 $s_L,s_R$ 的正态。其物理对象是一个核的支撑分布。

- A　Peyré、Cuturi，[Computational Optimal Transport §2.6，Remark 2.28，式2.34、2.37](https://optimaltransport.github.io/pdf/ComputationalOT.pdf#page=40) 给出一维分位数映射。D　代入两个高斯就是 $w=qv+(s_R/s_L)(u-pv)$。这是保序、无残差的解析对手。它完全匹配两个边缘，对应 $\rho=1$。若强制高斯始终严格正定，应用极薄正核作数值对照，同时保留确定性二维映射作解析对照。
- A　Janati、Muzellec、Peyré、Cuturi，NeurIPS 2020，[Entropic Optimal Transport between Unbalanced Gaussian Measures has a Closed Form，式7、定理1 式13–15](https://proceedings.neurips.cc/paper_files/paper/2020/file/766e428d1e232bbdd58664b41346196c-Paper.pdf#page=4) 和 [v2](https://arxiv.org/abs/2006.02572)。标题含非平衡，**这里用文中的平衡定理**。平方距离加 $2\sigma^2$ 倍相对于独立乘积分布的 KL，正定高斯边缘的最优联合仍为高斯。由定理1 的交叉协方差公式，在一维得到
$$
\rho=\frac{\sqrt{4s_L^2s_R^2+\sigma^4}-\sigma^2}{2s_Ls_R},
\qquad
\sigma^2=s_Ls_R\,\frac{1-\rho^2}{\rho}.
$$
- D　独立核对。在固定边缘的联合高斯族里，相关项的代价为 $-2s_Ls_R\rho-\sigma^2\log(1-\rho^2)$，一阶条件给出同一关系。全耦合最优性来自原定理。每个 $0<\rho<1$ 都能改写成一个局部正则强度。$\rho=0$ 是无限正则极限，负相关不能这样解释。逐核事后反解 $\sigma^2$ 只说明等价，不能把参数回填当作独立预测。若所有核共享一个 $\sigma^2$，新增约束是随足迹尺度变化的固定收缩律。

**可证伪比较 D。** 固定候选、双眼足迹与图像，比较分位数映射、共享 $\sigma^2$、按局部光度选择 $\rho$、同一 $\rho$ 的无椭球条件平面。只用当前两图会使相同光度同时参与选参和打分。先在同一地址报告获选位置、宽度、是否截到边界，再以未用于选择的几何参考评价。把已知 $\rho$ 的逐点等价单元测试与未告知 $\rho$ 的学习对照分开。若改用光度代价、遮挡、截断核、跨行质量约束或多层场，前述高斯平方代价定理不再直接覆盖。

## 2　真正的立体文献限制更强

|核查 A|能否支持本项目|反证 D|
|---|---|---|
|Galeotti、Sarti、Citti，[A framework for stereo vision via optimal transport，2022，式1.1–1.2、命题2.1、定义4.13、命题4.15、定理5.2](https://arxiv.org/pdf/2207.00333#page=10)|平行校正系统按行匹配，平方费用与熵正则已有。命题4.15 处理特定非遮挡简化场景及同质量行分布。定理5.2 讨论迭代近似与正则解，不能替代一般辐亮度场的几何正确性证明。|在一行 $[0,1]$ 上，真实对应取 $T(x)=0.6x+0.4x^2$。令 $L(x)=(1+x)/2$，$R(T(x))=L(x)$。亮度恒定且严格保序，但把各自亮度归一作质量时，推送还要求 $T'$ 恒定，矛盾。仅作光度对应时可解，强加亮度质量守恒反而排除真解。|
|Li 等，[STTR，ICCV 2021，§3.2.3 式8、§3.2.5](https://openaccess.thecvf.com/content/ICCV2021/papers/Li_Revisiting_Stereo_Depth_Estimation_From_a_Sequence-to-Sequence_Perspective_With_Transformers_ICCV_2021_paper.pdf#page=4)|用负注意力分数、Sinkhorn、未匹配槽和软唯一性。以最大概率附近三个像点重新归一来读出原始视差。软唯一性不蕴含保序，也不能自动修正错峰。|让两个像点的交叉配对代价均为 0，直配均为 1。低温双随机运输可偏向交叉，严格保序不允许这一解。另设前景遮挡，比较显式未匹配槽与强制满配，单列未答率。|

对固定双目，建议先在离散峰集合上做带左右跳过代价的保序动态规划，状态表示两眼已消费前缀，允许各自跳过或走合法配对。它检验的是区域级匹配冲突。上节的一维运输只关联**一个椭球内**的两侧坐标。二者不应混为同一层级。薄杆、前后景与强遮挡处可违反保序，须同时保留不加约束的结果。

## 3　主动补拍只能另记

- A+K　Jiang、Lei、Daniilidis，[FisherRF v2 §3.2 式4–8、§3.3](https://arxiv.org/html/2311.17874v2#S3.SS2) 用候选与已观测视图的信息矩阵近似期望增益，以迹上界打分，并采用对角近似。注意 [v1 §3.3](https://arxiv.org/html/2311.17874v1#S3.SS3) 的对应式号为 7–11。作者代码 [b747328 的训练选择入口](https://github.com/JiangWenPL/FisherRF/blob/b74732812b295189f230a192418375f56cec3bd6/active_train.py#L61-L112) 和 [H_reg.py 第39–88行](https://github.com/JiangWenPL/FisherRF/blob/b74732812b295189f230a192418375f56cec3bd6/active/H_reg.py#L39-L88) 累积各视图参数统计量，以加正则倒数加权候选并贪心更新。未验证自定义反向内核，不能把普通图像梯度之和直接当成原文的 $J^\top J$。
- A　Strong 等，[Next Best Sense v1 §III-B 式7–9](https://arxiv.org/html/2410.04680v1#S3.SS2) 已把 Fisher 选择从颜色推广到深度渲染，再合并两类增益，后续还含触觉观测。Wilson 等，[POp-GS，CVPR 2025 §§3.2–3.4 式13–14、表1](https://openaccess.thecvf.com/content/CVPR2025/papers/Wilson_POp-GS_Next_Best_View_in_3D-Gaussian_Splatting_with_P-Optimality_CVPR_2025_paper.pdf#page=4) 已比较估计参数协方差的不同谱汇总及同一原语内块相关。都不能把物理核的轴长平方直接解释成估计参数的误差方差。
- D　若未来只消除双眼未定方向，沿 [R331](../R331/DERIVATION.md) 的 $\Sigma=\Sigma_0+\rho H$，候选第三眼足迹响应为 $J_3 H J_3^\top$。应先在三分量测量误差度量下把这个响应白化，另查可见性、噪声和对应可得性。固定观测代价，与随机、最大基线和通用 Fisher 选眼分别比较。仅改焦距或原光心重复曝光不能补这一投影秩。若第三眼无可测足迹，形式上的非零响应不保证识别。任何实际补拍增益均归主动观测，不能并入固定照片结果。
