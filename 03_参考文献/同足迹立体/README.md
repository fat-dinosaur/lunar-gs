# 斜面立体匹配时，两眼比较的是同一片地面吗？

2026-12-29 核查。相同大小的像素落在斜面上，一眼可能覆盖窄条，另一眼覆盖宽条。即使中心完全对齐，两眼对细纹理的平均仍会不同。

**判断。** 按候选视差补模糊、交叉卷积、按频率校正噪声、求最小公共椭圆、用射线约束高斯中心都有直接先例。本次未核到把**候选斜面引起的前缩、两侧已知点扩散函数（PSF）拉回、共同椭圆与立体几何纠偏**全部放在一起的原文。只能把这个组合列为待检验问题，不能据此宣称首创。

## 哪些步骤已有直接先例

以下均核到所链原文的相关段落或公式，不代表通读或复现实验。软件和仅摘要的线索另标。

| 先例与定位 | 足以说明什么 | 复用时要保留的区别 |
|---|---|---|
| [Li 等，Dual-focus stereo imaging，JEI 2010](https://fengl.org/wp-content/uploads/2014/07/jei043009.pdf)，§4.2 式 (8)–(9)。[Chen 等，ICCV 2015](https://www.cv-foundation.org/openaccess/content_iccv_2015/papers/Chen_Blur-Aware_Disparity_Estimation_ICCV_2015_paper.pdf)，式 (3)–(4)、(16) | **直接双目先例。** Li 由候选视差求两侧离焦宽度，给较清晰一侧加标准差为 $\sqrt{\lvert b_p^2-b_q^2\rvert}$ 的高斯，再计匹配代价。Chen 让相对模糊进入逐视差代价体。 | 两者处理标量离焦。Chen 实现用圆盘直径，方差差类比为近似。若两侧各有一个方向更清晰，单侧补偿就不够。 |
| [Rodríguez、Delon、Morel，IPOL 2018](https://www.ipol.im/pub/art/2018/225/article_lr.pdf)，§2.4 定义 12、算法 3，§2.5 | **直接前缩算子。** 模拟倾斜时先转向，沿压缩方向补 $\sigma=0.8\sqrt{t^2-1}$ 像素的高斯，再按 $t$ 降采样。单轴前缩时正好给出方差差规则。 | 目标是模拟视图后做特征匹配。0.8 来自其实现，本项目须独立标定。 |
| [Förstner，Sym-LSM，波恩大学摄影测量报告 2020](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/foerstner2020report-sym-lsm.pdf)，§2.1–2.2 式 (18)–(20)。[Bradley 等，ICCV 2013](https://www.cv-foundation.org/openaccess/content_iccv_2013/papers/Bradley_Local_Signal_Equalization_2013_ICCV_paper.pdf)，式 (5)、图 5 | 前者在中间域估计共同灰度，双侧仿射和辐射变换，考虑插值误差。后者逐候选对应检查局部频率，同步改换金字塔层级。 | 双侧重采样和选尺度都能改善匹配，须与基于传感器 PSF 的补偿分开比较。 |
| [Portz 等，CVPR 2012](https://pages.cs.wisc.edu/~lizhang/projects/blurflow/portz-cvpr2012.pdf)，式 (10)–(11)。[Tang 等，CVPR 2017](https://www.dgp.toronto.edu/WildDFD/files/paper.pdf)，§3 命题 1、式 (2)–(4)、图 3 | 前者给每幅图卷对方运动核，并说明空间变核一般不交换。后者联合估计离焦深度与光流，将交叉核按频率归一，避免特定候选因滤掉噪声获利。 | Tang 的命题假设正对相机的局部平面、二维平移、接近 1 的亮度倍率。换成仿射重采样后要重算噪声。 |
| [Zackay、Ofek、Gal-Yam，2016](https://arxiv.org/pdf/1601.02655)，式 (3)、(13)。[radio-beam 源码](https://radio-beam.readthedocs.io/en/latest/_modules/radio_beam/commonbeam.html) | 天文差分分别给出交叉过滤与按两图噪声功率归一。射电软件的 **find_commonbeam_between** 一般分支先将一个波束圆化，在变换域补另一椭圆短轴，再逆变换，与下文最小面积法同构。 | 前者处理已配准图，后者为双波束软件实现，含数值容差，未运行。检验目标核能否由输入卷积得到，和反卷积恢复清晰图是两件事。 |

**仅摘要。** [Deschênes 与 Ziou，CVPR 2003](https://mlanthology.org/cvpr/2003/deschenes2003cvpr-homotopy/) 已联合估计离焦与仿射变换。摘要不足以判断是否用了共同协方差。查找覆盖前缩、离焦立体、光流、摄影测量、共同波束与面元抗混叠，未作穷尽检索或逐篇勘误核查。

## 统一记号下的算子核对

以下为本次推演。设候选平面给出可逆局部映射 $x_R=Jx_L+t$。右图拉回左域后，两侧归一化高斯 PSF 的协方差为 $A=\Sigma_L,\ B=J^{-1}\Sigma_R J^{-\top}$，单位均为左图像素平方。真平面上若局部纹理相同、无遮挡、核恒定、连续无混叠，则左右图分别为 $G_A*f$ 和 $G_B*f$。将两侧再卷 $G_{C-A},G_{C-B}$ 即可比较同一足迹，条件是 $C\succeq A,B$。零特征值方向无需平滑。

- **交叉卷积**取 $C=A+B$。即使两核相同也会额外模糊。非高斯固定核也能互卷，但只匹配二阶矩不能保证完整 PSF 一致。
- **最小面积**假设 $A,B$ 正定，令 $A^{-1/2}BA^{-1/2}=U\operatorname{diag}(\lambda_i)U^\top$。取 $C=A^{1/2}U\operatorname{diag}(\max(1,\lambda_i))U^\top A^{1/2}$。在白化域，任一可行矩阵的有序特征值分别不小于单位阵和白化后 $B$ 的对应值，因此行列式不小于该解。固定马氏半径的椭圆面积正比于 $\sqrt{\det C}$。
- **最小迹**取 $C=A+(B-A)_+$，正部将负特征值截为零。在 $B-A$ 的特征基下，$C-A$ 的对角元逐项至少为对应特征值与零的较大者，此解达到迹下界。迹依赖坐标度量，换左右眼需检查。两种最优在可同时正交对角化时一致，一般不能把任一称为偏序下的最小上界。

**单轴校验。** 两眼均为 $\sigma^2 I$，$J=\operatorname{diag}(1/t,1)$，$t>1$。左图只沿第一轴补标准差 $\sigma\sqrt{t^2-1}$，右图不补，与上表倾斜模拟公式相符。若 $J=I$ 则无需补偿。

**检验不同候选是否公平。** 固定一个候选，在共同网格上假设平稳、周期边界、两眼噪声独立。每频点记观测为 $L,R$，传递函数为 $a,b$，噪声功率为 $v_L,v_R>0$。用配方法消去自由潜在灰度 $f$ 得

$$
\min_f\left(\frac{|L-af|^2}{v_L}+\frac{|R-bf|^2}{v_R}\right)
=\frac{|bL-aR|^2}{|b|^2v_L+|a|^2v_R}.
$$

当 $a,b$ 和共同传递函数 $c$ 均非零，补核 $c/a,c/b$ 的差值除以对应噪声标准差后，模平方恰为右式。**理想白化后不同共同核可给出相同分数。** 这只说明逐频消元等价，未证明跨候选似然相同。裁窗、插值相关性、采样混叠、频率截断、遮挡和纹理正则都可能破坏等价。直接比较未校正的平方残差可能奖励更强平滑。

## 换成沿射线的高斯面元，还需要证明什么

1. **投影和传感器响应。** [Zwicker 等，Surface Splatting，2001](https://cgl.ethz.ch/Downloads/Publications/Papers/2001/Zwi01a/Zwi01a.pdf) 式 (5)–(8) 已给出局部仿射投影、屏幕低通和源域等价式。令 $V$ 是面元切平面协方差，$P_i$ 是切面到第 $i$ 眼的导数，则屏幕核为 $P_i V P_i^\top+\Sigma_i$。原文式 (6) 用单位低通，替换成标定 PSF 属于这里的建模选择。还须约定高斯质量、峰值及重叠归一方式。
2. **渲染边界。** [3DGS](https://arxiv.org/pdf/2308.04079) 式 (5) 是局部投影协方差。[2DGS](https://surfsplatting.github.io/assets/paper/paper.pdf) 式 (9)–(12) 求射线与面元交点，式 (11) 取两项响应的最大值，和协方差取大不同。[Younes 与 Boukhayma，Anti-Aliased 2D Gaussian Splatting，v1](https://arxiv.org/html/2506.11252v1) §3.3 式 (14)–(17) 已将屏幕核拉回面元并校正幅值。其雅可比方向为屏幕到局部面元。上述操作描述一眼如何成像，尚需定义双眼如何共享潜在纹理。
3. **射线自由度。** [PAGaS，CVPRW 2026](https://openaccess.thecvf.com/content/CVPR2026W/3DMV/papers/Recasens_PAGaS_Pixel-Aligned_1DoF_Gaussian_Splatting_for_Depth_Refinement_CVPRW_2026_paper.pdf) 图 2、§3.2–3.4、式 (3)–(4) 已沿像素射线仅优化深度，球形高斯尺度随深度变化，颜色锁定到目标像素，不透明度为 1，并处理遮挡。将球改为斜面椭圆和将锁色改为两眼共同拟合必须拆开验证。

**建议对照，尚未运行。** 固定候选平面、有效区域、支持范围、曝光模型和初值，先比较对称仿射匹配、标量补偿、完整矩阵补偿及白化交叉残差。再在相同投影和遮挡规则下交叉比较球形与面元、锁色与共享灰度，另加同参数量的非高斯网格纹理拟合。用已对齐平面检查保真，用错误初值检查纠偏，分开报告几何误差和有效覆盖。若收益可由插值、平滑或自由灰度解释，不能归给高斯形状。
