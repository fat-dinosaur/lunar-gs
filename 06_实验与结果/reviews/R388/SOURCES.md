# R388　四种成像量不能互换

原始来源核查限于以下列出的部分。项目推导与代码另写，没有从外部取得论文代码。下列文献支持前向或轮廓的背景，未把本次逆解的正确性、优先权或实拍有效性归给这些来源。

1. **射线最大。** [Hahlbohm 等，Efficient Perspective-Correct 3D Gaussian Splatting Using Hybrid Transparency](https://arxiv.org/html/2410.08129v2) 的作者原稿 v2，在式 (10) 前后读到将像素对应的两平面变换到核局部、求视线到核原点距离的构造。对标准各向同性核，该距离决定线上的最大高斯值。本次直接用物方二次式，另限在正半射线，不复现其包围、排序、截断或透明合成策略。本文中的已知归一化和核隔离是额外的反演条件。
2. **体积分。** [Talegaonkar 等，Volumetrically Consistent 3D Gaussian Rasterization](https://arxiv.org/html/2412.03378v1) 的作者原稿 v1 第 4.2 节及前后说明。沿光路的一维高斯除峰值外还有方差，积分决定透射率。用单位方向、物方精度矩阵 $Q$、峰在线内、无限整线为例，积分为 $G_{\max}\sqrt{2\pi/(r^\top Qr)}$。半线还要乘相应尾部概率。该文关于正确排序和不重叠的假设不能替代本次有邻核时的拒绝测试。另读 [CVPR 论文首页](https://openaccess.thecvf.com/content/CVPR2025/papers/Talegaonkar_Volumetrically_Consistent_3D_Gaussian_Rasterization_CVPR_2025_paper.pdf) 的摘要检索摘录，未逐页核对定稿。
3. **单等值面轮廓。** [Cross 与 Zisserman，ICCV 1998，牛津作者条目](https://robots.ox.ac.uk/~vgg/publications/1998/Cross98/) 只核到作者摘要与书目。两视图轮廓给出二次曲面的一参数族。固定亮度等级给切锥，知道所有像素相对于峰值的归一化强度则能利用多级形状，不能把这两种输入当同一实验。没有用摘要主张本案包含峰位、像素强度等附加条件时仍有原论文的歧义。
4. **一阶泼溅。** 取中心处雅可比，保留两眼屏幕协方差与中心。见 [R368](../R368/README.md) 与 [R381](../R381/README.md)。保留这样的边缘分布时，改变隐藏相关不改变该近似的孤核亮度。是否改变沿线最大值是 [PLAN](PLAN.md) 另行登记的问题。
