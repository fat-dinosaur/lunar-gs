# PC01　文献定位和对照边界

本专题要用几景有限面积探测器的读数，为预先给定的高程改动求保守的误差变化界。角度权重、成像积分、共同几何各有已知背景，创新候选限于三者联用时的可验证不等式和可分离实例。检索词含 orthographic stereo、projected area、radiance consistency、multiframe stereo、camera blending、light field ambiguity、finite PSF。仅做针对性查重，不主张文献首创。

## 原始工作

- Kutulakos 和 Seitz 的 [A Theory of Shape by Space Carving](https://www.cs.toronto.edu/~kyros/pubs/00.ijcv.carve.pdf) 讨论多景照片一致性、可见性和逐步排除，已直接核对论文。这里排除的对象是某个查询点的一个整段高度，集合中的每个候选地形都可有自己的共同二维纹理。
- Baker、Sim 和 Kanade 的 [A Fundamental Theorem of Stereo?](https://publications.ri.cmu.edu/storage/publications/pub_files/pub2/baker_simon_2001_5/baker_simon_2001_5.pdf) 研究完整光场下的唯一性与歧义，已直接核对技术报告摘要。有限景、有限积分约束不能沿用完整光场的充分性。
- [Plenoptic Sampling](https://graphics.cs.cmu.edu/projects/plenoptic-sampling/ps_projectpage.htm) 从采样和频谱角度分析光场重建。[Unstructured Lumigraph Rendering](https://www.cs.princeton.edu/courses/archive/spring01/cs598b/papers/buehler01.pdf) 探讨视角、采样与视域相关的相机混合权重。两者依据原项目页和原文检索片段，直连全文未核验。此处以非负权抵消真实面积变化中的同一坡度，不拟合中间视图，不假定纹理带限。
- [Variational Multiframe Stereo in the Presence of Specular Reflections](https://repository.gatech.edu/server/api/core/bitstreams/6a4a06ca-d989-4f74-bdbf-01b607e00d28/content) 讨论多景表面与视角相关外观，只核对了原文检索片段。PC01 使用同一辐亮度或已单独标定的偏差界，不能自动消除镜面、阴影或跨期变化。

## 预先独立提出及随后核对的区别

从 [AB02](../blur_certificate/README.md) 出发，独立选择了二维倾斜投影的面积比作为待保留量。核对了指定提交的公开源码和说明，以下仅比较假设与判据，未在其他组输入上试跑。

| 方法与固定提交 | 已有长处 | PC01 聚焦的边界 |
|---|---|---|
| cc3988f，strip_certificate | 同一行向的箱积分，用横向混合处理任意可测行，指定放宽模型有精确性 | 不共线的斜视使两个地表方向都进入面积，有限二维光学核还会跨行 |
| 64beeb0，certified_patch | 双景箱之间的投影比、重叠与多尺度筛查，能控制预定更新方向上的步长 | 两个方向的未知坡度必须在多个来源读数之间保持一致，改变排除的高度集合属于可检验的额外信息 |

PC01 不重复排序求解和截步。目标是找出一组读数，任少一景便有直接的零高地面见证，全体联合却能排除整段低高度。另测仅两个斜视下同一坡度控制面积比的效果。这里的对照是数学松弛或直接不可识别性，不把前述代码的适用范围外情形记为其失败。
