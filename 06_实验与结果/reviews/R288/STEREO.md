# R288　四张图能直接复用的立体方法

下文 A 指查到原文并核了所列段落、式或表，A− 指正文可读而有版本或公式显示限制，B 只用摘要或首面。评价中的归约、反例与实验建议是本次判断。文献实读范围限于所列位置。可配合[手算例](BEFORE.md)和[CPU 对照](CPU.md)核验。

## 一、最直接的撞车点

**逐眼做两灯比值，再用标准双目匹配，已有同输入方法。**

- Wolff、Angelopoulou，[JOSA A 1994，11，3069–3078](https://doi.org/10.1364/JOSAA.11.003069)（刊页摘要 B）。另读到题名略异的[两位作者文稿](https://citeseerx.ist.psu.edu/document?doi=84541fc3b9a7aefd4f6b4c12c38c656c25443e43&repid=rep1&type=pdf)（A−）。文稿 §3.1 式 (5) 利用入射与观察因子可分，§§3.2–3.3 利用等比线与核线的相交、比值匹配和插值。§4 在光滑物体上还用交叉偏振抑制镜面分量。两机、换光源、每眼两次曝光已出现。光源方向不必精确给出，仍需比值有足够空间变化，沿核线不单调时会多解。文稿编号不外推到期刊。
- Martínez González、Castelán，[*Incorporating Angular Ratio Images into Two-Frame Stereo Algorithms*，2012，53–69](https://www.scielo.org.mx/pdf/cys/v16n1/v16n1a6.pdf#page=4)（A）。§§2–2.1 页 56–60，式 (4)–(7) 与 (9) 后两段，逐眼取第二次与第一次照明亮度之比的反正切，以 $\pi/2$ 为满量程编码，SAD、9×9 均值窗、WTA 选视差。图 4 为双目台架与可移动照明，§3 还比较多种立体后端。本次 angle_wta 对有效正数复现其算法骨架。零值、饱和、量化和视差界按本项目另定。单把比值改写为角坐标或换成 SGBM，难以主张新的光度约束。
- Wu 等，[TVCG 2011](https://doi.org/10.1109/TVCG.2010.224)，[正文 §§4.1–4.3，页 1084–1085，式 (3)–(4)](https://www.researchgate.net/publication/51207164_Fusing_Multiview_and_Photometric_Stereo_for_3D_Reconstruction_under_Uncalibrated_Illumination)（A）。把不同照明下的辐亮度排成向量，追加常数 $c$，计算余弦，再对邻域求和。作者在至少九种照明时才建议 1×1，灯少时扩大支持。取两灯和 $c=0$，单像素余弦恰与最小角差同序。追加非零常数重新利用幅度，先取角差再求和与先取余弦再求和也可能反序。不能把纯角图当成该文默认方案。

**全标签联合也有直接先例。** Davis、Nehab、Ramamoorthi、Rusinkiewicz，[TPAMI 2005](https://doi.org/10.1109/TPAMI.2005.37)，[原文 §2 式 (2)、§3 Stereo 与图 5](https://vision.ucsd.edu/sites/default/files/publications/pdfs/Spacetime%20Stereo%20-%20A%20Unifying%20Framework%20for%20Depth%20from%20Triangulation%202.pdf)（A）。静态双目，手电光影随时间改变，用空间和时间联合的长方体 SSD 做局部匹配。把时间长度置为 2，左右帧按灯号配对，就得到本题同一视差上两灯误差相加的平方损失版本。论文没有使用本项目的路径正则。图 5 的参照来自其他视觉上好的结果，且随机打乱长序列降低相邻帧相关性。不能从该图推出两灯就能舍去空间窗。

**秩论证容易误用。** Wang、Yang、Davis，[TPAMI 2007](https://doi.org/10.1109/TPAMI.2007.1171)，[2006-12-05 文稿 §3.1 式 (9)–(10) 与结论](https://citeseerx.ist.psu.edu/document?doi=3c029c5a176341aedc916294477cbe5343ce3c87&repid=rep1&type=pdf)（A−）。固定光源位置，改变各源输出。光传输矩阵分解给出秩至多等于固定源数 $M$。要排除一般满秩，$M$ 应严格小于相机数和变化次数。两眼两照、两个不同位置时 $M=2$，对任何 2×2 数据都成立。把同一只灯搬到两个位置也不能按一个固定源处理。要用行列式检验，须另证同点比例关系，如可分反射、静态可见性和正确增益。

## 二、合成、后选、代价融合须分开比较

| 已有决策和原文 | 本次可借 | 不能据此断定 |
|---|---|---|
| Feris 等，[TPAMI 2008](https://doi.org/10.1109/TPAMI.2007.1136)，[页 149 §2.1、§3 图 2c、页 152 §5.1 图 8、页 153 §6.1.1](https://sites.cs.ucsb.edu/~mturk/pubs/PAMI2008.pdf#page=3)（A）。多闪光最大图近似去影，构造比图定位深度边缘，双机共享闪光并处理半遮挡。 | max 必须列入。阴影提示深度边缘，可用来约束跨边界聚合。 | 分别最大化不会保留灯号。论文完整算法不能缩写成对最大图直接跑一次双目。 |
| Hrabar、Corke、Bosse，[ICRA 2009](https://doi.org/10.1109/ROBOT.2009.5152819)，[页 433 §V-B、C，图 4](https://www.researchgate.net/publication/221069476_High_dynamic_range_stereo_vision_for_outdoor_mobile_robotics)（A）。多曝光静态对比按每像素最高 SVS 相关置信度选该帧视差，置信度与局部纹理有关。 | 单灯估计保留后选。texture 是公开替代，post 额外用两灯评分。 | 曝光改变与阴影移动不同。有效点数和置信度不足以证实高度更准。 |
| Lee、Chang、Heo，[Electronics Letters 2017，Proposed method，式 (5)–(13) 周围段落](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/el.2017.1767)（A−，部分等式仅显示图像标签）。不同曝光和视点，按初视差对齐代价体，以峰值比和饱和信息加权，再按方向置信度聚合。 | 先合代价、再优化的思路早已存在。锁定视点后可去掉跨时视点配准，另验遮挡。 | 没有核全公式系数。不能把曝光可靠性权重直接视作投影阴影概率。 |

**可免费再加强的对手。** [Hirschmüller 2008，§§2.2–2.4](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Hirschmueller2008PAMI.pdf)（[DOI](https://doi.org/10.1109/TPAMI.2007.1166)，A）给路径惩罚、亚像素读出和多基线处理。[Hirschmüller、Scharstein 2009，§§III–IV、VI](https://www.cs.middlebury.edu/~schar/papers/evalcosts-pami08.pdf)（[DOI](https://doi.org/10.1109/TPAMI.2008.221)，A）比较辐射差异下的代价，包括 9×7 Census 与汉明距离。若单调响应变化明显，可另写逐灯 Census 后同标签汉明距离取均值、同一 SGM 的消融，单灯也须给 Census，按代价尺度重定罚项。局部排序不抵抗投影阴影造成的次序变化。[已跑实现](CPU.md)用 OpenCV 的 BT 类代价，未实现 Census。

## 三、比图匹配、光度重建立体和层析的条件

1. **剩余一个方向约束。** Quéau 等，[Image and Vision Computing 2017](https://doi.org/10.1016/j.imavis.2016.11.006)，[作者稿 §§3.1–3.2，式 (8)、(10)–(13)](https://cvai.cit.tum.de/_media/spezial/bib/ivc_ps2.pdf#page=8)（A）。正交、已知方向、朗伯且观测有效。反照率已知时单点可有两个法向，反照率未知时交叉相乘消去共同因子，得到一条线性方向导数约束，另需边界等信息。双目可另供几何锚点。仅凭两次亮度不能当作完整法向监督，也不能由此推出带边界问题必定无解。
2. **比值加深度锚也已做过。** Lee、Kuo，[JVCIR 1996](https://doi.org/10.1006/jvci.1996.0015)，[页 156 §2 式 (3)–(4)、页 158–159 §4 式 (11)–(13)](https://mcl.usc.edu/wp-content/uploads/2014/01/1996-06-Shape-from-photometric-ratio-and-stereo.pdf)（A）。以 $E_1/(E_1+E_2)$ 构造已知光照下的残差，和稀疏立体深度残差加权拟合透视表面。实验含模拟条件。Du、Goldman、Seitz，[BMVC 2011](https://doi.org/10.5244/C.25.84)，[§3.1 式 (4)–(5)、§§3.2.1–3.2.2](https://grail.cs.washington.edu/wp-content/uploads/2015/08/du2011bps.pdf)（A）给双目光度立体的深度、法向优化，使用共享滤波和切向正交约束，实验有 9–11 灯及 MOSEK。可借表面一致性构造，不能将其性能移到两灯免费对照。
3. **主动灯必须满足采集结构。** [Zickler、Belhumeur、Kriegman，IJCV 2002，页 215–227，§2](https://www.eecs.harvard.edu/~zickler/download/mypapers/helmholtz_stereopsis_ijcv2002.pdf)（A）要求光源与相机位置互换才有互易图对。仅换灯号或交换已拍图片不能得到这种观测。手电移动产生的时空纹理则不要求这种互换。
4. **体积一致性另有前提。** Kutulakos、Seitz，[IJCV 2000](https://doi.org/10.1023/A:1008191222954)，[§§2–3 定理 1–2](https://www2.cs.sfu.ca/CourseCentral/821/li/material/source/Kutulakos-IJCV-00.pdf)（A）在可局部计算的辐射模型与可见性下给出排除不一致表面点及最大光度一致外壳。可把固定光照下已烙入的阴影当纹理。若每删除一块几何就重算全场投影阴影，需重新论证局部性。最大一致外壳不保证唯一真表面。两盏反射光没有提供穿过介质的直线积分，不能按透射层析的独立射线计数。
