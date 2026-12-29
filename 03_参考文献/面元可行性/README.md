# 共享面元的优先权边界

2026-12-29 · [事前登记](../../06_实验与结果/reviews/R249/PLAN.md) · [审稿结论及反驳路径](../../06_实验与结果/reviews/R249/) · [原方案 O](../../00_项目管理/路线审议/O_共享面元.md)

**最危险的已有结果来自分段仿射回归。** [Berger 与 Sankaranarayanan 2023](https://proceedings.mlr.press/v211/berger23a/berger23a.pdf#page=7) 已将重叠片内的逐点误差带、至多 \(d+2\) 个样本的不可行证据、证据驱动的模板拆分和少片覆盖连成算法。图像坐标输入时 \(d=2\)。单个左目在已校正几何下拟合仿射视差，连逐点不同的允许区间也可严格归约到公共容差。见[原文量词、归约与代码访问状态](仿射分片.md)。

**高斯方向也已有硬约束。** [GaugeLock-GS](https://arxiv.org/pdf/2612.32745#page=4) 已把锚点硬容差传到所选射线交点的切面法距。[PAGaS](https://openaccess.thecvf.com/content/CVPR2026W/3DMV/papers/Recasens_PAGaS_Pixel-Aligned_1DoF_Gaussian_Splatting_for_Depth_Refinement_CVPRW_2026_paper.pdf#page=5) 已在混合之前截断屏幕半径和深度。两者还需与全体贡献在同一轴深带内的条件区别。见[上述两篇、2DGS、PGSR 的论文与固定版本源码](渲染实现.md)。

## 分裂和正权拼合

下表均核对所列论文正文片段，涉及图表时核对相应图注或说明。未把摘要命中提升为算法证据。最后一列为本次比较。

| 一手来源 | 核到的做法 | 能反驳什么，仍差什么 |
|---|---|---|
| [Wu、Kobbelt 2004，Optimized Sub-Sampling for Surface Splatting](https://graphics.rwth-aachen.de/media/papers/splatting-eg041.pdf#page=3) §2 式 (1)–(2)，§§3–3.2 图 2、4，§§4–5 | 在点云上生成圆或椭圆片。以固定估计法向生长圆片，维护有符号法距极差，超过两倍容差则停止，用两端中值平移中心。另讨论椭圆、空洞、贪心选片与整体替换。原文已指出最小二乘重拟合可能恶化最大误差。 | “按误差界定椭圆大小并少片覆盖”已有。多重正交投影可取最近合格者。该距离与相机轴深不同，未要求渲染器采用的一切交点都符合同一个像素的双端预算。 |
| [Ohtake 等 2003，Multi-level Partition of Unity Implicits](https://graphics.stanford.edu/courses/cs468-05-winter/Papers/Surfaces/partition_unity.pdf#page=2) §§2–3 式 (1)–(3)、(7)，图 3 与伪代码 | 非负紧支撑局部权除以权和，拼合局部函数。局部最大误差超过阈值就细分八叉树。用二次 B 样条生成权重。 | 局部误差控制、细分与归一拼合已有完整组合。式 (7) 用隐式函数值与梯度范数之比估计距离，非逐射线硬界。混合隐式函数后取零集也不同于混合交点深度。 |
| [Pauly、Gross、Kobbelt 2002，Efficient Simplification of Point-Sampled Surfaces](https://cgl.ethz.ch/Downloads/Publications/Papers/2002/Pau02/Pau02.pdf#page=4) 图 4 和 Hierarchical Clustering | 按簇大小或表面变化量超过阈值作递归二分。 | 点云几何驱动的分裂是老对照。变化量大不等于没有一个合格平面。 |
| [Botsch、Kobbelt 2003，High-Quality Point-Based Rendering on Modern GPUs](https://graphics.rwth-aachen.de/media/papers/point_rendering1.pdf#page=5) 式 (2)、图 5–6 和 Per-Pixel Normalization | 两遍绘制，先形成带偏移的深度缓冲，再按深度门允许附近面元混合。逐像素修正中心深度。 | 先查可见性再归一已有。原式含平行投影近似，所混合的是颜色。深度门跟随前层，无法修复整层一起错。 |
| [Zwicker 等 2004，Perspective Accurate Splatting](https://graphics.stanford.edu/~mapauly/Pdfs/perspective_accurate_splatting.pdf) 图 2–5 和实现段 | 有限高斯等值线的透视投影、切面相交产生的截线、深度测试和按累计权归一颜色。 | 高斯有限足迹、边缘裁切和归一都已有。保持某条等值线形状，不保证核内每一权值、像素面积积分或深度无误。 |

## 地形、立体和深度压缩

| 一手来源 | 可直接复用的近邻与差异 |
|---|---|
| [Silva、Mitchell、Kaufman 1995，Automatic Generation of Triangular Irregular Networks using Greedy Cuts](https://www.sci.utah.edu/~csilva/papers/vis95.pdf) §2 图 1 | 三角形必须穿过投影内每个格点的竖直容差线段，称弱可行。若还需夹在上下两张连续三角网间，另查边交点。该区分直接限制了任何“整片都安全”的表述。文中三角顶点由给定栅格取值，平面自由度与任意仿射回归不同。 |
| [Lubiw、Stroud 2023，Computing Realistic Terrains from Imprecise Elevations](https://www.cgt-journal.org/index.php/cgt/article/download/29/13#page=11) 第 3:11 页定理 8 证明开头、§6 及末段讨论 | 已知平面坐标与各点高程区间，猜测折边后用线性规划检验非折边相邻三角形四顶点共面，也讨论按块共面的情形。这里的“四点”来自网格拓扑。把高程变量换成视差，便是强非高斯对照。固定三角网可共享顶点并保持连续，高斯重叠读出不自动满足此性质。 |
| [Cohen 等 1996，Simplification Envelopes](https://www.cs.umd.edu/~varshney/papers/simp_env.pdf) §5.1 | 以包络夹住简化网格，检查候选三角与包络相交。双向近表面和同一射线上误差有界是不同问题，掠射处尤其容易混淆。 |
| [Keimel、Diepold、Sarkis 2010，内容自适应深度图压缩](https://www.christiankeimel.de/publication/keimel-pcs-2010/Keimel-PCS2010.pdf) §2.2 式 (1)–(2)、图 1 | 从顶点恢复三角形内的仿射视差，按错误像素比例递归细分直到过门或无法继续。允许正比例失败与每格都要通过有区别。 |
| [Delatin 实现](https://github.com/mapbox/delatin/blob/9bb2f3455c0435bb66eafd9000a6f3161d8451a4/index.js#L38-L53) 和[候选点计算](https://github.com/mapbox/delatin/blob/9bb2f3455c0435bb66eafd9000a6f3161d8451a4/index.js#L81-L167) | 已核静态代码。栅格三角插值后找最大绝对残差，超界就继续细化。输入若换视差，仍是视差容差。适配本题需换成逐格区间违反量，另检退化、无效格与停止后的实际越界。未运行。 |
| [Bleyer、Rhemann、Rother 2011，PatchMatch Stereo](https://bmva-archive.org.uk/bmvc/2011/proceedings/paper14/paper14.pdf#page=3) 式 (1)–(3) 和脚注 11 | 在斜窗内按仿射视差扭曲并聚合代价，文中有中心视差超出指定范围就赋无限代价的情形。每个窗中心有自己的片，邻格参与代价不能推出邻格也接受本片输出。 |
| [Farenzena 等 2004，Rigorous accuracy bounds for calibrated stereo reconstruction](https://fusiello.github.io/papers/icpr04.pdf) 摘要、§§2–3 | 标定与像点扰动有界时，以区间方法向三角化三维点传播。可借鉴区间来源。点的包围盒不会自行给整片提供一致的几何解释。 |
| [Malinowski 等，Robust Confidence Intervals in Stereo Matching using Possibility Theory](https://arxiv.org/pdf/2404.06273#page=4) 式 (7)–(11) 和表 1 | 从代价体构造视差区间，讨论包络及中位滤波，实测命中和区间宽度。经验覆盖率与任一窗口的共同确定性保证需分开。 |

## 这轮怎么查

从英文通用网页与论文检索进入会议原文、期刊正文、作者公开稿和 GitHub，围绕同一输入、量词、失效动作、读出对象四处查差异。以下为可重跑的代表检索词或词组，重跑排名会变化。

- `terrain simplification vertical segments stabbing plane`，`imprecise terrains coplanarity`，`bounded error depth compression quadtree plane`，`disparity map adaptive triangles PERR`。
- `splats error bounds radius point surface simplification`，`partition of unity implicit local maximum error subdivision`，`splatting depth test normalization visibility`，`surfel splitting plane variation`。
- `piecewise affine regression unsatisfiable core bounded error`，`MIN PFS infeasible subsystems`，`irreducible infeasible piecewise regression`，`Helly outlier removal triangulation`。按 TPWA 题名回查会议和期刊。
- `PatchMatch stereo disparity plane`，`interval calibrated stereo reconstruction`，`3D Gaussian splatting certified geometry depth tolerance`，`depth threshold contribution rasterizer`。逐篇追查 2DGS、PGSR、PAGaS、GaugeLock-GS 代码。另查 TPWA 和 GaugeLock-GS 题名配更正词，未看到改变上述判断的更正通知，其他条目未做逐项撤稿数据库核验。

各条证据以链接所示版本和标出的段落为限。有全文入口不表示通读了每页。项目原有 PAGaS 的[射线自由度条目](../同足迹立体/README.md)与本轮的前向硬门分开记录。其他领域常识、直接坐标变换、论文已给算法、公开源码可定位与本项目实测是不同证据层次。此处没有全库查全率、专利自由实施意见、独立月面精度或“首创”证明。
