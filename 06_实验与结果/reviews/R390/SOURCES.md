# 先例审查与主张边界

以原论文相应公式或正文为主。逆向文献的作者、页码、原文和页摘的差别，见[逆向先例核查](prior/README.md)。以下按能否直接推出候选命题划分。题名、版本或式号只用于定位，未将第三方全文入库。

## 已见先例

| 文献与定位 | 直接支持什么 | 用到这里还缺什么 |
|---|---|---|
| [3D Gaussian Ray Tracing，§4.3](https://research.nvidia.com/labs/toronto-ai/3DGRT/res/3dgrt_compressed.pdf#page=6) 与 [3DGUT，图 3](https://research.nvidia.com/labs/toronto-ai/3DGUT/res/3DGUT_ready_main.pdf#page=5) | 粒子在射线上响应最大处求值。各向异性下一般不同于把中心欧氏投影到射线 | 射线与某一已知粒子关联并得到单独峰值，才是本文逆问题的通道 |
| [HTGS，§3.2 式 (13)–(15)、§3.3 式 (16)–(17)](https://graphics.tu-bs.de/upload/publications/hahlbohm2025htgs/hahlbohm2025htgs.pdf#page=6) | 在核局部空间用直线的 Plücker 坐标求最小距离平方；近层和尾部采用混合透明合成 | 几何上等价于归一化马氏最小值。直线距离本身没有给近远段约束。最终颜色也没有给逐核读数 |
| [RaDe-GS，作者稿 v2 §3.2.1–3.2.2 式 (5)–(13)](https://arxiv.org/html/2406.01467v2#S3.SS2) | 式 (7) 的精确透视极大深度，后续在局部仿射变换的射线空间推导随像素变化的深度 | 式 (6) 的指数系数和此处 $-1/2$ 的约定需换算。极大点不受此常数影响。局部仿射投影和精确亮度函数的反演条件不同 |
| [Volumetrically Consistent 3D Gaussian Rasterization，CVPR 2025，§4.2 式 (15)–(17)](https://openaccess.thecvf.com/content/CVPR2025/papers/Talegaonkar_Volumetrically_Consistent_3D_Gaussian_Rasterization_CVPR_2025_paper.pdf#page=4) | 沿射线配方得到峰高、峰深和一维宽度，继而计算积分、透射 | 直接给出本文前向所需的配方。最终积分一般不等于同一常数乘峰高 |
| [R²-Gaussian，NeurIPS 2024，§4.2.1 式 (7)](https://proceedings.neurips.cc/paper_files/paper/2024/file/4f550cb7b30b59553e50cd08a9dbf068-Paper-Conference.pdf) | X 射线断层成像中的积分和协方差相关的幅度修正 | 该修正或训练结果没有证明单核点峰可以从照片中分离 |
| [Perspective Accurate Splatting，式 (5)–(7)](https://www.graphics.rwth-aachen.de/media/papers/perspective_accurate_splatting1.pdf#page=5) | 用射影二次曲线处理透视足迹 | 投影足迹的精确性本身没有给出三维轴向厚度的逆解 |
| [Cross 与 Zisserman，ICCV 1998，原作者摘要](https://www.robots.ox.ac.uk/~vgg/publications/1998/Cross98/) | 未知一般二次曲面的两轮廓存在一参数歧义，有额外点对应时结论不同 | 已知两眼真实**峰位**在非共线时给三维中心。它与轮廓上的对应、投影椭圆的几何中心均不同。直接套用两轮廓歧义会漏掉这个信息 |

## 哪些是已有公式的短推论

设 $H=\Sigma^{-1}$，$m$ 为从光心指向核中心的向量，$d$ 为单位方向。按上述体积成像原文的式 (15)–(16) 或 RaDe-GS 的式 (7) 配方，有 $\gamma=m^\top H d/(d^\top H d)$，$\sigma=(d^\top H d)^{-1/2}$。归一化射线上的整线峰高与有限段积分分别是

$$
M=\exp[-(m^\top Hm-\gamma^2/\sigma^2)/2],\qquad
M\sigma\sqrt{2\pi}\,[\Phi((b-\gamma)/\sigma)-\Phi((a-\gamma)/\sigma)] .
$$

若 $\gamma\notin[a,b]$，段上峰高也须乘距最近端点对应的衰减。$\sigma$ 一般随方向变化。取 $H=\operatorname{diag}(1,1,4)$，光轴和倾斜方向的宽度就不同。用整线积分除中心积分也会残留方向因子。相反，平行射线整线积分的宽度因子相同，但平行几何已不具备透视采样的高阶变化。透射非线性或有限像元又另加一层变换。这里的 $\sigma$ 依照原文的指数分母解释为标准差。

将未截峰的 $M$ 取 $-2\log$，在中心束上配方，便是 AE 的有理式。另一种归约更直接。射线与 $g$ 级椭球相切，在穿过中心的一张平面里按 $\sqrt g$ 缩放就是单位椭圆的一条支撑线。[Prince 与 Willsky 的支撑线估计](https://willsky.lids.mit.edu/publ_pdfs/85_pub_CVGIP.pdf#page=8)和 [Jaggi 等的投影矩阵公式](https://willsky.lids.mit.edu/publ_pdfs/112_pub_IEEE.pdf#page=3)足以推出法向二次测量。左右视只要使用同一个截面，AG 就是同一形状矩阵的三个不同方向测值。第一方向插值后，共同的轴向条件方差允许沿第二方向取正平方根，最后一项用极化恢复。详见[具体代换和同级五点加异级一点对照](prior/README.md)。五个预先给定像点并不保证同级，搜索轮廓的成本不可忽略。

## 本次可能增量与未查实项

- **可交付的组合**包括同一深度段的弦线反证、精确相关区间连同端点核、带共享峰误差的差商剪枝、特定误差域的最坏常数，以及给出相同积分的具体局部反例。半射线裁掉背面时的固定和自适应选点也有单列证明。投影消元、凸带相交、差商和马氏几何本身均是通用方法。
- **尚未查实**有无更早工作直接给出同样的预定六值布局、截峰分支、联合误差和量化可达算法。已有前向与二次曲面公式已经非常接近。单凭换坐标、解三元二次插值、增加一个实现或检索不到原句，均不足以主张原创。
- 核查覆盖透视高斯、光线跟踪、最大响应、线积分、透视切锥、同心轮廓、少视角、支撑线、物体级定位和受限误差椭球估计等相邻方向。个别扫描件只见页摘，逆向审查单列了证据等级。主审核查时 Eberly 原站另一次访问返回等待页，不把该次算作第二份正文核证。未做专利、全部非英语文献或全版本排查。
