# 最直接的撞车在分裂公式

A 指原始论文当前标明的位置，K 指固定源码路径的静态核查，B 仅核公开摘要或片段，D 是本次推论。各项守恒都要先指明操作对象。归一混合权、三维未归一核峰高、屏幕峰值、单条射线消光积分和合成后的颜色不能共用一个“透明度守恒”。

## 1　同式和特例

**A　一般混合高斯已有自由偏移。** Calinon、Kormushev、Caldwell，[Robotics and Autonomous Systems 61(4), 2013](https://doi.org/10.1016/j.robot.2012.09.012)，[作者本 §4.1.1，p.13 图6、式8，p.14 式9](https://www.idiap.ch/~scalinon/papers/Calinon-RAS2013.pdf#page=14)。把原文两个分配参数都设成 $1/2$，取分解列 $a=\sigma e$ 和 $0<u<1$，两子在 $\mu\pm ua$，各得母权一半，子协方差同为 $\Sigma-u^2aa^\top$。文中例子取 $u=\sqrt{3/4}$。这是分布分裂，不含遮挡或渲染。即使把轴放宽为任意 $d$，白化后沿 $d$ 的白化方向二分再变回即可，正定性及矩由[基本代数](CHECK.md)保证。**排除**“首次把方差换成中心间距且保前两矩”。**实验 D**固定轴、入选集和母权，以原例、相同 $u$ 和自适应 $u$ 对比。相同 $u$ 时两实现应给出相同位置和协方差，真正待测的是如何选 $u$。

**A　3DGS 内已有显式三维矩守恒。** Feng 等，[EVSplitting，SIGGRAPH Asia 2024](https://doi.org/10.1145/3680528.3687592)，[原文 pp.3–5 式1–2、§3.3 式13–15、§3.4 式16–29](https://cg.cs.tsinghua.edu.cn/papers/SIGASIA-2024-EVSplitting.pdf#page=4)。作者用归一三维概率密度乘系数来约束局部不透明度分布的质量、一阶和二阶原始矩，分别匹配切平面两边的矩。§3 中另有归一化转换提示，原式系数不能直接认成屏幕峰高。取平面过均值、法向 $n$，式19–29 化为

$$
C_l=C_r=\tfrac12,\qquad
d=\sqrt{2/\pi}\,\Sigma n/\sqrt{n^\top\Sigma n},\qquad
\mu_{l,r}=\mu\mp d,\qquad \Sigma_{l,r}=\Sigma-dd^\top .
$$

**D**　白化长度平方固定为 $2/\pi$，主轴情形即 $u=\sqrt{2/\pi}$。对于非特征向量，子中心沿 $\Sigma n$ 偏移，一般不沿 $n$。**排除**“三维高斯首次对称保矩分裂”及“保矩必保像”。**实验 D**固定父核、切平面、时刻和子数，先验算白化长度和矩。用偏轴平面检查实际偏移方向，再从沿轴、垂轴两眼测分裂瞬时的逐像素透过率。未将第三方复现当作官方实现。

**B　直接威胁到选择次序。** Yangkai Lin、Jiehong Lin、Kui Jia，[NeurIPS 2026 官方海报 155773，Split Then Select: Moment-Preserving Density Control for Generalized Primitive Splatting](https://neurips.cc/virtual/2026/poster/155773)。已核官方作者与摘要，明确包括 3DGS、先构造局部匹配矩的候选再用考虑原语间耦合的分裂矩阵筛选，并将渲染和损失的保持限定为局部近似下的高阶误差。**排除**把“先保矩分裂再选择”作为独立创新。**待核**矩的变量、阶数和实际筛选式，未取得可直接比式的全文。**实验 D**先固定全部候选，再只变邻近原语覆盖，分别测单父核打分、联合渲染真实损失变化和双目几何打分的排名。该设计不能冒称已复现 MPDC。

## 2　偏移、分裂方向与峰值

|原文与已核范围|已有机制、排除范围及边界|一项可区分实验 D|
|---|---|---|
|A+K　Deng 等，[EDC v4 §3.3 图5–6](https://arxiv.org/html/2411.10133v4#S3.SS3) 与[后续稿 v1 Long-Axis Split 式9、附录A.8](https://arxiv.org/html/2508.12313v1)；[旧稿注明重投稿关系](https://arxiv.org/abs/2411.10133v4)|对称长轴移位、缩轴和降低峰值已有。后稿式9 的平方根是**横轴**与母椭球相切构造，不能认成保纵轴二阶矩。按下列代码默认值，等权归一混合的纵轴方差分别为母核的 $1.5^2+0.5^2=2.5$ 倍与 $1.35^2+0.55^2=2.125$ 倍。|先按原参数比较长轴方向，再用共同偏移 $u<1$ 锁两子峰值，单换保矩子协方差。不能把原默认偏移直接代入保矩公式，否则不正定。|
|A　Wang 等，CVPR 2025 [SteepGS §§4.1–4.3 式7、定理1–2、图3](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Steepest_Descent_Density_Control_for_Compact_3D_Gaussian_Splatting_CVPR_2025_paper.pdf#page=4)|局部小扰动和加权分裂的二阶分析已有。最小特征值为负时取相反特征方向，权各半。权和为一与真实前向合成后的逐像素透过率相同是两件事。|同心同宽，母峰 0.8，两子各 0.4 合成 0.64。再按局部分裂矩阵选方向，比较相同位移下保峰和半峰对实际损失的影响。|
|A　Kim、Chung、Heo，[Unified Loss-Aware Density Control v2 §4.2 式5–9](https://arxiv.org/html/2611.02044v2#S4.SS2)|已在归一化的位置和对数尺度六维空间作二阶分裂，对称正负扰动、峰值减半。不能再主张首次联合位置与尺度按曲率选向。对数尺度相反不推出协方差收缩。|固定位置偏移，用其异尺度正负扰动和同协方差保矩分支对比，测两子混合协方差谱和分裂后一帧的光度跳变。|
|B　Suliman 等，[Pattern Recognition Letters 210 (2026), 175–181](https://doi.org/10.1016/j.patrec.2026.09.034)，[出版社 Highlights、Introduction、Section snippets](https://www.sciencedirect.com/science/article/abs/pii/S016786552600351X)|作者明确针对 SteepGS 的分离子核，按分离量、方向及协方差推导重叠补偿，保持分裂方向和子数。因此“首次考虑错位子核的不透明度调整”高度危险。方法全文未核，不能断定其归一体积、二维覆盖或逐射线量与本案同式。|固定世界分裂，正视和侧视分别最小化屏幕误差，再比较可否用同一标量实现双视相等。取得全文才可增加作者公式组。|

K　[EDC 3f0151f，分裂第442–459行](https://github.com/XiaoBin2001/EDC/blob/3f0151fce81cb0e636baa83727f14a22d8daf7f4/scene/gaussian_model.py#L442-L459) 以最长轴标准差的 1.5 倍偏移，纵轴减半，横向[默认 0.85](https://github.com/XiaoBin2001/EDC/blob/3f0151fce81cb0e636baa83727f14a22d8daf7f4/arguments/__init__.py#L90)，峰高乘 0.6。后续 [Improved-GS 20b5db3 第338–353行](https://github.com/XiaoBin2001/Improved-GS/blob/20b5db343a87c2f9fb4b70c6e39ff1f042a8a47a/scene/gaussian_model_densification.py#L338-L353) 的[比例默认 0.45 和 0.6](https://github.com/XiaoBin2001/Improved-GS/blob/20b5db343a87c2f9fb4b70c6e39ff1f042a8a47a/arguments/__init__.py#L220-L221)。0.45 要乘三倍标准差，纵轴乘 0.55，横轴乘 $\sqrt{1-0.45^2}$。上述方差为 D，不能称为渲染覆盖面积实测值。

## 3　同心复制和真体密度

**A　Rota Bulò 等，ECCV 2024 [Revising Densification in Gaussian Splatting §3.3，pp.7–8 图2 式8](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08041.pdf#page=7)。** 两个重合子峰 $b=1-\sqrt{1-a}$ 已有，中心像素透过率相等，离中心有偏，作者将随机移位缩放的分裂与同心复制分开。**实验 D**核值为 1 和 1/2 时分别核验总不透明度，母峰 0.75 的偏差为 0 和 +0.0625，见[解析检查](CHECK.md)。不能据保峰声称整图守恒。

**A+K　Kheradmand 等，[3DGS-MCMC v3 §3.4 式9、附录A 式11–18](https://arxiv.org/html/2404.09591v3#S3.SS4)。** 把低不透明度原语重定位到活跃核，$N$ 份同心，子峰 $1-(1-a)^{1/N}$。另缩协方差匹配过中心一维剖面的合成积分，不能读成每条射线、二维面积和三维矩都保持。官方 [7b4fc9f，模型第450–497行](https://github.com/ubc-vision/3dgs-mcmc/blob/7b4fc9f76a1c7b775f69603cb96e70f80c7e6d13/scene/gaussian_model.py#L450-L497) 把新峰下限截至 0.005，[封装第5–13行](https://github.com/ubc-vision/3dgs-mcmc/blob/7b4fc9f76a1c7b775f69603cb96e70f80c7e6d13/utils/reloc_utils.py#L5-L13) 把份数限制在 1 至 50。只核这两段，未运行扩展。

**实验 D**　孤立白核、黑底、等向、无截断且无低通。两份同心，父标准差 1，子标准差 $s$。一、二维合成积分相对父值分别为

$$
s(2b-b^2/\sqrt2)/a,\qquad s^2(2b-b^2/2)/a .
$$

取 $a=0.75$，式9 令第一项等于一。[脚本](check.py) 得 $s=0.911052925$，第二项为 0.968353672。即便同心，保一维积分也不等于保投影面积积分。再加移位和遮挡时应分别测每眼全域残差。

**A　Talegaonkar 等，CVPR 2025 [Volumetrically Consistent 3D Gaussian Rasterization §4.2 式15–19、§5 式20后的密度控制](https://openaccess.thecvf.com/content/CVPR2025/papers/Talegaonkar_Volumetrically_Consistent_3D_Gaussian_Rasterization_CVPR_2025_paper.pdf#page=4)。** 已把非归一三维高斯作为体密度，沿线解析积分后用指数透射率，说明拆分和克隆时密度系数减半。把该规则当作新方法不成立。同核同心各半才能直接相加还原原密度。平移或缩轴后，必须逐射线验证，异色相交还涉及颜色次序。

### 公开实现的复核提醒

K　[官方 Vol3DGS dd175d5 的训练入口第322–338行](https://github.com/chinmay0301ucsd/Vol3DGS/blob/dd175d52938264770a783cbb7929e20572675544/train_volr.py#L322-L338) 中 slang_volr 对应 GaussianModelVolr，重参数化默认 ours。[模型第125–128行](https://github.com/chinmay0301ucsd/Vol3DGS/blob/dd175d52938264770a783cbb7929e20572675544/scene/gaussian_model_volr.py#L125-L128) 从激活值和当前尺度回读密度。[第398–489行](https://github.com/chinmay0301ucsd/Vol3DGS/blob/dd175d52938264770a783cbb7929e20572675544/scene/gaussian_model_volr.py#L398-L489) 的二分在原尺度换算半密度，再给两子缩轴。克隆路径为新项计算半密度对应参数并追加，在该函数内未见同步把存活母项改成半密度。[双向换算第18–61行](https://github.com/chinmay0301ucsd/Vol3DGS/blob/dd175d52938264770a783cbb7929e20572675544/utils/general_utils.py#L18-L61) 的 0.99 和括号位置也影响往返。

D　仅按上述分支作独立标量审计。设原激活值为 $a$，$f=0.99$，忽略钳位和浮点误差。密度正比于 $-\log(1-fa)$ 乘平均倒尺度。将半密度以原尺度转回激活值，按第56行得到 $b=1-\sqrt{1-fa}/f$。同尺度回读相对密度 $q=\log(1-fb)/\log(1-fa)$。取 $a=0.75$ 时 $q=0.485616265$，若三轴再除 1.6，每子回读为 $1.6q=0.776986024$ 倍。[脚本](check.py) 已核这两个算术值。它们不是上游端到端运行结果。另注意[仓库示例第47–52行](https://github.com/chinmay0301ucsd/Vol3DGS/blob/dd175d52938264770a783cbb7929e20572675544/README.md#L47-L52) 默认示例时程不触发增密。

**实验 D**　若将来实际移植，分别记录单个存活母项和新增项，分裂或克隆前后立即导出激活参数、真实密度、尺度、轴向消光积分及屏幕透过率。先测同心同宽，再测同心缩轴，最后移位。实际触发、其他分支与渲染器回读未经本轮验证，不据此断言上游训练存在何种偏差。
