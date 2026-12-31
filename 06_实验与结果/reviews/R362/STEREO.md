# 斜面精修和错峰的在先工作

**判断。** 以斜平面变形窗口、先在小区间内重评分再选赢家、线性插值下解析最大化 ZNCC、让两眼同时移动，都已有直接先例。R358 的具体失效是未整形获得的峰被整形后的严格中心峰门重新筛掉。即使候选还在，允许它参赛的条件也变了。现有证据足以支持先修比较规则，不能将修复计作三维椭球独有增益。

以下 A 表示核读原论文所列部分，K 表示核读公开代码，B 表示只核到发行或使用说明，D 表示本次推论。未执行上游代码。

## 先改变候选的竞争次序

|原始证据|已做及可排除的主张|在本例中可区分的试验 D|
|---|---|---|
|A　Szeliski、Scharstein，[Symmetric Sub-Pixel Stereo Matching，ECCV 2002](https://doi.org/10.1007/3-540-47967-8_35)，[图2、§3 Collapsing the DSI、§4 表1](https://www.microsoft.com/en-us/research/wp-content/uploads/2002/05/Szeliski-ECCV02.pdf#page=5)|啁啾例中线性插值的最优位置错误，sinc 实例正确。双边上采样后形成连续代价的近似，在各整数视差半格内取低值并存偏移，再由整数竞争。实验含平方差、7×7 可移动窗及不同滤波。已经覆盖逐格预优化和对称取样的基本流程。|先在所有槽估计亚像素最优分再选，比较只细化第一名。原文半格与本案 ±1 搜索范围不同，原文坏点阈值也不同。|
|A　Psarakis、Evangelidis，[ICCV 2005](https://doi.org/10.1109/ICCV.2005.33)，[§2.1 式6–12、§2.2 定理1 式14–15](https://citeseerx.ist.psu.edu/document?doi=fb4f0d94bf26752f577f69be2393615c0b055412&repid=rep1&type=pdf#page=2)|式6 已按整数偏移和连续分数偏移嵌套最大化。右窗线性插值后去均值、归一，写成一次式除以二次式平方根，给出驻点及相应分数。排除“首次解析求局部亚像素最大相关”。|共同相位的平移窗可直接用相邻窗口。斜窗内各像点跨格时刻不同，必须逐段查端点及驻点。用 1/32 格检查解析结果下界，见[本次反证](PEAK.md)。|
|A　Donate、Liu、Collins，[IEEE TSMC-B 41(1)，2011](https://doi.org/10.1109/TSMCB.2010.2049839)，[§III 末、§IV-A/C/D 式4–7、10–12](https://www.cs.fsu.edu/~liux/research/pub/papers/donate-path-smc-b-2011.pdf#page=5)|先求整数路径再拟合并不保证亚像素路径最优。对离散位置周围半格用双线性插值重算局部相关，实验二维 10×10 采样，再送往路径优化。式11–12 的位置和分数应按上下文分开读。|在固定左窗上比较只横向细分和另加纵向搜索。校正误差、路径正则和更高预算不能计为斜率收益。|
|A　Jospin 等，[IJCV 2025，§4.2.1 式15–17及式17后讨论](https://link.springer.com/content/pdf/10.1007/s11263-025-02457-9.pdf#page=12)|给出特征插值与多种匹配代价的闭式精修，指出 NCC 公式与前人等价。去均值是线性操作，归一化和插值一般不对易。|固定支持和相位，比较原始强度插值后归一、两端先归一再混合及直接插值代价。不能拿第三种复现第一种。|

## 把形变建模、峰内偏差和远错分开

|原始证据|已做及限制|最小对照 D|
|---|---|---|
|A　Bleyer、Rhemann、Rother，[PatchMatch Stereo，BMVC 2011](https://doi.org/10.5244/C.25.14)，[式1、3–5，Plane Refinement、表格中的正面窗消融](https://bmva-archive.org.uk/bmvc/2011/proceedings/paper14/paper14.pdf#page=3)|每像素有视差平面，在斜窗中按各像点视差取对应，线性插值颜色与梯度，使用截断误差和自适应权。传播候选后同时扰动中心和法向，减半搜索尺度直到中心半径小于 0.1。无需体高斯即可连续调整中心和形状。|先用相同 ZNCC 和同候选，仅令非高斯平面也可改变截距。再把颜色梯度代价、传播和随机扰动作为独立增强项。只把平面带入旧中心做三点拟合不能称为完整 PatchMatch。|
|A　Stein、Huertas、Matthies，[ICRA 2006](https://doi.org/10.1109/ROBOT.2006.1641826)，[§II-A 至 II-C，§IV 图3–7](https://publications.ri.cmu.edu/storage/publications/pub_files/pub4/stein_andrew_2006_1/stein_andrew_2006_1.pdf#page=2)|直接讨论 7×7 立体窗口、整数最优和三点抛物线。缩短形变可能使初始代价最小值本身有误，限半格偏移无法救回。其右窗迭代仿射 LK 同时改位置与形状，主要用平方差。图7 RMS 排除了初始误差大于 3 px 的位置。|保留所有初始大错，分报整域和初误差不超过 3 px 的统计。此文不能证明真斜率使固定候选 ZNCC 变差，但否定了仅靠三点拟合即可纠偏的假设。|
|A　Nehab、Rusinkiewicz、Davis，[ICCV 2005](https://doi.org/10.1109/ICCV.2005.119)，[§2 式1–6、图3–4，§3](https://gfx.cs.princeton.edu/pubs/Nehab_2005_ISS/subpixel.pdf#page=2)|二维匹配代价脊的对称线一般不垂直于脊。固定左坐标切片可有系统偏差。作者在两图坐标代价面上插值精修，实验涉及时序立体，不是在本例的单次重采样上证明优势。|若局部映射导数为 $a=1-g_u$，脊方向 $(1,a)$，对称方向 $(1,-a)$。将两眼位移还原到同一个左中心，用[双向对照](FOLLOWUP.md)检查。两图机械地各平移同等距离只在 $a=1$ 时满足这一对称方向。|
|A　Schreier、Braasch、Sutton，[Optical Engineering 39，2000，pp.2915–2921，§2 式3–4、图1–2、4–5](https://ncorr.com/download/publications/schreierbspline.pdf#page=2)|DIC 通过插值频响把相位、幅值误差和亚像素位置联系起来。单频振幅误差可能被归一化抵消，不能把混频或局部形变的误差归零。|用连续函数独立取左右值，单独扫分数相位。先报远错和未答，再对正确盆地内的有符号误差、整数聚集和核类型作图。大错数本身不能识别峰锁。|

## 强的非高斯斜面基线

A+K　Schönberger 等，ECCV 2016 [Pixelwise View Selection for Unstructured Multi-View Stereo，§4.1、§4.4 式9及随后联合目标](https://demuc.de/papers/schoenberger2016mvs.pdf#page=9)，已经以深度与法线诱导单应，配合按空间与强度加权的 NCC 和几何一致性。COLMAP 快照 [670179e 中的单应与双边加权 NCC](https://github.com/colmap/colmap/blob/670179e812c5a76a20d44aa4ab9388e219e2972d/src/colmap/mvs/patch_match_cuda.cu#L435-L596) 与 [第1064–1170行的候选](https://github.com/colmap/colmap/blob/670179e812c5a76a20d44aa4ab9388e219e2972d/src/colmap/mvs/patch_match_cuda.cu#L1064-L1170) 值得优先对照。五组包括当前、传播、随机深度配随机法向、当前深度配随机法向、随机深度配当前法向。双边加权在这里指空间和灰度权，不是两眼都重采样。

D　若只允许两图，固定右眼为唯一源，不加入多视点云或预训练输入。令普通斜面与高斯条件平面共用同样的中心精修、五类提案数及每槽可用性。先锁权重只替换几何预测，再开双边权和几何一致性。保留遮挡邻域及无解，单列窗跨边时的误差。这是局部移植建议，未执行上游 CUDA。

## 可用实现与复现界线

- K　CNES Pandora 1.9.0 的 [shift_right_img](https://pandora.readthedocs.io/en/1.9.0/_modules/pandora/img_tools.html#shift_right_img) 生成分数相位右图，[Zncc.compute_cost_volume](https://pandora.readthedocs.io/en/1.9.0/_modules/pandora/matching_cost/zncc.html#Zncc.compute_cost_volume) 计算移位后的窗口均值和标准差，[WinnerTakesAll.to_disp](https://pandora.readthedocs.io/en/1.9.0/_modules/pandora/disparity/disparity.html#WinnerTakesAll.to_disp) 对相似度取最大。它适合作水平平移细格对照。须先用已知平移统一视差正负、边缘掩膜与插值阶数。
- B　[ENCC 作者页](https://sites.google.com/site/georgeevangelidis/encc) 说明 Matlab 和 MEX 版本、去均值与移动窗开关、输出的偏移和分数，限学术用途。未下载代码包。[Jospin 等作者本](https://infoscience.epfl.ch/bitstreams/8bbbe0af-0928-47d0-8fe6-86ebc458abb0/download#page=3) 指向 [LibStevi](https://github.com/french-paragon/LibStevi)。这些入口不保证适配斜窗共同切段。
- D　[本次实现](probe.py) 只依赖 NumPy。其相位切段为已知线性插值公式的应用。预测时若改变窗内权重、曝光估计或可见性，必须重新检查分段形式。四次端点对照不宣称新算法。
