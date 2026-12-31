# 两个非月面开发对照的观测审计

**按要检验的主张选择。** 要检验固定校正双目的细节与错峰，优先 Middlebury 2014。要有独立物理测距，选 ETH3D 高分辨率多视训练集并预先固定两幅。前者缺独立测距，后者并非现成高分辨率水平双目。二者都不能说几何、标定和输入完全独立。这是公开开发对照建议，不是新盲测授权。

仅核官方说明、论文方法段与公开源码。没有获取图像、标定文件、点云、压缩包、深度或逐景参考，没有测试数据端点下载。下列文件名用来界定角色，未据此断言具体场景通过精度验收。

## 1　Middlebury 2014，先测对应

- **入口与许可。** [官方 2014 页面](https://vision.middlebury.edu/stereo/data/scenes2014/) 的 10 组带参考训练场景或另 13 组公开参考场景。可先指定 Motorcycle 的 perf，imp 仅作同场扰动，不算第二个独立场景。不使用隐藏测试组。[数据许可和引用](https://vision.middlebury.edu/stereo/data/) 准许使用和发表网站图像、视差图，要求按年份引用相应论文。此处不分发数据。
- **固定输入。** [官方文件格式](https://vision.middlebury.edu/stereo/data/scenes2014/) 的 im0.png、im1.png 为默认左、右图。只使用该对和校正相机所需的 calib.txt 字段。额外曝光 im1E 和异光照 im1L 独立分组，不能混入固定两图成绩。典型约 5–6 MP，[Eval3 说明](https://vision.middlebury.edu/stereo/eval3/MiddEval3-newFeatures.html)。标定文件示例 2964×1988，不应硬编码给任一实际场景。
- **像素、符号与单位。** 左视差 $d=x_L-x_R$，主点差 $\mathrm{doffs}=c_{x1}-c_{x0}$，深度 $Z_{\rm mm}=b_{\rm mm} f_{\rm px}/(d+\mathrm{doffs})$。分母非正不算可三角化点。两图一致裁切需更新主点；裁切起点若不同，视差与主点差必须一起变化。官网数据页未明确首像元中心是 0 还是 0.5，不能照搬 ETH3D 约定。两眼同步改变坐标原点时视差与主点差都不变，三维横纵坐标仍须与主点同约定。先做纯代数投影回环，待核读对应校正器后再承诺半像元精度。
- **信息泄漏。** 官方允许用 ndisp 作保守搜索界，明确禁止用 vmin、vmax 收紧搜索。dyavg、dymax 反映校正误差，本对照建议不交给生成器。disp0、disp1 的 PFM 只用于评分，正无穷表示未知。perf 的样本数和样本标准差只作评分分层。imp 有额外 y 视差，不可将其作为水平校正完美的另一份输入。事先约定要评纯水平误差还是二维回投，不能用真值垂直位移先校正再报精度。
- **参考何来。** Scharstein 等，[GCPR 2014 原文 pp.4–9，图3、图6和 Calibration refinement 相关段](https://www.cs.middlebury.edu/~schar/papers/datasets-gcpr2014.pdf#page=4)。同两台 DSLR 另拍投影编码，恢复双目与照明对应，合并前还用编码对应改善标定。perf 参考随后被变换到 imp。论文在 p.9 讨论样本离散度和局部平面，明确没有绝对精度测量。多投影样本的标准差不等于三维真值误差。适合比较不同自然光匹配办法，不是异仪器测距认证。

## 2　ETH3D 高分辨率多视训练集，再测几何

- **入口与许可。** [官方训练目录 High-res multi-view](https://www.eth3d.net/datasets) 下的 pipes 为 14 幅室内照片，列出原图、去畸变图及扫描、遮挡和深度资料。没有预指定高分辨率左右对。后续可在读取任何参考结果之前仅按标定确定两幅、声明基线与裁切，锁定新校正矩阵后再比较。若使用全组姿态选对，应明说借了外部标定。[项目许可](https://www.eth3d.net/) 为 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，署名、附许可并标修改，仅非商业，分享改编材料按相同许可条件。论文引用与许可履行需同时处理。
- **成像口径。** Schöps 等，[CVPR 2017 §3.1–3.2、§4](https://openaccess.thecvf.com/content_cvpr_2017/papers/Schops_A_Multi-View_Stereo_CVPR_2017_paper.pdf#page=3) 和[作者稿](https://www.eth3d.net/data/schoeps2017cvpr.pdf#page=3)。Nikon D3X 原始为 6048×4032，去畸变版尺寸可变。官方另有移动相机组的低分辨率双目，原始采集为 752×480。不能把前者的分辨率和后者的已校正双目协议拼在一起。
- **相机与坐标。** [官方文档的 cameras.txt、images.txt、Camera models](https://www.eth3d.net/documentation) 定义世界到相机变换，局部右、下、前为正。原始模型 THIN_PRISM_FISHEYE，去畸变版 PINHOLE。坐标从图像左上角起算，[COLMAP 的首像素中心为 (0.5,0.5)](https://colmap.github.io/database.html)。切换到零基整数中心时，两轴主点都减 0.5，焦距不变。作者公开管线 [e09275b 读入相机第834行](https://github.com/ETH3D/dataset-pipeline/blob/e09275b39b30c9c59abf535b849fcc539dc03efd/src/io/colmap_model.cc#L828-L838) 正是这一步，[导出时反向偏移](https://github.com/ETH3D/dataset-pipeline/blob/e09275b39b30c9c59abf535b849fcc539dc03efd/src/io/colmap_model.cc#L373-L384)。避免在库内转换后再次手扣半像素。
- **深度参考。** 官网 Training data 的预渲染深度只配原始畸变图。扩展名虽像图像，实际逐行每像元 4 字节浮点，无穷为无效，高分辨率下可稀疏。[公开生成器第151–188行](https://github.com/ETH3D/dataset-pipeline/blob/e09275b39b30c9c59abf535b849fcc539dc03efd/src/exe/ground_truth_creator.cc#L151-L188) 在通过遮挡和掩膜检查的像素取相机坐标正轴深度的最小值，不是斜距。[生成器第201–213行](https://github.com/ETH3D/dataset-pipeline/blob/e09275b39b30c9c59abf535b849fcc539dc03efd/src/exe/ground_truth_creator.cc#L201-L213) 可压缩或直接写出。这里只核该快照，未断言历史每包均由此提交产生。若另作立体校正，建议在评价端把扫描点投到新相机并做遮挡检验，避免跨深度边缘双线性插值参考。
- **独立性。** FARO Focus X 330 独立采距离，扫描间采用点到平面 ICP。图像与扫描的初始配准使用 SfM，随后固定扫描点并依赖扫描颜色和图像细化相机内外参。能声称独立测距通道，不能声称独立姿态、独立控制或零系统误差。只给生成器两图和相机参数，移除其他图像观测、points3D.txt、关键点轨迹、扫描颜色及所有由参考导出的优化掩膜。
- **评价域。** 官网 eval 点云要求按整套相机至少两幅可见，未保证所选的那两幅都可见。官方 Occlusion handling 建议剔除深度突变附近的不确定像元，掩膜 2 为评价时剔除，1 为不用于图像与扫描配准，不能互换。单列全域未答、双眼共同可见、单眼遮挡及参考未知。对细节应报告边缘附近参考覆盖率，不能把参考先删去的边缘当作算法成功。[官方变更记录](https://www.eth3d.net/changelog) 载有训练预渲染深度追加及部分双目对移除，不把不同版本视为独立采集。

## 3　使用前应锁定的比较

同源场景全部区域、额外曝光和校正版本在同一分组。先锁输入文件角色、尺度、主点转换、视差符号、有效域、拒判和大错阈值，再向评分端开放参考。报告成对纠错与改坏、已答 MAE、尾部、未答率，另以独立参考可用的局部起伏或匹配边界分层。用同一对数据开发过的规则只能称开发诊断。若要求现成高分辨率水平双目且激光、姿态和配准全部独立，本次两套均未达到该条件。
