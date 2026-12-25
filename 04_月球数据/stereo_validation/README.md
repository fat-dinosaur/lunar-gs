# StereoLunar v2 监督深度究竟代表什么

**54 个未见相机对均支持把 EXR 读作相机光轴 Z，单位沿用数据说明的米。像元中心仍有不确定性。** 在 512×512 原图、原始 K 和 cam2world 下，建议用 Z 乘未归一化的相机射线。若改用视线距离，需先乘射线模长。保留像素偏移参数，默认 +0.5 px 便于延续[首例](../lunar_studio/README.md)和比较斜视、动态影像，另报整数像素结果。正下视组无法以预设标准区分两者。

这次核验只涉及公开模拟数据的相机与深度自洽性。图像和深度同源，未训练、未跑图像匹配、未验证月面高程精度。54 对是不同几何配置，不能声称有 54 片独立地形。登记后已检查的样本也不能再作盲测。

[先验计划，提交 9b6e43d](PLAN.md) · [区间清单](ranges.json) · [逐帧](views.csv) · [逐键](pairs.csv) · [逐方向](directions.csv) · [敏感性](sensitivity.csv) · [汇总](summary.json) · [作者核询英文草稿，未发出](AUTHOR_NOTE.md)

## 为什么说明和代码看似矛盾

2026-12-25 UTC 核对 Grethen、Gasparini、Morin、Lebreton、Marti 和 Sanchez Gestido 的 [Zenodo v2，2026-07-02](https://doi.org/10.5281/zenodo.21133765)，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本目录仅附自写脚本、索引信息、输入散列和计算结果，未收录原始图像、相机文件或作者代码。

- [最新版本接口](https://zenodo.org/api/records/21133765/versions/latest) 当日返回 21133765。与 [v1](https://zenodo.org/records/17514376) 的发布清单相比，oblique、nadir、ReadMe 和论文的标示 MD5 未变，dynamic.zip 从 1,786,104,801 B 变为 3,493,396,868 B。仅凭归档变化无法判断具体修订原因。这里的 v2 指 Zenodo 记录版本，未把 [Lunar-G2R 页面](https://clementinegrethen.github.io/publications/Lunar-G2R)提到的反射模型版本当作同一数据变更。
- [论文第 5 页](https://openaccess.thecvf.com/content/ICCV2025W/3D-VAST/papers/Grethen_Adapting_Stereo_Vision_From_Objects_To_3D_Lunar_Surface_Reconstruction_ICCVW_2025_paper.pdf#page=5)描述沿射线的深度。[ReadMe.txt](https://zenodo.org/records/21133765/files/ReadMe.txt?download=1) 明确写从相机中心沿视线到表面的距离，单通道 32 位浮点、米、+Z、cam2world。读取的 ReadMe 的 MD5 与官方发布值 123632000016351aba83c6d70ee5af9b 一致。
- 作者 [生成脚本](https://github.com/clementinegrethen/StereoLunar/blob/ed6ea257475abb8a5235dff3a4d6167214b6f697/dataset-generation/generate_images.py#L159-L245) 分别读取 LOS 和 dmap。水平和垂直视场均为 45°，焦距由图宽高与半视场角求得，主点取宽高的一半。[处理脚本](https://github.com/clementinegrethen/StereoLunar/blob/ed6ea257475abb8a5235dff3a4d6167214b6f697/dataset-generation/process_dataset.py#L11-L56) 先将 dmap 乘以 LOS 第三分量的绝对值，再以 float32 数组交给 EXR 写出器，同时求世界到相机变换的逆。若 LOS 是相机坐标下的单位射线、dmap 是视线距离，这一步恰好得到 Z。[生成说明](https://github.com/clementinegrethen/StereoLunar/blob/ed6ea257475abb8a5235dff3a4d6167214b6f697/dataset-generation/readme.md)也区分了中间量和最终 Z-buffer，并提醒参数与实际各批次有差异。脚本可解释现象，无法证明每个文件的导出参数。
- [作者加载器](https://github.com/clementinegrethen/StereoLunar/blob/ed6ea257475abb8a5235dff3a4d6167214b6f697/mast3r/dust3r/dust3r/datasets/LunarDataset.py#L35-L72) 去掉非有限、非正和超过有效值第 98 百分位的数据。[裁切入口](https://github.com/clementinegrethen/StereoLunar/blob/ed6ea257475abb8a5235dff3a4d6167214b6f697/mast3r/dust3r/dust3r/datasets/base/base_stereo_view_dataset.py#L137-L181)和[缩放工具](https://github.com/clementinegrethen/StereoLunar/blob/ed6ea257475abb8a5235dff3a4d6167214b6f697/mast3r/dust3r/dust3r/datasets/utils/cropping.py#L56-L117)同步更新 K，缩放深度时使用近邻。[反投影实现](https://github.com/clementinegrethen/StereoLunar/blob/ed6ea257475abb8a5235dff3a4d6167214b6f697/mast3r/dust3r/dust3r/utils/geometry.py#L165-L220)直接令 z 等于深度，并用从 0 开始的整数网格。本次主检在原分辨率上保留所有有限正深度，单独考察 98 分位筛选。
- 实际 108 帧 NPZ 均只有 float32 的 intrinsics、cam2world，fx=fy≈618.038696 px，cx=cy=256 px。旋转正定向，正交偏差的 Frobenius 范数最大 1.60×10⁻⁷ 以内。原图 EXR 的数据与显示窗口均为 (0,0) 至 (511,511)，通道 Y 的[像素类型 1](https://openexr.com/en/latest/OpenEXRFileLayout.html)为 HALF。解码器输出 float32 仍保留原半精度级距。实测相邻级距为 1–32 m，全图无非正或非有限值。未因未见无效值而移除处理逻辑。

## 抽样和共同支持

按文件名组成偶数与相邻奇数对。用左右 NPZ、EXR 四个 ZIP CRC 的组合作为目录级去重线索，不解压全档。即便没有 CRC 碰撞，文件编码差异也可能将同一几何拆成不同键。因此以下表只解释本版文件结构，不等同于经相机验证的全库几何数或实际太阳位置数。

| 归档 | 文件名配对数 | CRC 组合数 | 出现 1 / 2 / 3 次的组合数 |
|---|---:|---:|---:|
| oblique | 12,520 | 4,340 | 0 / 500 / 3,840 |
| nadir | 13,533 | 4,518 | 1 / 19 / 4,498 |
| dynamic | 12,348 | 4,116 | 0 / 0 / 4,116 |

三档共 38,401 个文件名对，不能由此重建页面所述的五万多对。也不宜按固定 6 帧整除来切分光照组。排除 oblique 00000–00005 及同 CRC 键后，各档按首次出现顺序取九个等分区间中点和各自紧随的一键。新样本 108 个 cam2world 指纹全部不同，未复用首例任一位姿。指纹为将矩阵转成小端 float64、舍入至小数点后 6 位，按行序求 SHA-256。首例只取位姿指纹作排除，未进入分数。

令零基列行为 u、v，偏移 s 同时作用两个坐标。q = K⁻¹(u+s,v+s,1)ᵀ，+x 向右、+y 向下。光轴假设的相机点为 dq，视线假设为 dq/‖q‖。以逆目标位姿乘源位姿变换，在目标投影后减 s，双线性查深度，再投回原图。比较预测与采样的 Z 或视线距离，并计算往返像素偏差。主检对四种假设取同一源像元交集，保留疑似遮挡。正反两个方向单独求交。

从每图 16,384 点出发，共 1,420,801 / 1,769,472 个方向内位置进入主检（80.30%），每方向至少 3,824 个。表中先在方向内取绝对残差中位数，每键取双向算术平均，再在同组键间取中位。P95 也先在方向内计算，后续聚合相同。比较单位是键。

| 组别 | 键 | Z+0 (m) | Z+0.5 (m) | D+0 (m) | D+0.5 (m) | Z+0.5 的 P95 (m) | Z+0.5 往返 (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 斜视 | 18 | 3.183 | 2.642 | 165.420 | 168.020 | 10.026 | 0.01534 |
| 正下视 | 18 | 2.141 | 2.117 | 54.478 | 54.351 | 5.426 | 0.00632 |
| 动态 | 18 | 3.700 | 2.096 | 306.527 | 305.997 | 5.333 | 0.01577 |
| <10 km | 20 | 1.218 | 1.065 | 48.749 | 49.843 | 2.884 | 0.01298 |
| 10 至 <20 km | 22 | 3.391 | 2.799 | 268.664 | 270.839 | 8.356 | 0.01146 |
| ≥20 km | 12 | 4.241 | 4.209 | 344.633 | 347.406 | 10.769 | 0.00791 |
| 全部 | 54 | 3.038 | **2.253** | 153.283 | 154.474 | 7.838 | 0.01095 |

分层高度取两相机位置模长均值减 1,737,400 m，范围 2.836–28.563 km。它是相对名义参考球的代理量，无法由这些文件确认月固坐标和相对局地地表的真实高度。米制单位继承作者约定，同时缩放相机平移与深度不会破坏自洽关系。

## 试图推翻首例的结果

- **深度定义。** 每键分别取 Z 与 D 各自较好的偏移。54/54 键的 Z 误差都小于 D 的一半，最小 D/Z 比仍有 5.076，达到预登记的逐轨迹 80% 要求。事后追加同单位方向检验，将 D 残差乘目标射线的轴向余弦，D+0 与 D+0.5 分别为 147.212 和 148.257 m，仍为 54/54。该诊断标成 posthoc_axial。
- **像元中心。** Z+0.5 比 Z+0 降低至少 10% 的键，斜视 12/18，动态 16/18，正下视 0/18，未达到逐轨迹 80% 要求。正下视中有 11 键整数网格略优。六种偏移在同一交集上比较，s 为 −0.5、0、0.25、0.5、0.75、1 px 时聚合误差依次为 4.197、3.037、2.501、2.253、2.511、3.015 m。+0.5 在 34 键上最小。近似平行且相同内参的两视图，公共主点平移在像素视差中可相消，偏移不易从此类数据辨认。
- **量化。** Z+0.5 绝对误差与源位置向上级距之比按同法汇总为 0.265。两幅图分别加减半个相邻级距，反过来再做一次，三者共同支持 1,420,718 个位置。基线为 2.253 m，左加右减为 8.355 m，左减右加为 8.148 m。两次均有 53 键明确支持 Z，oblique/17804 降为无明显优势。偏移判断也会改变。全图同号扰动用于施压，不能当作量化误差分布或严格界限。
- **遮挡与边缘。** Z+0.5 下，预测比观测深超过 1% 的有 77 点，比观测浅超过 1% 的有 38 点。前者可能被遮挡，单靠深度差无法证实。去掉前者后 Z+0.5 为 2.253 m。双侧离边界至少 8、32 px 后为 2.248、2.233 m。局部起伏上限 1%、3% 时为 2.194、2.234 m。各图去掉高于自身第 98 百分位的值后为 2.233 m。每次都重取四假设共同位置，均为 54 键支持 Z。
- **错误姿态。** 只颠倒相对平移符号，53 键在各自共同支持上均恶化，聚合误差从 2.389 升至 1,438.961 m。oblique/12286 仅余左到右 135 点、右到左 0 点，不计作对照通过。该键仍进入主检，两个方向各有 16,384 和 4,867 点。

## 复算

在仓库根目录 PowerShell 7 运行。实测 Python 3.12.13、NumPy 1.26.4、OpenCV 4.13.0、pytest 9.0.3，CPU 单线程。OpenCV 需带 EXR 支持。

~~~powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$dir = '04_月球数据/stereo_validation'
& $conda run --no-capture-output -n py312 python -B -m pytest -q -p no:cacheprovider $dir
& $conda run --no-capture-output -n py312 python -B "$dir/ranges.py" --fetch
& $conda run --no-capture-output -n py312 python -B "$dir/audit.py" --verify
~~~

[测试](test_geometry.py)独立生成倾斜平面，覆盖两种真实深度定义、两种像元中心、负对照、半精度、空集、越界和遮挡符号。[读取器](ranges.py)仅在显式指定 --fetch 时按需下载，串行请求精确的 HTTP 206 区间。目录和样本全部重取约 53.56 MB，本次复用了斜视目录，新增 46,195,722 B 归档内容。数据位于 local/stereo_validation。SHA-256 用于锁定首次取得的区间，另核对 ZIP 成员 CRC，未校验整档 MD5。[计算入口](audit.py)和[重投影](geometry.py)离线运行。不加 --verify 时生成到本地缓存，加上时比对提交的 CSV 和 JSON。CSV 取 9 位有效数字，汇总由原浮点结果计算，跨平台浮点末位差异可能使严格文本核验失败。
