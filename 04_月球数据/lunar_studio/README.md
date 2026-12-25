# 月面外部基准核验

**这对相机在三组光照下看的是同一片地形。** 固定左图，只换右图的光照，立体匹配通过筛选的位置从 981 个减至 176 或 335 个。三种组合都能给出深度的 86 个位置上，换光照后仍有 84 或 79 个位置的深度误差超过参考值的 10%。这是一次**仿真针孔相机、无训练、单场景**的故障诊断。测量量是相机光轴深度，未测试高斯模型或真实月面绝对高程精度。

[输入与配置](protocol.json) · [实测结果](summary.json) · [读取与相机](sample.py) · [立体匹配](stereo.py) · [评价与复算](benchmark.py) · [合成测试](test_benchmark.py)

## 可否直接复现 LNEM

2026-12-25 UTC 核验。[Lee 等，CVPR 2026 项目页](https://viewlab-group.github.io/LNEM/)称公开了 Lunar Studio 和 LNEM，列出推扫影像经校正、跨轨平差后导出的逐行姿态与深度。该页的 Code 链接指向[官方仓库，当日 main](https://github.com/viewlab-group/LNEM/tree/011fdce337f0a9889b31fd488a2b4d057d870a40)。根目录仅见 docs 和 README，README 仍预告将来发布代码，[Releases](https://github.com/viewlab-group/LNEM/releases) 为空。本次未从这条作者发布链找到可匿名下载、附明确许可的成套图像、逐行几何、参考点和评测脚本。未据此断言所有渠道均未发布。NASA 公开的 NAC 原始产品也不能直接恢复作者的平差结果与监督划分。

可以引用作者分数作背景。[正文式 8–9](https://openaccess.thecvf.com/content/CVPR2026/papers/Lee_LNEM_Lunar_Neural_Elevation_Model_CVPR_2026_paper.pdf#page=6)和[补充表 A5](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Lee_LNEM_Lunar_Neural_CVPR_2026_supplemental.pdf#page=3)中，Lacus Mortis Pit 的 LNEM 匹配 21 个 LOLA 点，高程 RMSE 为 10.228 m，移除同批残差的中位数后为 2.025 m。ASP 只匹配 6 点。比较时须复用相同输入、相机、深度先验、检查点和掩膜，单列原始误差、去偏误差与覆盖。SLDEM 参与几何初始化，应追溯其与 LOLA 的重用关系。下文不与这些分数排名。另见[文献审查](../../03_参考文献/重点综述与技术路线矩阵.md)。

## 公开样例与复算

选用 Grethen、Gasparini、Morin、Lebreton、Marti 和 Sanchez Gestido 的 [StereoLunar 数据集，2026-07-02](https://doi.org/10.5281/zenodo.21133765)，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[原论文，ICCV Workshops 2025](https://openaccess.thecvf.com/content/ICCV2025W/3D-VAST/papers/Grethen_Adapting_Stereo_Vision_From_Objects_To_3D_Lunar_Surface_Reconstruction_ICCVW_2025_paper.pdf)使用月面地形和物理渲染生成下降序列。相机和稠密深度独立于本地匹配器，图像和参考深度则来自同一次模拟。本次提取首个斜视几何组，读取灰度、转换深度并另组跨光照配对，输出自算统计。未使用作者权重或代码，未复现论文的训练集、测试集或全场评测。

在仓库根目录用 PowerShell 7 运行。实测环境为 Python 3.12.13、NumPy 1.26.4、SciPy 1.17.1、OpenCV 4.13.0、pytest 9.0.3。OpenCV 需带 OpenEXR 解码器。

~~~powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$dir = '04_月球数据/lunar_studio'
& $conda run --no-capture-output -n py312 python -B -m pytest -q -p no:cacheprovider $dir
& $conda run --no-capture-output -n py312 python -B "$dir/benchmark.py" --fetch --verify
& $conda run --no-capture-output -n py312 python -B "$dir/benchmark.py" --verify
~~~

- 首条只用合成数据。第二条按需匿名读取 *oblique.zip* 的两个 HTTP 区间，分别为 1,219,672 B 的样例和 7,361,944 B 的目录及尾部。合计约 8.58 MB，缓存在仓库根的 *local/lunar_studio/*。服务端未按区间返回、长度或 SHA-256 不符时中止。未下载 4.19 GB 全档，未验全档 MD5。区间 SHA-256 为本次获取后记录，复算还检查 ZIP 成员 CRC。
- 第三条离线检查输入、脚本与评价模块的散列和全部结果。自写脚本只按白名单在内存读取 JPG、EXR 和禁用 pickle 的 NPZ。去掉 *--verify* 可输出严格 JSON，加 *--save-arrays* 可在本机生成 *diagnostics.npz*，含左图坐标、参考 Z、筛选前后各组预测。提交的统计文件不含原始样例。
- 同一几何组的三对按 A、B、C 编号，左/右图依次是 00000/00001、00002/00003、00004/00005。解压后的左右 NPZ 与 EXR 在三次照明间逐字节相同，6 张 JPG 互异。组内不能拆入训练和测试。只有一组独立几何，1024 个位置也不构成 1024 个独立场景。

## 先核对深度定义

[数据说明](https://zenodo.org/records/21133765/files/ReadMe.txt?download=1)将 EXR 描述为 32 位视线距离。本样例实际头部为单通道 Y，[OpenEXR 像素类型 1 代表 HALF](https://openexr.com/en/latest/OpenEXRFileLayout.html)，虽可解码为 float32，原量化级距仍为左图 1–8 m、右图 2–8 m。两台相机为 512 × 512 像素，焦距 618.039 px，主点 (256, 256) px，基线 714.650 m，旋转行列式近 1。NPZ 实测字段为 *intrinsics* 与 *cam2world*。

取零起点列行坐标 (u,v)，偏移 s 取 0 或 0.5 px。令 q = K⁻¹(u+s,v+s,1)ᵀ。若存光轴深度，世界点为 C + Z Rq。若存视线距离，世界点为 C + d Rq / ‖Rq‖。用另一台相机投影，双线性采样其 EXR，比对该假设下的深度绝对残差，再投回原图。仅比较四种假设均能采样的源像元。未因误差大或可能遮挡再删点。

| EXR 假设与像元偏移 | 左→右中位残差 (m) | 右→左中位残差 (m) |
|---|---:|---:|
| 视线距离，0 | 28.842 | 27.066 |
| 视线距离，0.5 | 29.829 | 27.886 |
| 光轴 Z，0 | 1.177 | 1.210 |
| 光轴 Z，0.5 | **0.824** | **0.844** |

两方向共同像元分别为 255,737 和 181,008，各自从 262,144 个源像元开始。最后一行的往返像素中位残差为 0.0144 和 0.0115 px。本样例采用这一解释。这个量是双视图自洽程度，含量化、遮挡、投影与插值效应。不能据此承诺亚米精度或外推整套数据。

## 再比较立体匹配

采用针孔平面扫描。左图行列均从 8 到 504，每 16 px 取一点，固定 32 × 32 个中心。每个 11 × 11 px 窗口假设局部光轴深度相同，在相机名义高度的 0.3–6 倍内均匀搜索 513 个逆深度，约覆盖 993–19,862 m。匹配器只接收相机、影像和配置。太阳位置未从这些 NPZ 中取得，不推断具体角度。

每一候选要求右图完整窗口在框内且双侧灰度标准差至少 3 DN。记录零均值归一化相关系数最高的离散解。筛选要求峰值处在可插值的内部、相关系数至少 0.60、相对相距至少 3 个档位的次峰高出至少 0.02，且抛物线峰值曲率为负。缺测填 NaN，不估计额外尺度、平移或偏置。[项目评价接口](../../06_实验与结果/protocols/评价接口.md)按预测减参考计误差，覆盖分母固定在 1024。下表为筛选后结果，各对照内仅在共同位置计算误差。

| 对照 | 左右光照 | 通过位置数 | 共同数 | Z 绝对误差中位数 (m) | Z RMSE (m) | 相对绝对误差超过 10% 的共同点数 |
|---|---|---:|---:|---:|---:|---:|
| 左右同照明 | AA | 981 | 905 | 12.68 | 238.19 | 2 |
| | BB | 936 | 905 | 10.73 | 261.87 | 1 |
| | CC | 984 | 905 | 11.04 | 283.06 | 1 |
| 左图固定 A | AA | 981 | 86 | 6.63 | 806.95 | 2 |
| | AB | 176 | 86 | 1295.84 | 3268.14 | 84 |
| | AC | 335 | 86 | 1285.04 | 3411.79 | 79 |

同一次 AA 匹配在两行得到不同误差，原因是共同位置发生了变化。*summary.json* 的 *raw_z_m* 和 *screened_z_m* 分别保留离散解与筛选后结果，*own* 仅用于检查选择偏差。附带的 *common_radial_m* 假设世界原点在月心，按 ‖P‖ − 1,737,400 m 计算同一射线两点的径向差。[USGS 的参考球约定](https://psdi.astrogeology.usgs.gov/moon/standards/data_standards/)仅用于名义高度与此诊断。样例未确认真实月固坐标实现，沿同一射线移动也改变水平位置，故未将该差值称为同一平面位置的 DEM 高程误差。

## 为什么同照明的 RMSE 仍很大

同照明共同 905 点中的 (56,24) 在参考中心深度处能投到右图，整块窗口却越过右图左边界。该处三对的 Z 绝对误差依次为 7,092、7,799、8,468 m。看到这个失败点后追加了两项敏感性分析，均保留在 *post_hoc*，未覆盖原结果。

- *oracle_center_z* 用参考中心深度投影平面窗口四角，同照明共同位置只减少这一个，三组 RMSE 变为 34.01、37.08、29.67 m。这个诊断用到了答案，不能用作匹配筛选。
- *full_search_fov* 仅用相机与搜索上下界，要求两端平面四角都在右图内且在相机前方。透视除法分母为正时，整个搜索区间也满足。1024 个位置剩 810 个符合边界条件，同照明共同数降至 736，三组 RMSE 为 36.34、39.31、30.44 m。固定左图的三种组合仍有 63 个共同点，误差超参考 10% 的分别为 0、61、58 个。边界筛选牺牲覆盖，也无法解决大部分跨照明误配。

若将此检查接给其他重建器，先固定样例和边界策略，再在相同左图射线上输出光轴 Z 与有效掩膜，所有方法一起调用 *compare_surfaces*。切勿把这组已检查过的几何重新命名为盲测集。
