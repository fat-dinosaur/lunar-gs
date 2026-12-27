# R160 · 同一候选球面上的两轨 NAC 纹理

**15 个定窗全部拒判。** 在固定中心窗，改变候选球面后，两轨亮暗结构看起来更接近。两套网格给出的相关却相差约 0.148。即使选取名义得分最高的窗，较低的相关也只有 0.842，低于登记门槛 0.96。图为 [E032](../../records/E032/) 的事后解释，沿用[原登记](../../protocols/E032_主选A.md)的全部分母和判据。

[中文 SVG](nac-a-zh.svg) · [英文 SVG](nac-a-en.svg) · [各图派生量](views.json) · [绘图与核查](plot32.py) · [75 组原表](../../records/E032/trials.csv)

![真实两轨的两组定窗。上排用参考球，下排用各窗名义得分最高的候选球。下方剖面对照两轨亮度，矩阵保留全部窗口与查询情景，最高分均低于门槛。](nac-a-zh.png)

### 图注与读法

**a、b** 两轨均为 2012 年 4 月 10 日的 LROC NAC 右相机观测。每对小图从左至右为 A1 和 A2。a 取登记序列的固定中心 $k=0$。b 在看过结果后按名义最高分选 $k=+2$，位于中心北侧 512 m。上排取 $h=0$，下排取各窗名义条件下第一个最高分标签。$h$ 指半径相对 1,737,400 m 的向外增量。**上下排共用投影坐标，改变球面会换取不同原生像元，不能把两排当作同一地物的前后变化。**

| 窗口 | 候选标签 h (m) | 两轨相关 r(7×7) | 两轨相关 r(6×6) | 较小值 S |
|---|---:|---:|---:|---:|
| 中心 | 0 | 0.00987 | −0.08254 | −0.08254 |
| 中心 | +515 | 0.74560 | 0.89348 | 0.74560 |
| 名义最强 | 0 | −0.13796 | −0.20608 | −0.20608 |
| 名义最强 | +509.5 | 0.84156 | 0.85205 | 0.84156 |

**c** 两侧短线标出下排每幅图的东西向中线。曲线是该行未截色的无量纲 I/F。可沿相同东向位置比较峰谷，左右两幅使用同一纵轴。照明、反射、阴影、坡度、视差和姿轨误差都可能影响对照，图中无法分别归因。重采样没有用真实地形做正射纠正，也没有得到实测高程。

**d、e** 定窗中心为东向 0 m、北向 $256k$ m。除名义条件外只将 A2 地面查询位置沿四个方向各移 2 m，逐行独立扫描。d 每格是该窗该情景的最大可评分 S，深色表示较高，显示至小数点后两位。e 的圆点为各行未舍入值的最大者，线段连接至 0.96 门槛。五行最高分均出现在 $k=+2$。

| A2 查询 | 搜索标签数 | 可评分数 | 最高 S | 首个最高分 h (m) | 通过窗 |
|---|---:|---:|---:|---:|---:|
| 名义 | 188,813 | 164,489 | 0.841560 | +509.5 | 0/15 |
| 东 2 m | 188,813 | 164,424 | 0.830129 | +505.5 | 0/15 |
| 西 2 m | 188,813 | 164,477 | 0.840295 | +517 | 0/15 |
| 北 2 m | 188,813 | 163,591 | 0.804027 | +509 | 0/15 |
| 南 2 m | 188,813 | 164,316 | 0.829343 | +523.5 | 0/15 |

在 944,065 个候选中，821,297 个可评分，122,768 个未过纹理门槛。两轨在 7×7 和 6×6 交错网格上的四份去均值均方根须全部达到 0.003，才取两组 Pearson 相关的较小值。75 条曲线均有可评分位置，88,618 个局部极大区间中达标数为零，首个失败原因均为 `no_sample_witness`。名义通过和五情景相容均为 0/15。无未知支持，锁定模型下的连续外包未留下可能达标的单元，详见[归档汇总](../../records/E032/summary.json)。

两轨由所有窗共享，窗口和情景不能当作独立重复。四个偏移只检验敏感性，不能择优替换名义配准，也不能从五个最高分标签的跨度推算测高误差。拒判限定于登记模型、搜索域与判据，不能据此排除当地的地形信息。

**English caption.** LROC NAC observations on trial spheres. **a,b**, A1 and A2 sampled at the fixed centre and at the window with the highest nominal score, selected post hoc. Rows show the reference sphere and each window’s first nominal maximizing radial label. The labels are hypotheses, with no measured heights. **c**, Dimensionless I/F along the marked east–west transects. Brightness depends on illumination. **d,e**, Maximum of the lower of the two grid correlations for every window and A2 query shift, and the gap from each row maximum to the acceptance threshold. None of the 75 combinations reached 0.96. PDS CDR data, NASA/GSFC/IM. Original resampling without terrain correction.

### 数据与使用说明

- 直接输入为 NASA PDS 的标定 CDR v1.9。[A1 M188670665RC 标签](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1011/DATA/SCI/2012101/NAC/M188670665RC.xml)对应轨道 12862，[A2 M188684964RC 标签](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1011/DATA/SCI/2012101/NAC/M188684964RC.xml)对应轨道 12864。[E032 回执](../../replication/E032/receipt.json)列出产品 URL、标签、文件头和指定行段散列。只核对两次分段读取的同一批字节，未重算整件产品 MD5。
- [LROC 官方使用与引用条款第 1、2 节](https://lroc.im-ldi.com/about/terms)将 PDS 渠道的数据产品列为公有领域，将网站精选图等另行规定。这里仅用 PDS 数据自绘，图内用许可的短署名 **NASA/GSFC/IM**，未采用网站成图，未分发原生影像。条款为官方一手来源，核对日期为 2026-12-27。
- 按该页科研引用清单列示 Robinson 等（2010，仪器概述，*Space Science Reviews* 150，81–124）、Humm 等（2015，NAC 在轨标定）、Mahanti 等（2015，WAC 在轨标定）、Speyerer 等（2012，几何标定，*ISPRS Archives* XXXIX-B4，511–516）及 Robinson（2010，NASA PDS，LRO-L-LROC-2-EDR-V1.0）。此处转列官方书目，未据其全文新增科学结论，图中不含 WAC 或 EDR 产品。


### 离线重绘与审查

在仓库根目录使用 PowerShell 7。核查公开记录只需第一条命令。后两条要求本地已有 E032 的受控回执、两种分段、标签及对应 A 期相机所需的已核验内核。默认在当前仓库读取，可另加 `--source-root` 指向具备相同源码和输入的仓库相对路径。脚本不提供下载选项，缺失或散列变化即停止。

```powershell
conda run --no-capture-output -n py312 python -B -I -X utf8 06_实验与结果/visuals/nac_a/plot32.py --records-only
conda run --no-capture-output -n py312 python -B -I -X utf8 06_实验与结果/visuals/nac_a/plot32.py
conda run --no-capture-output -n py312 python -B -I -X utf8 06_实验与结果/visuals/nac_a/plot32.py --check
```

1. 固定 [manifest](../../records/E032/manifest.json) 的 LF 归一化 SHA-256。核对其中的原表、汇总与[逐窗记录](../../replication/E032/windows/)，逐项比对 75 组数值、位移与判定。原表保留 12 位有效数字，制图使用逐窗记录的未舍入值。未重跑全域搜索。
2. 完整重绘调用 [scan32.inputs](../../../04_月球数据/primary_pilot/scan32.py) 核对回执和原计划，只用 [fetch32.getblock](../../../04_月球数据/primary_pilot/fetch32.py) 解码 $k=0,+2$ 的四个登记矩形，并核对各自打包散列。用原[投影](../../../04_月球数据/repeat_projection/forward.py)及[双线性插值](../../../04_月球数据/primary_reader/geometry.py)，要求全部正权邻点有效，保留 64 像元的几何边距。未移动中心或再配准。
3. 每幅图在东西、南北各 ±64 m 上按 0.5 m 间隔取样，包含端点共 257×257 个位置。该步长只用于展示，不能解释为空间分辨率。北在上、东在右。32 m 比例尺对应投影坐标窗宽的四分之一。从数组按[原始两组锚点](../../../04_月球数据/primary_screen/screen.py)抽样，重算相关与各网格较小 RMS，对照原算法的四次定点输出及两窗归档最高分，绝对差小于 $10^{-12}$。稠密显示与中线剖面均不参与打分。
4. 八图共享线性 0.02–0.08 灰度范围，显示范围按合并分布事后取整。528,392 个显示位置中，250 个低于下限，621 个高于上限。仅显示截色，计算使用完整精度。[派生量](views.json)保留各图的范围、均值、截色计数、锚点统计及数组摘要。摘要按北至南、每行西至东，将 I/F 乘 $10^9$ 后以 `numpy.rint` 取整，转成小端有符号 64 位整数，按行连续打包再计算 SHA-256。
5. `--check` 在内存重绘，解码中英文 SVG 的八幅栅格，逐像素核对方向、次序和灰度，逐字节比对两份 SVG、中文 PNG 和 JSON，文本仅统一换行。输出文件不含原始像元数组。正常绘制另在忽略目录 `build/` 产生英文印刷 PDF。相机源目录和原观测缓存均只读。

复核环境为 Windows、Python 3.12.13、NumPy 1.26.4、SciPy 1.17.1、SpiceyPy 8.4.0、Matplotlib 3.10.9、Pillow 12.2.0、psutil 7.2.2、Arial 与 Microsoft YaHei。脚本固定单核和单线程数学库。不同字体、版本和压缩库可能改变文件字节，宜先比对派生量。印刷尺寸为 183 × 204 mm，中文 PNG 为 2161 × 2409、300 dpi。PDF 已核纸面大小与字体嵌入。已在屏幕检查两种 SVG、中文预览、英文 PDF 缩印、灰度和绿色觉缺陷模拟，未做实体打样。
