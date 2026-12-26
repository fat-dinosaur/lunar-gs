# Apollo 11 哪些测高点能检查原生 NAC 反演

**合并后更正**　[整轨暴露审计](留出审计.md)发现 10942 轨的其他 13 点已用于偏差诊断。下文三轨仅指能被影像覆盖。除去同轨暴露后只剩两轨，未达到预定门槛。

**首选西侧的辉夜号激光测高，另用南侧三条 LOLA 轨复核。** 2011 年的两幅左相机全景能容纳 9 个跨任务光斑的主检查范围。它们来自同一次过境，只支持约 40 m 尺度的局部高程检查。若只重建现用的 512 行双右条带，这 9 点全部不可用。南带在双右有 255 点，只有一轨。要覆盖三轨还要重建双左。

这次测的是检查机会。没有计算保留点高差，没有把 9 个点当作 9 条独立轨迹，也没有给模型打分。西侧已看过日表与投影，南侧此前已评过 DTM，不能将它们称为未见盲测。

[冻结协议 A11-H1](protocol.md) · [分区参数](split.json) · [汇总与键摘要](coverage.json) · [LALT 逐点覆盖](lalt.csv) · [原图裁块](crops.csv) · [LOLA 逐轨清单](lola_tracks.csv) · [复算程序](support.py) · [轻量复核](verify.py)

## 西带的跨任务观测

2026-12-25 UTC 用 [NASA ODE 足迹查询](https://oderest.rsl.wustl.edu/live2/?query=products&target=moon&results=cm&ihid=SLN&iid=LALT&pt=LALTTS&minlat=0.31&maxlat=1.24&westernlon=23.37&easternlon=23.51&loc=f)在原框命中一个产品。逐行读取 [JAXA DARTS 日表](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080307/data/LALT_LGT_TS_20080307.TAB)和[原始标签](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080307/data/LALT_LGT_TS_20080307.lbl)，在 78,434 条数据中找到 17 点。产品号为 `LALT_LGT_TS_20080307`，版本 2.0。即使服务后来增补资料，本清单仍固定这一日。

- **定位**取表头后的第 39732–39748 条，1 起算，0 基字节偏移为条号乘 162。2008-03-07 12:08:00.895 至 12:08:17.895 UTC，向北过境，15.895 秒缺一条，不插值。23.372550°–23.381037°E、0.339227°–1.206549°N。表中未给圈号，用产品号与这段 UTC 标记一个过境。中心沿轨通常相距约 1.55 km。
- **来源**见 [DARTS V2 数据说明](https://darts.isas.jaxa.jp/en/datasets/darts%3Asln-l-lalt-4-topo-lgt-ts-v2.0)及 [NAOJ 仪器与定轨说明](https://www.miz.nao.ac.jp/rise/en/node/21.html)。数据来自辉夜号主星激光回波、地面多普勒定轨、星敏姿态与仪器安装参数。输出高程已考虑回波峰值修正。标签规定 UTC 发射时间、DE421 ME 月固坐标及 1737.4 km 参考球。读取第 59–67 字节的高程（km），月心半径为 1737400 m 加高程乘 1000，不再加量程改正。
- **独立到哪一步** 2008 年的回波早于 LRO 任务，观测平台、传感器及测距事件不同。[Araki 等的 V2 处理说明](https://www.sciencedirect.com/science/article/pii/S0273117713001245)提到更新了月球重力场和准直器位置，重力场利用辉夜号与既往月球任务轨道资料。未找到该日的完整定轨弧段、交叉点调整或协方差清单，不能据此排除所有基准相关误差。与 NAC 共用 DE421 ME。若上游采用了辉夜号控制网或共享地形先验，须逐项追溯。辉夜号地形相机 TC 与激光高度计 LALT 也不可混为同一传感器。

## 为什么 17 个中心只保留 9 个

按[逐行推扫相机](../orbit/pushbroom.py)与精化轨道计算，17 点都位于四幅左相机科学列内，四幅右相机均不覆盖。对每一场景只用原生 CDR 及其标定有效性检查，不引入 DTM、差值掩膜或跨年拟合改正。所有 17 点均保留在表中。

| 足印与水平定位假设 | 2011 年双左通过点 | 2013 年双左通过点 |
|---|---:|---:|
| 均匀光斑，零余量 | 15 | 17 |
| 等二阶矩高斯，3σ，零余量 | 15 | 17 |
| **主筛，等矩高斯 3σ 加 50 m** | **9** | **16** |
| 同上，定位余量增至 100 m | 2 | 13 |
| 将直径视为半高全宽，3σ 加 50 m | 6 | 15 |

以量程乘发散全角估算短轴直径，LALT 用 0.4 mrad，LOLA 用 [NASA 仪器说明的 100 μrad](https://ntrs.nasa.gov/api/citations/20220014571/downloads/Barker.topographic.presentation%20UPDATED.pdf#page=3)。将短轴除以测点到航天器的方向与当地径向夹角余弦，估计水平切面长轴 D。西带 D 为 40.296–40.384 m。用长轴圆包住椭圆，均匀圆盘沿单轴的方差为 D²/16，故等矩高斯的 σ 取 D/4。3σ 加 50 m 的半径约为 80.2 m。这里检查点扩散函数（PSF）的取样范围，未标定真实光斑能量分布、坡面回波时延和成像系统的响应。50 m 和 100 m 均为压力测试，不能作为该版数据的定位误差界。

以支持域外接正方形在等半径球上的中心、四角及四个边中点作投影，取像素外包框，各方向外扩 4 px。要求整框都在科学列与全幅行内，且所有 DN ≥ −32752。另要求地面支持域不跨分区线。九点离散投影近似局部曲边，尚未检验地形遮挡、阴影、纹理及真实平差误差。更宽的实际匹配窗口需另做覆盖检查。通过门槛只说明有数据可试。定位余量变化已足以让西带低于 8 点的工程下限。

- [逐点表](lalt.csv)的 `*_LC_bits` 从左到右对应 M150361817LC、M150368601LC、M1129340193LC、M1129347305LC，1 表示该影像通过。按字符串读，保留前导零。`*_geo` 为地理边界检查，`*_ok11/13` 为相应年度双左再与地理检查取交。主筛 39732–39740 可用，39741–39748 在 M150361817LC 西缘不足，最后一点还越出地理边界。2013 年不能替补 2011 年缺点。
- [裁块表](crops.csv)用固定球高 −2100、−1900、−1700 m 和固定 90 m 地面半宽独立计算，取并集后裁到科学列。行列从零起算，右端不含。它供冻结后批量反演所有窗口，不能把 `support` 列喂给训练或选模。先按同一规则预测全部，再按清单审查。该范围允许外接框裁边，不能保证每个高程都完整覆盖。双景实测高度投影本身会泄露高程，故不发布它们作同名点。

## 南带及开发区

按 [60 个窗口的固定范围](../altimetry/manifest.csv)重新校验标签和二进制片段并解出 38,825 个有效光斑。沿用[质量位规则](../altimetry/README.md)，不读取此前的 DTM 高差列。按 [RDR 格式](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/label/lolardr.fmt)第 9–16 字节两个小端无符号整数解出 TT J2000 秒与 32 位分秒，再用内核转换成 UTC。轨 5729 实测跨入次日，用文件起始日会记早一天。2011 年按双左或双右成对核查，LOLA 的等矩高斯 3σ 半径外加 10 m，另留 4 px。清单按整轨和地面位置共同隔离，不按高度残差筛点。

| 用途 | 有点轨数 | 地理筛后光斑 | 双左 | 双右 | 通过光斑 | 发射帧 |
|---|---:|---:|---:|---:|---:|---:|
| 拟合与调参，可不用高程 | 5 | 939 | 234 | 705 | 939 | 192 |
| 查错，归入开发集 | 7 | 1565 | 259 | 1277 | 1536 | 319 |
| 南带低离轴保留 | 3 | 617 | 362 | 255 | 617 | 156 |

| 南带轨与组合 | 命中 UTC | 经度范围 °E | 帧 / 光斑 |
|---|---|---|---:|
| 1383 双左 | 2009-10-15 15:08:32.910–34.732 | 23.395285–23.396930 | 52 / 104 |
| 5729 双左 | 2010-09-22 00:37:57.388–59.245 | 23.408724–23.410683 | 53 / 258 |
| 10942 双右 | 2011-11-05 09:34:35.627–37.412 | 23.494301–23.495735 | 51 / 255 |

另两条锁定轨 3469、5555 未通过南带空间筛选。[轨表](lola_tracks.csv)保留所有命中原始框的轨道，`raw_spots` 指通过 RDR 质量筛选的框内数量，`min/max_major_m` 和 `first/last_utc` 取全框。`first/last_key` 是支持域通过后的首末记录号与光斑号，中间允许缺失。此前的 [10942 轨四条带交集](../orbit/results/lola_strips.json)位于开发区纬度，按本规则连同该轨其他位置一律不得用于拟合。全轨共享控制误差，帧内多点也不独立。统一按[冻结协议](protocol.md)的角色与失效条件执行。

## 三份地形产品的控制链

下表对照[产品清单及散列](../apollo11/manifest.json)中的 README、原标签与 PDS4 外部标签。日期分别是地形文件、项目说明和质量图的时间，不能互换。观测时间与轨次另按[原图清单](../imagery/manifest.csv)核对，每项均用 L/R。

| 产品 | 影像与日期、轨次 | 地形标签 / 项目说明 / 质量图日期 | 对 2011 年原生 NAC 重建的用途 |
|---|---|---|---|
| [A · APOLLO11](https://data.lroc.im-ldi.com/lroc/view_rdr/NAC_DTM_APOLLO11) v1.9 | M150361817、M150368601，2011-01-22，7293/7294 | 2012-09-14 / 2012-09-17 / 2020-10-10 | 同源工艺对照。以 7 条 LOLA 轨作控制，RMS 1.81 m。未列轨号、点号或当时的 RDR 版本。 |
| [B · 00775N023427_1](https://data.lroc.im-ldi.com/lroc/view_rdr/NAC_IFPASP_00775N023427_1) v1.0 | 同 A | 2022-10-24 / 2023-10-17 / 2026-05-28 | 同源工艺对照。预投影与姿态、高程校正涉及 LOLA。 |
| [C · 00674N023417_1](https://data.lroc.im-ldi.com/lroc/view_rdr/NAC_IFPASP_00674N023417_1) v1.0 | M1129340193、M1129347305，2013-07-24，18569/18570 | 2022-10-24 / 2023-10-17 / 2026-05-28 | 异轨产品一致性。若使用 2013 年源图、同名点或由其拟合的改正，另有共享输入。 |

B、C 的说明引用 [Barker 等的融合地形](https://doi.org/10.1016/j.icarus.2015.07.039)，写明约 118 m/px 的 LOLA 参考格网。[Schmedemann 等的算法说明](https://zenodo.org/records/15469684/files/ELS_2025_Schmedemann_ea_v2.pdf)还提到用 LOLA 校正绝对高度、滚转和俯仰。它说明流程用途，不能据此确定两次处理实际选取的控制点。下列两份覆盖本区的 PDS 标签给出相同的 **118.4505876 m/px**。文献线索支持优先怀疑第一种，但单靠格距不能锁定产品。

- [SLDEM2015 256，V2.0](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/sldem2015/tiles/float_img/sldem2015_256_0n_60n_000_120_float.lbl)使用截至 2013-07-18 的 LOLA 和辉夜号 TC，标签给出 GRGM900B，2015-09-15 生成。其中 TC 是地形相机，不能据此断言使用了同星的 LALT 激光点。
- [LDEM 256，V4.0](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_256_00n_90n_000_180.lbl)使用截至 2016-11-29 的 LOLA 和 GRGM900C 定轨，2019-06-03 生成。两者都覆盖本批有效 LOLA 测量的时间。时间交集表明控制重叠有可能，不能证明某一点实际入网。

[逐轨清单](lola_tracks.csv)的 21 条命中轨全在 2009-08-08 至 2011-12-02 采集，均早于 A 的生成。它们的 RDR 为 V1.04，在 2014-07-21 至 24 日重处理，SPK 名均含 GRGM900C_L600。后来的高程解并没有新增测距事件。[LOLA RDR 说明](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=LRO-L-LOLA-3-RDR-V1.0)列有轨道间调整，[精化星历说明](https://pds-geosciences.wustl.edu/lro/lro-l-rss-1-tracking-v1/lrors_0001/data/spk/lro_es_10_grgm900c_l600.xml)指出这种星历也用于 LOLA 产品。两条 2011 年成像轨的 RDR 与 NAC 几何使用相同任务阶段和重力场系列，文件名不足以证明内核逐字节相同。排除成像轨仍不能消去相关系统误差。

- **后来是否重测** 本次复算了[原先选定的 60 个窗口](../altimetry/windows.csv)，包括 37 个 2013 年及以后窗口，后者无通过质量筛选的框内点。没有穷尽 2012 年或全任务。[Mazarico 等](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1002/2013GL059085)解释了 2011 年末改轨后，低纬有效回波较少的物理原因。若日后取得晚于产品封存的有效回波，能排除这些回波直接用于当时的制作，仍须检查重制、共同定轨与训练泄漏。
- **着陆点反射器** [JPL 的 DE421 ME 解](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/fk/satellites/de421_lunar_ephemeris_and_orientation.pdf#page=11)是设施坐标。[既有几何工作](../orbit/README.md)已用它预测原图位置。设施高度和当地裸地有差异，单点可作定位诊断，不充当独立裸地曲面样本。

## 复核方法

在工作树根目录使用 PowerShell 7。第一项只需标准库。第二项可选，复核三套地形产品的标签、说明和图像源。第三项按原始二进制、18 个内核和 8 景 IMG 散列重算，并逐项比较四份轻量记录。使用[几何组环境](../orbit/复算说明.md)和 [NAC 全幅](../imagery/README.md)、[LOLA 片段](../altimetry/README.md)缓存。离线核查无需下载原始资料。

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$src = '04_月球数据/independence'
$cache = Join-Path $PWD 'local'
& $conda run --no-capture-output -n py312 python -B "$src/verify.py"
& $conda run --no-capture-output -n py312 python -B "$src/verify.py" --products "$cache/a11"
# 如果 SpiceyPy 在项目依赖目录，只为本次进程加入导入路径
$env:PYTHONPATH = Join-Path $cache 'pkg/Lib/site-packages'
& $conda run --no-capture-output -n py312 python -B "$src/support.py" --cache $cache
```

`support.py` 默认只联网读取 JAXA 日表与标签（共 12,715,509 字节，校验 SHA-256，不落盘），已保存两文件时加 `--jaxa-dir` 指定其目录即可离线。可选 `--ids local/roles.csv` 在本地新建角色与光斑键表，`no_pair` 为几何未通过。输出键摘要来自按角色、轨、记录、光斑和组合排序的紧凑 JSON。`--write` 会重建本目录四份轻量结果，只用于明确的记录更新。全量复算与轻量检查均已通过。另将 10942 改作拟合、破坏一位左景覆盖、将裁块起列改为 39 的内存反例均被拒绝。

本次资料核验截至 2026-12-25 UTC。感谢 JAXA 运营的 SELENE（辉夜号）任务、LALT 团队及 DARTS 提供的公开数据。NAC、LOLA 和定轨资料来自 NASA、LROC、LOLA、NAIF 与 PDS 团队。仓库保留衍生的覆盖统计、定位索引和代码，不包含原始日表、测高真值列或原图。
