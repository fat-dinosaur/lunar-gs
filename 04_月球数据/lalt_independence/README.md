# E007｜Kaguya LALT 与 LROC 双左的独立性和发布边界

**结论**　2008 年 SELENE 月面激光测高时间序列（LALT TS）与 2013 年 LRO 两景 NAC-L 分属不同任务、不同传感器，可以做跨任务外部一致性检查。**三次过境均无法认证各自落在单一定轨弧内**。尚无证据表明 LROC 的控制网使用了这三天的激光点，也没有足以排除所有共同控制的履历。不能据此宣称三条独立定轨弧、独立绝对真值或无偏高程精度。若主检验预先要求同弧，当前判据未通过，不以时间邻近代替。

核查对象为 `NAC_IFPASP_52909N137022_1`、`SLN-L-LALT-4-TOPO-LGT-TS-V2.0` 和 `LRO-L-LROC-3-CDR-V1.0`。核查日为 2026-12-26。仅核对公开文档、标签、轨道元数据及文献，无科学观测列、真实影像、地形、预测或精度结果参与。

## 1　三天能证明什么

下表以 E007 已选轨道时间键为准。UTC 是发射时刻，行号沿用项目索引。每段行号逐一递增，UTC 严格递增。末列按相邻间隔恰为 1 s 分段，数字表示行数。

| 日期与 DARTS 原标签 | 首末行 | 起止 UTC | 行数 | 间隔数，依次为 1 / 2 / 3 s | 连续 1 s 段 |
|---|---|---|---:|---|---|
| [2008-03-12](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080312/data/LALT_LGT_TS_20080312.lbl) | 47475–47527 | 14:28:59.940–14:29:52.940 | 53 | 51 / 1 / 0 | 24、29 |
| [2008-03-26](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080326/data/LALT_LGT_TS_20080326.lbl) | 16923–16970 | 05:34:07.109–05:34:57.109 | 48 | 45 / 1 / 1 | 20、7、21 |
| [2008-06-29](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080629/data/LALT_LGT_TS_20080629.lbl) | 70366–70418 | 21:29:34.921–21:30:27.921 | 53 | 51 / 1 / 0 | 30、23 |

154 行给出 151 个日内相邻间隔。其中 147 个精确为 1 s，另 4 个更长。七个连续采样段只描述时序。间隔变长的原因未知，不能直接判为漏发、停机或换弧。反过来，即使两行相差 1 s，定轨批次边界也可能落在中间。

三份官方标签各 9039 字节，与本地标签逐字节相同。第 7、17–18、23、35–47 行及全部 13 列定义仅给出产品版本 `2.0`、日文件起止 `UNK`、解算方法和字段，没有圈号、定轨弧号、实际 SPK 文件名或换弧表。日名、连续行号、相同圈号乃至 SPK 时间覆盖都不能单独证明共用一组定轨参数。

## 2　SELENE 的两种候选轨道解

[DARTS TS 产品页](https://darts.isas.jaxa.jp/en/datasets/darts:sln-l-lalt-4-topo-lgt-ts-v2.0/)说明，TS 由主星位置、姿态和经峰高修正的测距解算，已做 TI 到 UT 转换。[Araki 等，2013，摘要](https://doi.org/10.1016/j.asr.2013.02.018)说明 Ver. 2 更新了基于 Kaguya 和历史跟踪的重力模型及准直器位置。产品页的 2017 为归档发布年。[LALT 格式手册 §3，印刷页 11–12](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080312/document/LALT_Format_en_V01.pdf)中 `SGM100g` 和 `NAOJ_RISE_MAIN_ORBIT_SGM100g…` 属于 2008-01-05 的旧示例，不能填入本次三份标签。

[JAXA SPICE 原档 spkinfo.txt，Kernel File Details](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-spice-6-v1.0/slnsp_1000/data/spk/spkinfo.txt) 明列以下处理。两解日期范围都覆盖这三天。目录第 66–68 行的新版优先规则指导用核，无法追溯某批旧 TS 实际采用的核。

| 公开轨道解 | 定轨与地形控制 | 对三次过境的意义 |
|---|---|---|
| [`SEL_M_071020_081226_SGMI_05.BSP`](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-spice-6-v1.0/slnsp_1000/data/spk/SEL_M_071020_081226_SGMI_05.lbl)，说明第 79–125 行 | SGM100i。双程测距和多普勒、经 Rstar 的四程跟踪、Rstar/Vstar 间 VLBI。2008 年 1、3 月另用激光交叉点，2 月停用。 | 若采用该解，两个 3 月过境有同月 LALT 自交约束的可能，未见 6 月列入。不能据此认定某一行参加拟合。三天均在 7 月 23 日前，典型弧长约 12 h，卸载角动量时切弧，有间断。 |
| [`SEL_M_071020_090610_SGMH_02.BSP`](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-spice-6-v1.0/slnsp_1000/data/spk/SEL_M_071020_090610_SGMH_02.lbl)，说明第 128–160、182–199 行 | 当时为 DE421、SGM100h。轨道解只用双程跟踪，四程跟踪用于重力场估计。卸载时估计经验加速度。 | 典型弧长 2 日。三次均避开清单中的变轨缺口，附近的缺口为 3 月 29–30 日、5 月 24 日、7 月 16 日。普通弧在时间上相接仍可有状态跳变。 |

[Goossens 等，2009，§I、§IV.B](https://pgda.gsfc.nasa.gov/data/astrodyn2009_goossens.pdf)讨论的是 LALT 轨迹自交对定轨的约束，试验中的 1 月分弧不能外推到这三天。[NASA PGDA 第 74 号产品](https://pgda.gsfc.nasa.gov/products/74)和[扩展任务论文表 3、§3.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7243822/)确实记载了用 GRAIL 和 SLDEM2015、极区 LOLA 地形直接约束 Kaguya 的重定轨。该 [DIRALT 核](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-spice-6-v1.0/slnsp_1000/data/spk/)从 2008-10-30 才开始，三天都在主任务内，不能套用该依赖。SLDEM2015 中的 SELENE 数据来自地形相机 TC，单凭同一任务名不能推断用了 LALT。尚未找到本批 TS 用 LOLA、LROC 或 DEM 配准的正面证据。

**认证需要补齐的证据**　取得本版 TS 的生产清单，绑定每日实际 SPK、姿态核、时钟转换版本及其校验值。由生产方给出 UTC 到定轨批次、边界和重叠弧选用规则，核对整段及时间不确定度没有跨界。DARTS 两个候选 BSP 的目录头范围请求均返回 HTTP 200，未读响应体。即使有 SPK 插值段名，仍需它与定轨批次的对应关系。现有资料既不能合并三日为一弧，也不能保证每一天内部同弧。

## 3　双左像对与 LOLA、地形控制的关系

两景均为 2013-02-16 NAC-L CDR v1.9，按 UTC 计。[M1115627847LC](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/LROLRC_1014/DATA/ESM/2013047/NAC/M1115627847LC.xml) 为第 16640 圈 04:23:00.618–04:23:59.512，[M1115656261LC](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/LROLRC_1014/DATA/ESM/2013047/NAC/M1115656261LC.xml) 为第 16644 圈 12:16:34.251–12:17:33.145。圈号只属于 LRO。以下按 E007 轨道计划和输入清单审计，不确认未读的执行记录。

| 层次 | 可核实的约束及证据 | 不能推出的结论 |
|---|---|---|
| 主轨道 | [RSS 标签第 11、21–34 行](https://pds-geosciences.wustl.edu/lro/lro-l-rss-1-tracking-v1/lrors_0001/data/spk/lro_es_05_grgm900c_l600.lbl)及 `lro_es_05_grgm900c_l600.bsp` 注释第 47–52、92–110、136–142 行。轨道进入 LOLA 产品。总述提到多普勒、测距、LOLA 交叉点，版本 01 明述交叉点，版本 05 仅明确 GRGM900C 截至 600 阶。 | 由团队名称、产品流向或总述判定这两个时刻使用或未使用某批激光点。 |
| 定轨方法沿革 | [Mazarico 等，NASA 作者稿](https://ntrs.nasa.gov/api/citations/20180007208/downloads/20180007208.pdf?attachment=true#page=11) §3.2、§4.2、§4.4、§5.1，印刷页 11、14、18–21。作者称 GRAIL 时代停止用 LOLA 交叉点定轨，介绍了无线电解及向 LROC 共享的方式。用 LOLA 地形计算食影与辐射压，另试验用 LOLA/SLDEM2015 直接约束轨道，两者用途不同。 | 把方法试验、动力学建模或旧版总述当作本版逐弧观测清单。文献更支持以无线电跟踪定轨，实际逐弧输入未证。 |
| 指向与外方位 | [平台 CK 目录](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/ck/)中 `lrosc_2013042_2013052_v02.bc` 注释第 52 行、`lrolc_2013031_2013060_v08.bc` 第 59、138–146 行对应 047 日 MOC42 和 SOC31，后者描述 NAC 像对指向偏差随太阳 β 角和轨道纬度的局部回归。[LROC IK v20](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/ik/lro_lroc_v20.ti) 第 357–366 行明确用到 LOLA/GRAIL 定轨、WAC GLD100、地面控制点和正射影像配准。 | 认定两景误差独立，或据全局标定历史断定本区有局地束平差。 |
| 进一步追溯 | [Scholten 等，2012，段落 11、正射初值说明、段落 24](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2011JE003926)记载 GLD100 使用过含交叉约束的 LOLA 团队轨道和格网化 LOLA 正射初值，另有对比验证。 | 由此反推 SELENE 的这三天 LALT 是其控制点。相机链的 LOLA 历史不等于两任务共用这批观测。 |

可做的最强**敏感性对照**是固定双左、样本、权重和全部算法，分别只替换为 [FDF 的 `lrorg_2012350_2013074_v01.bsp`](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/spk/)（注释第 110 行）或 XML 行时，两者均已列入轨道计划。单换轨道仍共享 CK、IK、控制历史与月固系。只报告变化，不能按保留结果选优。本审计没有运行投影或精度比较。

## 4　时钟与径向高度

- **SELENE**　日标签第 40–70 行规定 `TI` 为发射时的主星内部计时，`UT` 为发射 UTC，不能当作接收时刻或再加往返光时。[时钟说明](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-spice-6-v1.0/slnsp_1000/data/sclk/sclkinfo.txt)第 15–30、35–44 行给出 SCLK 与 ET 转换资料。[SEL_M_V01.TSC](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-spice-6-v1.0/slnsp_1000/data/sclk/SEL_M_V01.TSC) 头部第 36–49 行说明地面站光时、站偏移、名义 6 h 抽稀及 2022-03-07 的 `SCLK01_OFFSETS_131` 修订。6 h 不是定轨弧长。未见 TS 与该时钟核版本的绑定，未重算 TI、校验复位或推定时间精度。
- **LRO**　两景 PDS3 和 XML 中预卷、起止的 UTC 和 SCLK 计数逐一相同。[LRO SCLK](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/sclk/lro_clkcor_2026259_v00.tsc)第 81–89 行规定小计数单位 1/65536 s。轨道清单另列 `naif0012.tls`。双左主方案用 PDS3 行曝光时长 1.122667 ms，XML 为 1.1226666666666667 ms。依 [USGS IAK v05](https://asc-isisdata.s3.us-west-2.amazonaws.com/usgs_data/lro/kernels/iak/lro_instrumentAddendum_v05.ti) 第 24–32 行，若固定首行，仅计时长差，末行累积差为 `52223 × 1.0045 × |Δms| × 1000 ≈ 17.486 µs`。此数不含时钟校准误差。若从预卷起算须另核对 1024 行项，避免对已校正的起始计时重复加算。两任务各自解算历元，无需对齐两次观测的绝对时刻。
- **基准**　日标签第 40–47、72–105 行规定月球质心、DE421、平均地球方向与平均极轴系 ME、东经、参考球半径 1737.4 km。`ELEVATION` 已是相对球面的公里数，`h_TS = 1000 × ELEVATION`，不再减半径、改正量程或重复加发射准直器偏心。`F9.3` 规定 1 m 末位，不能推定米级精度。若逐值就近舍入，仅此项的两点差最坏达 1 m。
- **转换**　E007 计划为 `MOON_ME_DE421` 与 1,737,400 m。[月固系 FK](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/fk/moon_080317.tf) 第 541–551、578–588 行给出 ME 别名及相对主轴系 PA 的固定旋转。若局部坐标为米，锚点 `r₀` 在月固系，局部基矩阵为 `B`，应用 `h_NAC = ‖r₀ + B·(x,y,z)ᵀ‖ − 1737400`。切平面 z 不能直接作径向高。名义参考相容，TS 所用姿态、月球定向核版本、固体潮及其他改正是否按同一约定落实仍未知。

设两任务在同一位置的高程误差为 X、Y，二者的差异方差为 `Var(X) + Var(Y) − 2 Cov(X,Y)`。即使时序样本很多，共用双左和同一基准也无法由差异本身分离两端误差或估出协方差。

若单点残差近似为 `eᵢ = b + aᵢ + ∇hᵢ·δxᵢ + fᵢ + εᵢ`，其中 b 为共同零点，a 为时变轨姿项，δx 为相对错位，f 为光斑支持差异，则两点作差只必然消去共同 b。时差会经沿轨速度转为错位，坡度变化会让相同错位产生不同高差误差。差分仍有跨弧跳变、量化、光斑和共用端点相关性。若协议允许，147 个相邻 1 s 对仅作按日分组的探索性检查，不跨长间隔，不由此增加独立样本数，不用这三天拟合偏移或追改检验。

## 5　发布边界与署名

适用链为 [DARTS 本产品页的 Data Distribution、Copyright Holder、License 和 Request for using this data](https://darts.isas.jaxa.jp/en/datasets/darts:sln-l-lalt-4-topo-lgt-ts-v2.0/) → [ISAS 数据政策 §3、§6 英文](https://www.isas.jaxa.jp/en/researchers/data-policy/)及[日文 §6 第 1–3 项](https://www.isas.jaxa.jp/researchers/data-policy/)。该页直接指向含日文件 `.TAB` 与 `.lbl` 的 PDS3 目录，并列 JAXA 和 ISAS 为权利人。§3 覆盖元数据，§6 原文为 “They may be copied, forwarded or modified.” 原则上允许免费商用和非商用、复制、传输和加工。须标明 **ISAS/JAXA**，依要求追加致谢，并说明做了哪些修改。政策自述与 CC BY 4.0 兼容，不能据此标为 CC0 或将混合数据整体改授仓库代码许可。[DARTS FAQ](https://darts.isas.jaxa.jp/en/faq) 也保留第三方限制的例外。

| 拟发布内容 | 审查结论与做法 |
|---|---|
| 论文、不可逐点还原的分组统计、方法和复算脚本 | 可依上述规则复用。列出数据源、产品 ID、版本、日期、筛选及聚合方法。图表或派生文件随附出处与改动说明。单样本分组或可逆残差仍按逐点资料审查。 |
| 原 TS 日档、逐点摘录、转码表、带行键的逐点观测或可还原值 | 属于复制、传输或加工，现行通则原则允许，未发现本产品独有的禁止再分发条款。公开前复核具体文件和第三方权利，保留原声明及标签，附产品与政策链接、署名、所选字段、删改、单位和加工说明。混入 LROC、其他底图或第三方数据须另查各自条款。项目尚封存的材料不随本审计发布，优先给出官方入口与本地重建方法。 |

所查日标签及产品页没有独立的逐点授权书。旧 SELENE 帮助页未取得可核文本，无法排除档外附加条件。以上针对本产品现行公开规则，不向其他任务或未公开数据外推。产品页请作者在发表后反馈文献信息，未见以事先审批为条件的表述。致谢示例中的 TC 应替换为实际使用的 LALT。

> 本文使用 ISAS/JAXA 经 DARTS 发布的 SELENE (KAGUYA) LALT 月面地形时间序列 V2.0。感谢 LALT 团队与 SELENE Data Archive 提供资料。SELENE 由日本宇宙航空研究开发机构 JAXA 研制并运行。本审计从三日既有轨道元数据提取行号和发射时刻，按日汇总采样间隔并核对产品标签。

## 6　离线复核

在含 E007 元数据缓存的项目中，以仓库根目录为工作目录，在 conda `py312` 中运行。独立工作树若只有审计文件，可将末尾的点替换成持有元数据与缓存的项目根目录。

```powershell
python -B "04_月球数据/lalt_independence/trace.py" .
```

[脚本](trace.py)读取 `04_月球数据/lalt_orbit` 的 `plan.json`、`inputs.csv` 和 `track_windows.csv` 前三列日期、行号、UTC，对照 `lalt_sites/passages.csv` 的首选区时间摘要。另需项目 `local` 下 `lalt_sites` 的三份标签、`lalt_orbit` 的两景标签和四份核、`orbit` 的时钟与标定文本。[汇总基线](metadata.json)中 `od_arc_id: null` 表示无法认证。加 `--emit` 仅向标准输出打印汇总。

脚本对标签及选定文本核复算 SHA-256。四份二进制核只按 [NAIF DAF 结构](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/daf.html)读取文件头和注释，整核散列转录自已有清单，未重算，未读轨道状态或姿态样本。离线通过只表示所查元数据与基线一致，不构成独立性、同弧性、位置或精度认证。
