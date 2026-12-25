# LOLA RDR 字段与校正核查

核查日 2026-12-26。只对照公开格式、说明和标签。下面两个 RDR XML 是跨年代的**格式样本**，与待测轨段不建立对应关系。没有读取二进制记录。以 [PDS Geosciences 数据入口](https://pds-geosciences.wustl.edu/missions/lro/lola.htm)、[RDR SIS 2.6，2016-03-11](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/document/rdrsis.pdf) §2.1、§2.3.1、§2.4.3 及附录和实际标签交叉核对。方法选择见 [E008 盲测约定](README.md)。

## 1. 先认版本，再认字节

| 公开标签或结构 | 实查元数据 | 读者需要防止的误用 |
|---|---|---|
| [旧 LBL](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_rdr/lro_co/lolardr_091940157.lbl) 及其 [LOLARDR.FMT](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/label/lolardr.fmt) | PDS3，66 列，软件 5.0。FMT 第 43–63 行第 3 列为 8 B 内两个 4 B 无符号整数 | 不可读作一个双精度浮点数。第 316–322 行 RANGE_2 为无符号且未列缺码，第 424–431 行 RANGE_3 为有符号且缺码 −1 |
| [A · 091940157.xml](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_rdr/lro_co/lolardr_091940157.xml) | PDS4，产品 V1.04，程序 5.0，STCF 为 APID005_2009194_0001436。列出 DE421、FDF29、GRGM900C L600 和 moc42 | TT 整秒和小数拆为第 3、4 字段，五路 Range 均为无符号，缺码均为全 1 |
| [B · 262181104.xml](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_rdr/lro_es_169/lolardr_262181104.xml) | PDS4，产品 V1.0，程序 5.16，STCF 为 APID005_2026216_0074451。列出 DE421、FDF29 和 moc42，未见 GRGM 名称 | 标签未列某核不能单独证明处理时未用它。核清单也不说明实际装载优先级 |

A、B 的 PDS4 `version_id` 都是 1.0，信息模型 1.17.0.0。逐项比对 `Table_Binary`，偏移 0，单记录 256 B，67 字段，0 组。67 项字段号、名称、位置、长度、类型、单位、文字说明和 38 个缺测常量一致。**同布局不代表同一轨道解**。每个实际产品须单独锁定 LIDVID、卷/阶段、处理日期、产品与程序版本、标签和配套文件摘要、STCF、时钟/姿态/轨道/月固核、发布勘误。字典不符就隔离，禁止套用本表继续解码。

## 2. PDS4 二进制布局

以下均为**从 1 起算的字节位置**，小端。S4、U4、U2 依次为 4 B 有符号、4 B 无符号、2 B 无符号。I = −2147483648，U = 4294967295，W = 65535。先比原码再变换，横线表示标签未声明缺码，不代表一定有效。标签说明中的隐含比例只应用一次。

| 字节起点 | 字段 | 类型 / 缺码 | 物理意义与处理 |
|---|---|---|---|
| 1，5 | MET_Seconds，Subseconds | S4 / −1，U4 / — | 航天器数据单元 1 PPS 的 MET 秒和发射的 MET 秒内小数。发射约在小帧 T0 后 9.4872 ms，未检出发射会填 T0，有时间不保证有回波 |
| 9，13 | Transmit_Time，Transmit_Time_Fractional_Seconds | U4，U4 / — | 星上发射 TT（TDT），J2000 起算的整秒和 32 位秒小数。纪元偏移已加 |
| 17，21 | Laser_Energy，Transmit_Width | S4 / −1 | 发射能量 nJ、发射脉宽 ps，共用一组 |
| 25，29 | Scaled_Spacecraft_Longitude，Scaled_Spacecraft_Latitude | S4 / I | 航天器质心月固经纬度，原码乘 10⁻⁷ 度 |
| 33，37 | Spacecraft_Radius，Selenoid_Radius | U4 / U | 前者为航天器质心月心距，后者为光斑 1 处等位面半径，均为 mm |

对通道 c ∈ {1,2,3,4,5}，令 B = 41 + 40(c−1)，字段后缀 `_c` 换为对应数字。每组 10 项。字段 11–60 恰好覆盖第 41–240 字节。

| 字节起点 | 字段 | 类型 / 缺码 | 物理意义与处理 |
|---|---|---|---|
| B，B+4 | Longitude_c，Latitude_c | S4 / I | 斑心月心经纬度，乘 10⁻⁷ 度。东正，经度原范围 ±180°，纬度 ±90°，需要时经度模 360° |
| B+8 | Radius_c | S4 / −1 | 月心至斑心距离 mm，地形比较取此列 |
| B+12 | Range_c | U4 / U | 飞行时间 TOF 乘真空光速的一半，单位 mm。已含往返折半，不能再次除二 |
| B+16 | Pulse_c | S4 / −1 | 该通道阈值上的回波宽度 ps，未提供波形采样序列 |
| B+20 | Energy_c | U4 / — | 接收能量 zJ，即 10⁻²¹ J |
| B+24 | Background_c | U4 / — | 噪声计数窗口内的计数，含地球和月面事件以及能量测量干扰，不等于独立噪声方差 |
| B+28，B+32 | Threshold_c，Gain_c | U4 / — | 门限 nV，增益原码除以 10⁶ |
| B+36 | Shot_Flag_c | U4 / — | 每路独立判定，起点依次为 77、117、157、197、237 |

| 字节起点 | 字段 | 类型 / 缺码 | 物理意义与处理 |
|---|---|---|---|
| 241，243 | Off_Nadir_Angle，Emission_Angle | U2 / W | 天底至 1 号视轴、局地铅直至 1 号探测器的夹角，原码除 20000 得 rad |
| 245，247 | Solar_Incidence，Solar_Phase | U2 / W | 铅直至太阳、1 号视轴至太阳的夹角，同上。不是五个真实坡面的入射角 |
| 249 | Earth_Range | U4 / — | T0 至地球返回事件的秒小数，非月面距离 |
| 253，255 | Earth_Pulse，Earth_Energy | U2 / W | 地球脉宽 ps、能量 aJ，整组地球字段排除 |

相对时差按二进制秒小数构造整数 `ticks = (int(sec) << 32) + int(frac)`，先作差再除 2³²。依据是标签与 FMT 的 32 位秒小数，不能当作十进制微秒或 NAC SCLK 子计数。跨产品须再核时钟与间断。TT = TAI + 32.184 s，不能直接与 UTC 字符串、TDB/ET 或 MET 相减。需绝对对时再用匹配的 SPICE 时间核及时间转换，不把历史示例中的闰秒数写死，不再加 T0 延迟。[早期数据集说明](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/catalog/rdr_ds.cat) 第 108–123 行给出的 MET 至 UTC 相关约 ±3 ms 与内部飞行时间的纳秒精度是两件事。该文也说明处理过程使用 TDB，不能据此把已归档的 TT 字段直接标成 TDB。

月固框架为 DE421 的 Mean Earth/Polar Axis（ME），需明确 PA 至 ME 的变换。固定球半径 1,737,400 m。单点 `h = int(Radius_c)/1000 − 1737400` m，差分 `Δh_ij = (int(Radius_j) − int(Radius_i))/1000` m，先拓宽为有符号数。不要从斜距直接推高，不用质心距减斜距，不另减 Selenoid_Radius，不混用以等位面为零点的输出。

## 3. Shot_Flag 的判据

按 [FMT 第 242–271 行](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/label/lolardr.fmt) 和 A、B 的 `Shot_Flag_1` 说明，2–5 号沿用。最低位编号 0。

| 位 | 定义 | E008 预定处理 |
|---|---|---|
| 0 | 地面判断，置位表示未通过 | 最低字节任一位置位即拒绝 |
| 1、2，3、4 | 发射前沿、后沿，接收前沿、后沿异常 | 同上 |
| 5、6、7 | 发射能量无效、自动编辑、无 CK 指向 | 同上，包括看似仍有坐标的记录 |
| 8、9 | 接收、发射 RMU 相位，0 为 A，1 为 B | 留作分层，不能以整字非零为由删除 |
| 10、11 | TDC 状态无效，上一包飞行软件未捕获信号 | 10 必拒，11 主分析拒，另报只放宽 11 的敏感性 |
| 12–15 | 人工编辑原因，依次为高度异常、坡度异常、坏、奇异 | 主分析均拒。未必完整写入，缺位不能证明未编辑 |
| 16–31 | 无符号相对量程不确定性指示 | 单列频数与分层，不当作 m、概率、逆方差或绝对精度 |

规范底线检查 `(f & 0x00FF) == 0`，本项目更保守的主掩膜为 `(f & 0xFCFF) == 0`，仅放宽位 11 时用 `0xF4FF`。例如 `0x00010300` 可过主掩膜，`0x0400` 过最低字节但因 TDC 无效必须拒绝。保留所有位的重叠计数。坡度、高度编辑和暗弱回波会造成选择偏差，不能将保留集外推到陡坡与阴影。

若另用 [PDS 软件入口](https://pds-geosciences.wustl.edu/missions/lro/lola_software.htm) 的 [RDR2TAB 说明](https://imbrium.mit.edu/SOFTWARE/doc/HOWTO_USE_LOLA_SOFTWARE.TXT)，按 2.46 版第 141–161 行核对 A（所有探测器）、C（缺 CK）、F（地面判断）、M/N（人工与噪声/坡度编辑）、Q（人工与自动判断冲突）、W（无视其他标记输出奇异点）及 G（等位面）等选项。该版 M 与 N 默认一并检查。禁止默认认为工具筛选等价于上述位掩膜，禁止先展平、过滤后再按每五行重组。

## 4. 校正账本

| 处理环节 | 原始依据及版本 | E008 处置 |
|---|---|---|
| 通道固定延迟、前后沿、相位、脉冲不对称与幅度相关的时间游走 | [GSFC Calibration Document，Revision −2，2010-11-28](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/calib/calibrpt.pdf) §4.1.1–4.1.2、§5，[可检索公式](https://pds-geosciences.wustl.edu/lro/lro-l-lola-2-edr-v1/lrolol_0xxx/calib/calibrpt.htm) | 属于原始计时到校准测距的处理。RDR 直接用已定位 Radius，不重复扣光纤、电缆、TDC 或脉宽项。对残余通道差做敏感性分析，标签不能给出每发残差 |
| 传播与几何 | [RDR 数据集说明](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/catalog/rdr_ds.cat) 第 100–139、226–254 行，[几何说明](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/geometry/geominfo.txt) 第 26–41 行 | 已按发射、接收时刻状态、视轴、质心偏心、光行时相关几何、光行差和相对论时延定位。月面近真空用真空光速，不加地球对流层延迟，不重复旋转或补轨 |
| 热变形与指向 | [视轴文件](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/geometry/boresight.txt) 第 18–21、57–68 行，2014-06-16 修订，[Smith 等，2017，手稿 pp.6–7](https://ntrs.nasa.gov/api/citations/20160008718/downloads/20160008718.pdf#page=6)（[NASA 存档](https://ntrs.nasa.gov/citations/20160008718)） | 早期目录的未考虑热效应表述有时效性。2014 年 7 月起发布的修订几何采用昼夜分组，分界为太阳入射角 90°。不再套名义 −85500 视轴或换通道，仍须留出过渡段和残差 |
| 发射能量 | [发布说明](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/document/release_notes.txt) 第 63 次，校准报告 §6.1.2 勘误 | 公式采用计数减 12，历史软件减 8 导致约 +0.082 mJ，影响依赖发射能量的反射率。无需从半径、量程或脉宽扣此数 |
| 探测器与时钟 | 同一发布说明第 65、68 次，后者日期 2026-12-15 | 3 号探测器 2024-01-17 起异常，10 天后停止工作。第 65 次修复 ES_152 起的 STCF 问题。第 68 次重发 ES_158 补轨道缺口、ES_166 修订 AGS 时钟信息，5.16 为时钟更新，ES_158 用 5.15。不能把最新软件号或四通道状态倒推给全部年代 |

目录还说明 DE421 结合长期地月激光测距，早期解以交叉轨地形失配和跟踪数据联合约束短期指向及轨道，机动会分割动力学弧段。该历史流程不能直接套给全部重处理产品。即使本地完全隔离两轨，它们也可能通过共同交叉网共享误差。参见 [数据集说明第 125–139 行](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/catalog/rdr_ds.cat)。

## 5. 可追溯快照

以下为核查当日公开文件原始响应字节的 SHA-256。只列元数据和说明，不含观测文件摘要。后续若链接原位更新，应先比较版本与差异。

| 文件 | SHA-256 |
|---|---|
| 091940157.xml | `7625fe8bf3680b9da8ab6e5145f57458287ad627a514636b031a67f60a1c18b4` |
| 262181104.xml | `107e69a10c000c30d39cd1a7b40b5ed5058482335b0601994e205cbe59db4eb3` |
| 091940157.lbl | `9241e8ec8c6587d83e1b42de0660789bf8d7af0937e4981a33e98f68eb4fd1fd` |
| lolardr.fmt | `62855a2463d09e53a198cf06ccb22726d20ca5999a872da02bb93e290688505f` |
| release_notes.txt | `28d3c90d4b780aca5e0947360c5bf9708334eb73943c8ded8a39054758e61b7e` |
| rdr_ds.cat | `c9c7eb636df0365d88db917d3412040b2f5d57b58d911a34267baf40b2fbfeb4` |

另用 A、B 交叉计算结构指纹 `1b8b8e5b7642689e05ffe662d8f9aec7ba4478e2279f144a1615a65eff06d435`。按字段号排序，每行顺排「序号、字段名、1 基位置、字节数、PDS4 类型、标签单位、缺测原码」，以单一 ASCII 空格分隔，未给单位或缺码用 `-`。行间 LF，末尾无换行，UTF-8 后取 SHA-256。[合成自检](check_e008.py) 用独立写出的字典复算，不访问归档。指纹不覆盖描述文字、坐标框架或标定系数。
