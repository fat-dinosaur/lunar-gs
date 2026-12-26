# Kaguya LALT 跨任务候选与交接

**建议先检查北纬 52.91°、东经 137.02° 一带的两幅 LC 标定影像。** 同一半幅组合内，按公开足迹内缩 0.3 km 后有三日分别 53、53、48 条实际经纬度记录。选取一个约 3.9 km × 24 km 的小窗，仍有 15、14、13 条。影像与测高取自不同任务。这里确认的是几何覆盖和产品可获取性，未读取任何真实影像像素，未提取测高、量程或质量值。

## 第一选择

[CDR 左幅 M1115627847LC 标签](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1014/DATA/ESM/2013047/NAC/M1115627847LC.xml)与[左幅 M1115656261LC 标签](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1014/DATA/ESM/2013047/NAC/M1115656261LC.xml)对应 2013-02-16 轨道 16640、16644。两景入射角为 55.17° 与 56.48°，出射角为 19.09° 与 9.10°。均取同一相机的两个不同时刻，避免把同次左右半幅当成立体基线。标定标签可读，二进制影像 HEAD 返回 200 且宣告支持字节区间，长度均为 528,929,736 B。没有验证实际有效行、裁幅、姿态核、光照遮挡或真实像素。

局部原点为全月索引 NAC_IFPASP_52909N137022_1 的中心 137.021959°E、52.908868°N，距两处排除中心中的最近者约 893 km。该点是目录中心，不是目标窗中心。采用半径 1737.4 km 的局部等距圆柱近似，x 东、y 北，x=R cos(纬度原点) Δ经度，y=R Δ纬度，角差用弧度。建议先交接 x∈[−5.6,−1.7] km、y∈[−12,12] km 的窗口，经度 136.715740°E 至 136.929000°E，纬度 52.513133°N 至 53.304603°N。窗口是在核查坐标后建议的工程裁区，未参与预先排名。

| Kaguya UTC 日期与标签 | 内缩 0.3 km 点数 | 内缩 1 km | 内缩 2 km | 建议窗点数 | 建议窗表内行号 | 窗内最小边距 km |
|---|---:|---:|---:|---:|---|---:|
| [2008-03-12](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080312/data/LALT_LGT_TS_20080312.lbl) | 53 | 52 | 46 | 15 | 47494–47508 | 3.184 |
| [2008-06-29](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080629/data/LALT_LGT_TS_20080629.lbl) | 53 | 48 | 30 | 14 | 70386–70399 | 2.114 |
| [2008-03-26](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080326/data/LALT_LGT_TS_20080326.lbl) | 48 | 41 | 32 | 13 | 16942–16954 | 2.155 |

行号在文件首个 162 字节头记录之后从 1 开始。窗口整体距 ODE 交集边界最少约 1.48 km，表末列为窗内坐标本身到该边界的距离。三轨与中心纬线相交处的 x 约为 −3.485、−2.498、−4.935 km，最近两轨约隔 0.99 km。全弧段沿轨点间距中位数约 1.55 至 1.56 km，个别间隔达 4.65 km。核对图像推扫几何时，应逐点投影再按两景实际有效区重新计数，不能把这一窗口直接当作有保证的影像重叠率。

## 低纬选择

[右幅 M1152990481RC](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1019/DATA/ESM/2014114/NAC/M1152990481RC.xml)与[右幅 M1153004717RC](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1019/DATA/ESM/2014114/NAC/M1153004717RC.xml)对应 2014-04-24 轨道 21894、21896，入射角 54.67° 与 52.65°，出射角 16.30° 与 18.66°。两景 XML 已核对，影像仅检查 HEAD，均为 200 且支持字节区间。目录中心为 187.070043°E、5.031936°S，排名第 3，距较近排除中心约 2683 km。第 2 名偏北，保留在排名表，未核查逐点坐标。

| Kaguya UTC 日期 | 内缩 0.3 km 点数 | 内缩 1 km | 内缩 2 km | 小窗点数 | 小窗表内行号 |
|---|---:|---:|---:|---:|---|
| 2008-04-05 | 38 | 22 | 0 | 15 | 5823–5837 |
| 2008-01-27 | 37 | 36 | 25 | 16 | 65243–65258 |
| 2008-03-22 | 34 | 34 | 22 | 16 | 33432–33447 |

小窗相对其目录中心 x∈[−5.2,−2.1] km、y∈[−12,12] km，矩形整体最小边距仅约 0.36 km。1 月与 3 月的弧段在中心纬线横向只相隔约 0.14 km。即使日期不同，空间重复性仍强，且 4 月这条在内缩 2 km 时完全丢失。因此保留为低纬候选，先做严格行时几何检查。

## 证据和限制

- [预先约定](PROTOCOL.md) 60f49f7 → [锁定排序](LOCK.md) 2c5aed2 → [读取变更](READER.md)和列隔离单元测试 b73ad87 → [日期窗口记录](passages.csv)及[紧凑窗口](window.csv)。在每一日期上，选中交集内的坐标恰为一段按行号连续的记录，最大相邻 UTC 间隔 3 s。并非每秒都成功记录。六个过境的最大间距详见日期表。
- [ODE LALT 产品说明](https://ode.rsl.wustl.edu/moon2/pagehelp/Content/Missions_Instruments/KAGUYA%20%28SELENE%29/LALT/Calibrated_Data.htm)和 [JAXA DARTS 数据集](https://darts.isas.jaxa.jp/en/datasets/darts%3Asln-l-lalt-4-topo-lgt-ts-v2.0)核实版本为 SLN-L-LALT-4-TOPO-LGT-TS-V2.0。[JAXA 任务介绍](https://www.kaguya.jaxa.jp/en/equipment/lalt_e.htm)给出脉冲标称频率 1 Hz。ODE 返回全部 168 个日产品并逐一核对 [JAXA 日期目录](https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/)。核对日期为 2026-12-25 UTC。
- 全月双景目录只使用 [transfer/catalog.py](../transfer/catalog.py) 所对应的 NAC_IFPASP_DEMS.dbf 的 5 个允许字段。仅用元数据排查，未读取任何高程产品。预估日期调度加入了宽松的任务时钟范围过滤，最终按 ODE 日期精查。核查 24 对中的 23 对有符合时段、光照和非空内缩交集的提名，[名次表](ranking.csv)列出各对最佳半幅组合。22 对存在两日以上单半幅的长轨迹潜力，20 对有三日潜力。初排引用的 ODE 轨迹并不等于逐行记录，该比例也不代表全月出现概率。
- 排位后的精确坐标使用 JAXA 日表中 ME 时间与经纬度字段。投影点与影像覆盖的关系统一按 ODE 的平面多边形估计，覆盖角点只有有限有效位，纬度变化也会影响局部尺度。内缩宽度是几何筛选条件，不代表已估计的定位精度。
- 仅有两个候选、每处三次过境。每轨可作为一个观测群组报告，不能把邻近光斑视为独立验证样本。不同任务有利于隔离数据来源，但并不排除共享参考系、轨道控制及外部控制点产生的相关误差。要作独立测高检查，须另行冻结月面基准、空间匹配半径、配准策略、质量剔除与评分协议，检查影像及核的控制来源。暂未判断任何一个光斑的高程可用性。
- 元数据成功响应正文合计 76,865,834 B，日表二进制 75,276,540 B，合计 152,142,374 B。另预留 13 MB 覆盖首次区间请求被拒读的可能传输，未超过总预算 300 MB。HEAD 仅检查文件可达性。数据请求串行，未推送原始文件。

## 本地交接与复核

本工作树 local/lalt_sites/utxy.csv 共 263 行坐标，不含测高、量程或质量字段。rank=1 对应第一选择，rank=3 对应低纬选择。文件 local/lalt_sites/fine.json 的 ranked[0] 与 ranked[2] 分别含两个候选的角点、日期、相机编号和内缩多边形。影像标签在同目录下按产品编号加 .xml。隔离目录 local/lalt_raw 只存原始二进制及散列，不得将其作为普通文本读取。缓存不在 Git。

从工作树根目录用 PowerShell 7 复核。已缓存时不必重新获取数据；无缓存时优先阅读读取边界，原始数据不随仓库分发。元数据来源路径和字段筛选见 [ODE 日目录](lalt_index.py)、[粗筛](screen.py)、[精查](nac.py)、[标签核对](headers.py)，后续摘要核验依赖已缓存输入。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath '04_月球数据/lalt_sites').Path
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run --no-capture-output -n py312 python -m pytest -q -p no:cacheprovider 04_月球数据/lalt_sites/test_restricted.py
& $conda run --no-capture-output -n py312 python 04_月球数据/lalt_sites/rank.py
& $conda run --no-capture-output -n py312 python 04_月球数据/lalt_sites/passages.py
& $conda run --no-capture-output -n py312 python 04_月球数据/lalt_sites/window.py
~~~
