# E020　EIMMARTA 双右推扫与几何支持

[水平交接](../eimmart_region/README.md) `b7c22a4` → [姿轨登记](PLAN.md) `b925fb4` → [官方历元补充](EPOCH.md) `d22a34c`。固定 M1098408548RC、M1098422839RC，2012-07-31 和 08-01，轨 14225、14227。原 13 轨 364 窗无删减。没有读科学像元、任何实测高度、地形、RDR、E014 包或预测。下面的高度均为人工输入或由人工视线反交产生的差异。

## 先看覆盖

[station_windows.csv](station_windows.csv) 与 next_orbit 同列，site 对应 [centers.csv](../eimmart_region/centers.csv) 的 window。零面 364 窗全部通过，两景中心的最小科学边界距离约 384.60 px，中心加四角最小 320.89 px。目录中心 65.623708°E、24.1179°N 在零面首景列坐标 −453.40 px，越出科学区域。它仅用于目录定位和固定失败探针。不得将其换成可见性更好的点。第一冻结站 `1168-543-3` 两景均在幅内。

| 双景几何门槛 | 零面通过窗 | 全部 89 节点通过窗 | 通过的窗×节点 / 32396 |
| --- | ---: | ---: | ---: |
| 中心，科学区内 | 364 | 49 | 25621 |
| 中心及四角，科学区内 | 364 | 34 | 24918 |
| 中心，严格 >64 px | 364 | 36 | 24908 |
| 中心及四角，严格 >64 px | 364 | 21 | 24171 |

- `windows_64_m` 是中心在两景均严格大于 64 px 的可见段，JSON 二维列表。`windows_0_m` 只要求科学区。按 250 m 节点找切换，再二分至 0.1 m 取通过一侧。500 m 对照的两个档位均 364/364 稳定。这轮每站各一段，64 px 中心各段交集端点约 −7199.77、+1854.31 m。二分精度只适用于已发现的切换。
- `center_mask_64` 和 `box_mask_64` 必须读成字符串。第 i 位对应 −11000 + 250i m，i 从 0 到 88。box 为同层中心与东南轴各 ±87 m 的四个球面角点合取，5 点在所有站共同通过 >64 px 的**离散节点**为 −6750 至 +1500 m，步长 250 m。相机经度东正，纬度北正，局部三轴为东、南、上。`s1,l1,s2,l2` 是零面全幅列、行，从 0 计像素中心。原生右头 5064×52224，科学区 `23.5 ≤ s < 5023.5`、`−0.5 ≤ l < 52223.5`，缩边取到四边最小距离严格大于 64。
- [逐轨摘要](station_summary.json) 及 [插值失败补报](corner_fallback.json)。这轮 364 窗均有零面行根，局部 ±245 行展开均通过，最大行偏移 173.331 px。三层五点两景共 10920 次精确对照，最大像素差 0.000369 px 以下。未发现未知窗。**五点和离散层不能证明块内连续位置、层间、遮挡、纹理和真实地形支持。** 以后遇失败保留原位原权，不从此处反推真实地面高程，更不能据此改包络、删站或选轨。

## 调用

无需缓存读取已发布的水平几何支持。把本树 `04_月球数据` 加入模块路径，直接调用以下接口。

```python
from eimmart_orbit.support import stations, support
row = stations()["1168-543-3"]
center_intervals_m, five_point_nodes_m = support(row, guard=64)
```

精确投影需要本工作树的本地忽略缓存和已核准的只读 spiceypy。运行目录为工作树根，空 CSPICE 池，一批站只开一次。支持 `PIDS`、`CACHE`、`world`、`esu`、`Grid`、`Lines`、`build`、`pair`、`project`、`envelope`。仅支持 `engine="cspice"`。给其他工作树调用时可把本树 `04_月球数据` 放到进程模块路径首位并从本树根运行。不会搜索其他 local 缓存。

```python
from eimmart_orbit import runtime as geom
lon, lat = float(row["lon_e_deg"]), float(row["lat_n_deg"])
with geom.pair() as cams:
    views = geom.project(cams, lon, lat, h_m=0.)
    lines = geom.build(None, cams, lon, lat, half=245)
    assert all(views[pid]["inside"] for pid in geom.PIDS)
```

`project` 每次对一处月固方向、一层求推扫行根，返回每景 sample、line、inside、reason。越界仍可能有有限坐标，需检查 inside。插值器只在打开期间使用。`local` 与 `lonlat` 沿用目录中心标准纬线和北正偏移，`Grid` 及四角则用站心东南上局部几何，不能混用。

## 姿轨和人工核验

[输入清单](inputs.csv) 中给出 [NAIF](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/index/checksum.tab)、[GRAIL SM25](https://pds-geosciences.wustl.edu/lro/lro-l-rss-1-tracking-v1/lrors_0001/data/spk/lro_sm_25_grgm900c_l600.lbl)、PDS 标签地址与散列。两景均为 −X，平台中行速度单位向量 X 分量分别约 −0.999456、−0.999475，使用原生读出次序。固定 MOON_ME_DE421、半径 1737400 m、同一 ET 的几何状态，PDS3 曝光 0.422933 ms，沿用项目的 1.0045 行时系数与 1024 行预卷，行周期 424.8361985 μs。主组合全行时段连续覆盖，最近平台 CK 端点余量超过 3496 s。UTC、SCLK 两端最大差 0.236、0.0126 ms 以下。

[geometry.json](geometry.json) 与 [geometry_samples.csv](geometry_samples.csv) 保留各组合每景 5 行×3 列的球交、正反投影及每组合 10 位置×11 层的结果。首站四周 ±1024、±2048 m 各四角与目录中心、首站固定。主组合 110 个探针中 38 个双景通过。30 条光线对 CSPICE sincpt 最大差 6.79×10⁻¹⁰ m，回投最大 0.000139 px，探针交会最大闭合 0.000032 m。全站零面交会最大闭合 0.000044 m，夹角中位 25.545°。四个原生坐标各自独立单位方差下，局部线性化径向标准差中位 4.588 m。此量不含系统偏差，也不等于实际精度。

| 每次只改一个因素 | 共同双景探针数 | 单景状态组合变化数 | 最大偏移 px | 主组合人工像点换模型反交的径向差中位 m |
| --- | ---: | ---: | ---: | ---: |
| 主组合 GRAIL SM25、平台 v02、右头 v07、PDS3 | 38 | — | — | — |
| 常规 SPK | 38 | 11 | 112.2503 | +20.7669 |
| 平台 v01 | 38 | 0 | 6.8635 | +15.7540 |
| XML 曝光时长 | 38 | 0 | 0.0411 | −0.0017 |
| 右头 v06 | 38 | 0 | 0 | 约 0 |

常规 SPK 在两景各 51 条采样行的相机位置最大差达 91.01 m，平台 v01 最大姿态差约 9.23 角秒。即使反投影内部闭合很小，真实绝对配准仍不受此保证。主组合预先固定，禁止据真实影像或观测相符程度选择控制。

## 核验边界与复算

- [传输记录摘要](transfer.json) 共 52 次请求，串行最短间隔 1.5523 s，成功响应体 123584030 字节，累计预算记账 128220688 字节，含目录核查、长度探测、重复请求和逐次 65536 字节预留。两景只读取 XML 和 4 个 206 标签范围。9 个同名通用内核按本树 next_orbit 已登记 SHA-256 复用。PDS RSS 的 SM25 记录本次 SHA-256 并核对标签与实际 SPK 覆盖，未获得独立整文件 MD5。
- 这两天没有 E014 使用的 v09 仪器 CK，采用查明时段后预先指定的 v07 及 v06。跨日平台 CK 两个完整 v02 文件超出预算。按 [segments.json](segments.json) 原始字节范围，对 v02 和 v01 各取两段完整 CK3 数组，每段 100000 条，重取核对一致。CSPICE ckw03 重装到本地缓存，核对整段每个数值字、时间、端点和对象。NAIF 完整核及平台标签核对档案 MD5，**平台核只验证了指定段，不能声称整文件已验**。第二次请求与第一次同源。读取 v01 时包含满摘要后的空终止记录，按前向、反向指针和尾地址严格核实后纳入，未更换文件或时间。各组合用原数组归一化四元数做独立旋转向量插值，51 行×两景对 ckgp 元素差小于 10⁻¹⁴，原始四元数范数差保留在 geometry.json。
- 几何代码经 [contract.py](contract.py) 只复用既有工程的通用定义及冻结规则。需保留 Git 对象 `b7c22a4` 与 `50a371f`。本机离线命令如下。`support.py` 可单独运行，无需内核。`inputs.py` 核对本次原始账本和完整缓存，不可用异时新请求伪造原账本。`audit.py` 和 `sites.py` 默认逐文件比对，`--create` 只用于空输出首次生成。`acquire.py` 是联网准备入口，日常复算不调用它。

```powershell
Set-Location -LiteralPath 'E:\毕业设计\lunar-gs\local\worktrees\12'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS=$env:BLIS_NUM_THREADS='1'
$env:PYTHONPATH='E:\毕业设计\lunar-gs\local\pkg\Lib\site-packages'
foreach ($name in @('support','inputs','audit','sites')) {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python "04_月球数据/eimmart_orbit/$name.py"
    if ($LASTEXITCODE -ne 0) { throw "核验失败 $name" }
}
```
