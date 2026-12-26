# E008 月球车二区双右几何

[预案](plan.json) 提交于 23a2f66，沿用 [97 km 隔离约定](../lunokhod_sites/lock.json)。输入限于 LUNOKHOD2_2 的双右图像标签、任务页元数据、轨道与相机内核、冻结的站点标识、水平坐标和时间。未获取任何影像像元、地图栅格、激光记录或真实高程。下面的支持范围表示光学视场和扫描区间，地形遮挡、图像无效值与匹配成功率均未知。

## 接入新相机

从项目根目录运行。老版 [宽视场几何](../../05_算法代码/wide_stereo/geometry.py) 自带的 build 与 sites 仍指向 E007。调用本目录 [runtime.py](runtime.py) 的 build，传入同一份 Grid 和 Lines 类所在的模块。无需改写已有全局 PIDS 或交换模块。

```python
import sys
sys.path.insert(0, "04_月球数据")
from lunokhod_orbit import runtime as rr
sys.path.insert(0, "05_算法代码/wide_stereo")
import geometry as wide

with rr.pair() as cams:
    a = rr.project(cams, 30.88, 25.58, 0)
    b = rr.envelope(cams, 30.88, 25.58, [-8000, 0, 8000])
    first_view, second_view = rr.build(wide, cams, 30.88, 25.58)
    grid = first_view.grid
    pixel = first_view.project(grid.radial(0., 0.), 0.)
    p = rr.world(30.88, 25.58, 0.)
    c = cams[rr.PIDS[0]]
    s, l = c.project(p)
    assert c.inside(s, l)
    q = c.ray(s, l).intercept(rr.R)
```

两个视图均为 NAC 右探头。零基像元中心，原生 (列, 行) 顺序，无裁切、翻转、跨列合并或额外偏行。有效科学列中心 24…5023，连续支持 [23.5,5023.5) × [−0.5,52223.5)。c.project 对列越界会外推，务必调用 c.inside。高层 project 保留越界预测及原因，另检查近半球。pair 独占 CSPICE 池，退出即清空，不嵌套，也不跨上下文保存相机实例。

基准 MOON_ME_DE421，半径 1737400 m，东经、月心北纬、径向高度 m。局部正交基列为东、南、径向上，左手系。local 的第二参数为北距，标准纬线取目录中心纬度。宽视场 Grid 则使用各站标准纬线的等距圆柱坐标。对 [站点表](../lunokhod_sites/centers.csv) 的 87 m 角点检查使用每站球面指数映射，和局部等距圆柱近似分开计算。

## 来源与物理约定

- [两景索引](index.csv) 取自 [新区域相机表](../new_region/cameras.csv)。[首景任务页](https://data.lroc.im-ldi.com/lroc/view_lroc/LRO-L-LROC-3-CDR-V1.0/M1113965174RC) 和 [次景任务页](https://data.lroc.im-ldi.com/lroc/view_lroc/LRO-L-LROC-3-CDR-V1.0/M1113986482RC) 给出的名义像元尺度为 1.283、1.482 m。附带标签原始 5064 字节复用相机表同目录 raw 中各自 2048 字节 head 和 3016 字节 tail，拼接验证。PDS4 XML 与 PDS3 均指向 52224×5064、16 位小端 v1.9 CDR。每次启动都验证 [清单](inputs.csv) 的文件长度、SHA-256 和内核数量。
- 主解使用 [GRGM900C L600 ES04](https://pds-geosciences.wustl.edu/lro/lro-l-rss-1-tracking-v1/lrors_0001/data/spk/lro_es_04_grgm900c_l600.xml)、[平台 CK v02](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/ck/lrosc_2013021_2013032_v02.lbl) 和 [温度修正相机 CK v09](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/ck/lrolc_2012366_2013032_v09.lbl)。检查 -85、-85000 和 -85610 在首末曝光边界间的连续覆盖。光行时和光行差关闭。无内核缺失回退。
- [既有推扫模型](../orbit/pushbroom.py) 与 [IAK](https://asc-isisdata.s3.us-west-2.amazonaws.com/usgs_data/lro/kernels/iak/lro_instrumentAddendum_v05.ti) 给出行周期 0.849600 × 1.0045 = 0.8534232 ms。第 l 行中心从预卷 SCLK 起算 (1024.5+l) 个行周期。两个来源的曝光时长相同。首末曝光边界与标签 SCLK 最多差 0.0061 ms，与 UTC 最多差 0.421 ms。首末行中心与 UTC 最大差 0.848 ms，不能按中心强制对齐。右相机 f=701.57 mm，带符号列间距 −0.007 mm，一基光轴列 2496，畸变系数 1.83×10⁻⁵ mm⁻²。

|图像|轨道|首行中心 UTC|像元沿列、行的地面步长 m|入射、出射、相位角 °|
|---|---:|---|---|---|
|M1113965174RC|16406|2013-01-27 22:31:47.837167|1.290、1.282|48.811、6.989、55.230|
|M1113986482RC|16409|2013-01-28 04:26:55.034848|1.753、1.280|51.277、32.150、24.175|

列、行步长和太阳几何均取影像中央光线的参考球交点。两轨均沿机体 +X 飞行。列增朝东偏南，行增朝北偏东。负焦面间距不意味着反转原始行列。入射角与任务页差值均 <0.003°，出射角差值 <0.021°。第二景出射角较大，东西向拉伸明显。步长仅代表采样间隔。

## 合成几何复核

[对照报告](geometry.json) 包含每景姿态、覆盖余量、ESU 日照方向、行时与视角。[110 个几何样点](geometry_samples.csv) 保留全体失败。目录中心 30.737038°E、25.582527°N 在 h=0 的两景预测列分别为 −892.07、813.54，首景越界。固定探针 30.88°E、25.58°N 在 h=0 两景投影分别为 (2159.955,25962.417)、(3063.931,26261.582)，交会角 39.702°，基线 96.307 km，列对高度的导数为 −0.09810、+0.36094 px/m。

- 主模型 30 条独立球面检查光线的 SINCPT 差 <10⁻⁹ m，往返误差 <0.000063 px，双 CK 组合姿态元素差 <3×10⁻¹⁶。56 个双景有效合成点反算三维位置误差 <0.000045 m。它们核验同一内核下的实现一致性。
- 保持原始合成观测不变，仅改 [常规轨道](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/spk/lrorg_2012350_2013074_v01.lbl)，对应像点最多移动 109.98 px，反算径向差 +122.61 至 +140.97 m，射线间距最大 198.70 m。两景各取 51 个时刻，位置最大变化分别为 141.66 和 82.27 m。
- 仅改 [旧平台姿态 CK v01](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/ck/lrosc_2013021_2013032_v01.lbl)，两景姿态差最大分别为 10.91、17.35 角秒。投影最大变化 3.77 px，反算径向差 +6.22 至 +8.84 m。所有差值均为模型敏感性，不能解释为主模型绝对定位偏差或用于经验纠偏。

## 八轨 219 站的覆盖

[逐站结果](station_windows.csv) 的前六列来自 2a6b8a7 冻结的 [站点表](../lunokhod_sites/centers.csv)，读取并核验有序六列摘要。没有补选、删点、调整位置或代入观测值。UTC 字段仅标识站点，不参与 2013 年相机取时。按轨统计见 [汇总](station_summary.json)。

- 参考球零高时 219 个中心都落入双景，中心最小余量 336.84 px。计入每站东西、南北各 ±87 m 四个角时最小余量 284.62 px。交会角 38.85°–40.52°。中心局部东、南、上方向各 ±4 m 求两景四坐标对三维位移的雅可比矩阵。条件数 3.09–3.29，假设列行均独立且各有 1 px 标准差，局部 z 的线性标准差为 2.77–2.94 m。未计入系统偏差。
- 各站扫描 −11000 至 +11000 m，共 89 级。没有任何一个中心在所有高度都能双景成像。windows_0_m 为精确推扫中心在科学区内的扫描高度窗，windows_64_m 是向内留 64 px 后的结果。共同交集分别约为 [−3290.77,+899.11] 与 [−3104.37,+729.25] m。它们只表征几何支持，不能用来选点或作为地表先验。每站均应独立保留高度对应的有效掩膜。
- 高度步长 250 m。对检出的有效状态变化二分至 0.1 m 以内并取可行侧。以 500 m 子网格重复边界搜索均一致，仍可能漏掉窄于采样步长的窗或孔洞。center_n 表示中心支持的高度级数，box_n 要求中心与四角同级支持。五点有限检验没有证明格网内部连续覆盖。
- 逐站逐景以球面指数映射给出的五个固定位置测试 [宽视场代码](../../05_算法代码/wide_stereo/geometry.py) 的逐行插值，保留视场外的外推值做诊断。在两个高度端点和零高作 6570 次精确求根交叉检查，最大像面差 0.000373 px 内，边界判断一致。另对所有 219×89 个中心高度核验双景联合掩膜。line_min 和 line_max 为五点、89 级所有投影的原生行范围，包含列越界的外推诊断。相对各站零高中心行最大偏离 85.034 px。该范围未留匹配窗口、行偏和额外卷积所需边距。

## 离线复算

依赖项目 py312、NumPy、SciPy 和已有 local/pkg 中的 spiceypy。主解使用清单中 pool=orbit 的 10 个公共内核与 pool=local 的双景标签、3 个新内核。对照另需 pool=lalt_orbit 的常规 SPK 和 pool=local 的旧版平台 CK。若缺少新文件，[acquire.py](acquire.py) 串行分段读取 4 个新内核共 963457024 字节和标签至 local/lunokhod_orbit。原始 CDR 仅接受 HTTP 206 与精确 0–5063 字节，XML 明确首像元偏移 5064。任何哈希或覆盖异常均停止。

```powershell
$dir = '04_月球数据/lunokhod_orbit'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run --no-capture-output -n py312 python -B "$dir/test_runtime.py"
& $conda run --no-capture-output -n py312 python -B "$dir/audit.py" --verify
& $conda run --no-capture-output -n py312 python -B "$dir/sites.py" --verify
```

独立工作树可给三个命令追加 --shared 指向主仓根目录以复用公共内核和 c2f2c88 版 geometry.py。站点程序默认只取已提交结果的最初六列，可以用 --centers 指定原始中心元数据表。去掉 --verify 会生成新副本至 local/lunokhod_orbit。精确比较针对本机数值环境，跨平台可能有浮点尾数差异。
