# 首组双左 NAC 推扫几何

仅处理 2013-02-16 的 M1115627847LC、M1115656261LC，顺序固定。选区见 [排序记录](../lalt_sites/ranking.csv) 中的 NAC_IFPASP_52909N137022_1。见 [原预案](plan.json) 与 [轨迹补充预案](track_plan.json)。仅使用 PDS3 附带标签、XML、SPICE 内核及 154 个带时刻的经纬度。没有获取相机图像像元、真实高度或任何地图栅格。所有可见性均为光学视场加扫描范围的几何预测，地形遮挡、阴影、无效值及真实绝对定位误差仍未知。

## 决策所需的检查

- 目录中心 137.021959°E、52.908868°N，零高预测列为 5215.43、4720.28，首景越界。13 个预选高度只在 +2000 m 样点双景可见，不据此推断真实高度。
- 重叠探针 136.77°E、52.91°N，零高两景原生 (列, 行) 为 (2712.792, 26059.012)、(2028.425, 26190.894)，交会角 27.741°，基线 83.166 km。固定经纬时列对径向高度的导数为 −0.18395、+0.09046 px/m。探针与东、南各 ±1024 m 的 4 个角在 13 个高度都满足双景支持，±2048 m 角点部分失败。逐点见 [几何扫描](geometry_samples.csv)，含失败原因，导数只报告有效射线。
- 三条轨迹的 154 点在 h=0 都有双景且保留 64 px 边距。在 ±11 km 范围所有 89 个样点都满足的有 38 点，内缩 64 px 后为 37 点，均在 20080326。所有点的零高附近区间交集约为 [−2377.4,3423.5] m，内缩后约 [−1559.3,2858.3] m。此交集只描述视野，不能用于替代盲搜高度边界。
- [逐点区间](track_windows.csv) 的输入列来自首名交接表 utxy.csv 的 date、row、utc、lon_E、lat_N。按两景边界最小余量分 0 和 64 px 计算。250 m 采样，所有状态切换二分至 ≤0.1 m 后取可行侧，边界截在 ±11000 m。500 m 子网格复核均一致。窄于网格的可见窗、孔洞仍可能漏检。跨轨共用同一对相机，不作 154 个独立立体样本。

|锚点|内缩 64 px 的高度窗，m|零高交会角|最大通过的测试半径，m|
|---|---:|---:|---:|
|20080312/47500|−9575.07 至 11000|27.759°|32|
|20080629/70393|−6516.48 至 11000|27.804°|32|
|20080326/16948|−11000 至 11000|27.719°|32|

[局部模型](linearization.json) 按日期和原始行号索引。以零高点 P 为原点，B 的列为东、南、径向上，行列次序为 s1,l1,s2,l2。若 d 为局部三维位移，精确三维位置为 P+B d，仿射投影为 b+A d。A 由 ±4 m 中心差分取得。每档半径检查 8 方位及局部 z 为 −12、0、+12 m 的点，同时要求更小半径均通过。任一景像点欧氏差乘 1.25 超 0.1 px、伪逆恢复局部 z 的绝对误差乘 1.25 超 0.1 m 或有点越界均失败。32、64、128 m 分别通过 131、56、1 点。此检验只覆盖有限样点和小 z，不能外推到全球高程范围。全量逐点扫高应使用推扫方程。

[轨迹统计](track_summary.json) 中零高交会角 26.72°–28.84°，条件数 4.22–4.61。假设四个坐标独立、各 1 px 标准差，A 伪逆的第三行范数给出局部 z 标准差约 4.84–5.27 m。其倒数是消去东、南两个自由度后剩余的高度灵敏度。此项不含匹配歧义、系统误差与轨道姿态不确定性。

## 原生坐标与时钟

- [相机实现](runtime.py) 固定调用 [既有推扫模型](../orbit/pushbroom.py)。月固系 MOON_ME_DE421，月心经纬，东经为正，参考球半径 1737400 m。world 参数顺序为经度、纬度、径向高程。local 使用与目录筛选一致的等距圆柱坐标，x 东、y 北，标准纬线始终是目录中心纬度。若需要在其他纬度设标准纬线，请按新纬线转换经纬后调用 world。esu 为左手正交基，和 [跨区几何模块](../transfer_orbit/geometry.py) 一致。
- 采样值均为零基像元中心。未合并、未翻转 CDR v1.9，52224 行、5064 列。左景科学列中心 40…5039，连续列区间 [39.5,5039.5)，行区间 [−0.5,52223.5)。两轨沿机体 +X 飞行，图中央列向东、行向北递增。两景每列 (东,南) 位移约 (1.873,0.019)、(1.705,0.123) m，每行约 (−0.002,−1.624)、(0.111,−1.620) m。切勿继承上一测区列向西的断言。
- 两景附带标签曝光码 92，行码 51。依据 [LROC SIS](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DOCUMENT/LROCSIS.PDF#page=29) 与 [IAK v05](https://asc-isisdata.s3.us-west-2.amazonaws.com/usgs_data/lro/kernels/iak/lro_instrumentAddendum_v05.ti)，行周期为 1.122667 × 1.0045 = 1.1277190015 ms。第 l 行中央时刻从 SCLK 预卷时刻加 (1024.5+l) 个周期求得。首末行中心与 UTC 标签分别相差 +0.188/+0.203、−0.943/−0.928 ms，末行不满足另区 0.6 ms 的中心检查。改为独立核对曝光区间两端，和 SCLK 差不超过 0.043 ms，和 UTC 差不超过 0.380 ms。与时标指向曝光边界的解释一致，原时钟未调整。
- [交叉核验](geometry.json) 对每种配置都检查双 CK 与 SPK 连续覆盖，独立组合姿态并调用 CSPICE SINCPT。主模型姿态最大元素差 1.12×10⁻¹⁶，30 条射线球面交点差 ≤6.69×10⁻¹⁰ m，最大往返 0.000052 px，109 个双景合成点交会闭合差 <0.000042 m。该检查使用相同的内核，仅验证实现。
- 主模型固定 [ES05 GRGM900C L600](https://pds-geosciences.wustl.edu/lro/lro-l-rss-1-tracking-v1/lrors_0001/data/spk/lro_es_05_grgm900c_l600.xml)、[平台 CK](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/ck/lrosc_2013042_2013052_v02.lbl) 和 [相机 CK](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/ck/lrolc_2013031_2013060_v08.lbl)。光行时与恒星光行差均关闭。改用 XML 的 1.1226666666666667 ms，109 个共同有效样点最大投影差 0.00850 px。改用 [常规轨道](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/spk/lrorg_2012350_2013074_v01.lbl) 最大变化 54.792 px，另有 1 点支持状态变化。同一组合成行列坐标在常规轨道下三角化，径向变化 +7.497 至 +8.345 m。不能混用或把该差值当作绝对误差。

## 复核

从仓库根目录运行，使用单进程 CPU。依赖 py312、NumPy、SciPy、spiceypy，优先复用项目 local/pkg。按 [清单](inputs.csv) 检查 SHA-256，pool=orbit 的 10 个共享内核位于 local/orbit。缺失的 pool=local 项可运行 acquire.py，分段串行取回约 609 MB 的 4 个内核和 4 份标签，文件放 local/lalt_orbit。附带标签只接受 206 和准确的 0–5063 字节范围。XML 指明首像元偏移 5064。若在独立工作树复用共享内核，给 audit.py 和 tracks.py 追加 --shared 指向主仓库根。

```powershell
$dir = '04_月球数据/lalt_orbit'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run --no-capture-output -n py312 python -B "$dir/test_orbit.py"
& $conda run --no-capture-output -n py312 python -B "$dir/audit.py" --verify
& $conda run --no-capture-output -n py312 python -B "$dir/tracks.py" --verify
```

--verify 按本机数值环境逐文件比较，其他平台末位舍入可能不同。去掉该参数会写入 local/lalt_orbit。tracks.py 默认只从逐点结果读取最初 5 列，也可加 --coordinates 传入仅含经纬时间和行号的交接文件。

```python
import sys
sys.path.insert(0, "04_月球数据")
from lalt_orbit import runtime as rt
from lalt_orbit.tracks import sample_ranges

with rt.pair() as cams:
    views = rt.project(cams, 136.77, 52.91, 0)
    scan = rt.envelope(cams, 136.77, 52.91, [-8000, 0, 8000])
    support = sample_ranges(cams, 136.77, 52.91, bounds=(-9000, 8500), step=125)
    c = cams[rt.PIDS[0]]
    s, l = c.project(rt.world(136.77, 52.91))
    p = c.ray(s, l).intercept(rt.R)
```

pair 独占当前进程 CSPICE 池，退出即释放。c.project 只适用于当地单次过境的单根问题，允许列外推，须检查 c.inside。高层 project 对无根、越界和球面背向点拒绝有效标记。切勿将越界位置钳至边界。
