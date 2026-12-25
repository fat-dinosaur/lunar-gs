# Giordano Bruno 开发条带的粗定位和局部相机

**35 个预定位置，2011 年双景有 33 个通过粗定位及几何检查。** 建议先用 `GB18` 检查接口，再批量读取所有成功点。每个位置独立估计粗高和相对行偏移，输出 `float32[2,64,64]`、0.6 m 格距、带符号视角和到月固系的映射。没有量测独立地表高程误差。粗高只决定本地搜索的零面，不应当作监督标签。

[全部位置和失败原因](results.csv) · [原始计划](plan.json) · [整正参数及原图窗口](tiles.json) · [快速复读诊断](replay.json) · [逐点耗时](timing.json)

## 隔离与来源

沿用 [GB-1](../transfer_orbit/protocol.json)。GB-S 的 64 处独立位置不参与本工作，没有打开其像素或高程。程序只接受[预定开发中心](centres.csv)，以 102.510°E、36.205°N 在半径 1,737,400 m 参考球上的切平面为基准，东向 −600 至 +600 m、南向 −400 至 +400 m，间隔 200 m。[生成程序](freeze_gb.py)只涉及球面几何。读取像素前，校验配置、坐标表、开发条带原始字节散列和行号白名单。拒绝其他坐标、全幅影像和越界窗口。未读地形、质量图、测高点或正射产品。

|用途|有序两景|全幅零基原行，右端不含|
|---|---|---|
|初始定位、相机与主图块|M159284852RC、M159291638RC|[41088, 43648)、[41600, 44160)|
|开发期跨年诊断|M143940484RC、M143947267RC|[3840, 6400)、[3072, 5632)|

只用本地[校准 CDR 条带](../transfer/strips.csv)和已有的 [SPICE 内核](../transfer_orbit/kernels.csv)，按精化轨道解逐行投影。主阶段有意只打开两份 2011 年像素文件。加载相机时也核对 2010 年标签及内核。先完成 35 处主阶段记录并计算哈希，再允许诊断接口打开 2010 年开发条带。`tiles.json` 中的 `before_2010_sha256` 为 `4e9133acdf5594bc27da81dc0195b25a74c5eafac62edfd857e8c48cb8805316`，缓存复读时会重算。

## 如何调用

在包含各专题代码的主仓根目录，把 `shared` 设为 `Path(".")`。在本次 04 工作树验证时用 `Path("../../..")` 指向只读主仓。`local` 指当前仓内的缓存目录，需有 `transfer/` 下四景原标签和相应开发条带。主仓提供已存在的 `04_月球数据/orbit`、`04_月球数据/tiles/tile_checks.py` 和 `05_算法代码/src/lunargs/rectify.py`。读取已保存的图块不加载 SPICE。

```python
from pathlib import Path
import sys

sys.path.insert(0, "04_月球数据/transfer_tiles")
from freeze_gb import centres
from gb_cache import open_saved
from gb_tiles import TileRejected, open_tiles, grid_to_moon, moon_to_grid, native_from_esu

local, shared = Path("local"), Path(".")
with open_saved(local, shared=shared) as reader:
    for site in centres():
        pos = site["lon_deg"], site["lat_deg"]
        try:
            pair, images, model, diag = reader.read(*pos)
        except TileRejected as exc:
            print(site["id"], exc.code, exc.details)
            continue
        point = grid_to_moon(pair, model, [31.5, 31.5, 0])
        print(site["id"], images.shape, pair.angles_deg, model["height_m"], point)
```

[快速读图](gb_cache.py) 从已有模型和原始 DN 窗口重建图像，逐块验证窗口、最终像素哈希。整批只需打开一次。下例改用[现场重算](gb_tiles.py)，支持原始相机消融、精确视线与交会。从仓库根目录执行，沿用以上导入和路径。

```python
with open_tiles(local, shared=shared) as reader:
    pos = (102.510, 36.205)
    fit = reader.locate(*pos)
    pair, images, model, diag = reader.read(*pos)
    original = reader.read(*pos, line_mode="raw")
    moon = grid_to_moon(pair, model, [31.5, 31.5, 0])
    uv = reader.exact_project(model, moon)
    ray = reader.exact_ray(model, 0, uv[0])
    xyz_m, gap_m, angle_deg = reader.intersect(model, uv)
    raw_uv = reader.exact_project(model, moon, raw=True)
    target_uv = reader.project_2010(moon)
    try:
        secondary = reader.read_2010(*pos)
    except TileRejected as exc:
        print("2010", exc.code, exc.details)
```

- 接口与 `a11_tiles` 同样返回 `pair, images, model, diag`。只允许固定顺序的 2011 主像对。`radius_m` 默认省略，由程序搜索。若显式给定，只能核对已算出的月心半径，不能用外来半径跳过搜索。`context_m` 仅支持 0。失败抛出 `TileRejected`，保留 `code` 和 `details`。依赖、哈希或标签错误终止整批。
- 两个入口都支持 `read_2010`，不对诊断像对拟合行偏移。它只复用 2011 搜索中心，绝不将结果回灌。若这一对仿射超限，现场入口仍可对开发条带内的月固点调用 `project_2010` 获取未修正的逐行坐标。2010 像素之前已被用于联合选点，这里只能诊断跨期差异。
- `model["origin_m"]` 是展开中心月固坐标。`axes` 三列为东、南、径向上，左手正交基。整正网格 `(col,row,z)` 先减 `(31.5,31.5,0)` 并乘 `(0.6,0.6,1)`，经 `pair.ground` 去掉第二轴剪切，得到东南上坐标。`grid_to_moon` 输出 MOON_ME_DE421 月心坐标 m，`moon_to_grid` 反向。月面径向高程为月心向量模长减 1,737,400 m。`native_from_esu` 对受检棱柱内坐标输出两幅全幅零基 `(sample,line)`。跨点比较应经过月固系，不能直接拼接不同零面上的局部 z。
- 默认局部修正为原推扫预测行分别加 `(+δ,−δ)`，生成光线时先扣除该值。原始相机传 `raw=True` 或按 `line_mode="raw"` 重读，后者保留同一已估高度，便于只比较行修正效应。修正发生在原幅行轴，不能再把它当成整正图的 y 平移。精确投影和射线采用原始未裁切坐标，返回月固 m 制光心、单位方向。读图使用主仓 `rectify.Pair.ortho_patch` 的三次样条和 18 px 支撑外延，每景按 I/F 的 2/98 百分位映射至 0.1/0.9 并截到 [0,1]。

## 搜索、误差预算与实测

[搜索程序](gb_search.py) 没有读取上次交会高程或同名点。沿固定经纬度的月心方向，在相对参考球 **500 至 2,000 m** 内等间隔搜索。每 50 m 调用精确推扫投影与局部雅可比，在相邻节点之间线性插值。全部中心的节点中点精确复核最大偏差 0.00561 px，门槛 0.05 px。该检查仅针对搜索中心，不是整幅图的误差界。

1. 粗搜索用 19×19 平面采样，0.6 m 格距，双线性读取原幅 DN。逐高度比较零均值归一化互相关（ZNCC），高度步长 2 m，两幅原图对称半行差 δ 从 −12 至 +12 px，步长 1 px，共 751×25 组候选。要求峰值 ≥0.50、不在边界，且相距至少 16 m 的次优候选比它低 ≥0.05。双线性邻点无效、越界或低纹理均可拒绝。
2. 在获胜高度 ±12 m 内以 1 m 步长细查，始终限制在原高程区间内。δ 细查 ±1 px，步长 0.25 px。东、南各取 −8、0、+8 m，九个 13×13 小窗分别取峰值，排除高度边界或 ZNCC <0.55 的小窗。至少五窗通过，高度 NMAD ≤6 m。分别取高度及 δ 的中位数。失败不换点，不用相邻位置补值。
3. 位置、阈值和搜索范围在本批读图前锁定。此前开发诊断已知两景存在约 16 px 相对行差，因此选择对称原幅行修正及该搜索宽度。每个中心的 δ 均重新估计。固定的格距、局部高度范围、几何门槛与辐射归一化沿用主仓开发约定。该选择带有开发区经验，不能当作盲测。纹理重复、遮挡和大坡度可能产生伪峰，九窗离散性不等于高程不确定度。

**实际覆盖**　33 个成功位置的粗高范围 1,152–1,303 m，中位数 1,252 m，δ 为 7.75–8.00 px。第一景有符号视角 +12.736° 至 +14.020°，第二景 −14.047° 至 −12.801°。`GB18` 为 1,258 m、δ=7.75 px、视角约 +13.386° / −13.425°。每个图块的局部 z 范围 ±12 m 只用于数值核验，尚未证明完整地形都在此范围内。

|失败位置|阶段|可复查原因|
|---|---|---|
|GB06|2011 粗定位|峰值 0.726，次峰差仅 0.00344，低于 0.05|
|GB14|2011 粗定位|最优 δ=+12 px 触及边界，次峰差也仅 0.0149|
|GB01、GB25–GB28|2010 诊断|仿射投影与两种高差检验均超限|
|GB24|2010 诊断|仿射反算和射线交会的高差检验超限|

**仿射预算**　每个通过粗定位的主图块检查到水平半径 30 m。主仓 `tile_checks.check_pair` 的 349 个探针包括四圈各 16 个方位及中心的五层高度、地面和图像棱柱角点。另验 27 个网格点及精确射线回投。投影、竖直反算、仿射像点交会的竖直偏差和光线间距乘 1.25 后分别须 ≤0.1 px、0.1 m、0.1 m、0.1 m。精确三维闭合和射线间距 ≤0.001 m，重投影和像素往返 ≤0.001 px。

|通过组的未加余量最大值|仿射投影 px|逆算 z 差 m|射线 z 差 m|光线间距 m|
|---|---:|---:|---:|---:|
|2011 共 33/35 处|0.04390|0.01978|0.01976|0.02429|
|2010 诊断共 27/33 处|0.06799|0.07096|0.07114|0.01102|

表内对照物是逐行推扫数值模型。行修正同时作用在仿射与精确链路上，因此这些数字无法证明修正后的实际配准精度。另用 33 组主图块每组边缘 6 个 9×9 小窗计算纹理位移，搜索 ±12 列和 ±2 行，不删低分点。198 处中 194 处最佳整行位移为 0，另 4 处为 ±1 行，1 处横向触及搜索边界。峰值 ZNCC 中位数 0.919。此项只辅助判断行对齐，不参与选点、调高或回填。

## 复算与测试

2026-12-26 在现有 conda `py312`、CPU、本地共享相机代码和内核下实测。未安装依赖或下载新数据。PowerShell 7 从本工作树根目录运行，合并后将 `$shared` 改为 `'.'`。

```powershell
$dir = '04_月球数据/transfer_tiles'
$shared = '../../..'
conda run -n py312 python -B "$dir/test_gb.py"
conda run -n py312 python -B "$dir/run_gb.py" --shared $shared --check
conda run -n py312 python -B "$dir/verify_gb.py" --shared $shared
conda run -n py312 python -B "$dir/smoke_gb.py" --shared $shared
```

- [单测](test_gb.py) 5 项通过，包含留出区及错误像对拒绝、无效 DN、行偏符号、合成平面 1,478 m 与 −5 px 恢复、常量弱纹理拒绝。[现场测试](smoke_gb.py) 检查 GB18 校正前后、缓存一致性、越高拒绝、会话关闭，另确认 GB01 的 2010 仿射拒绝不妨碍使用精确投影。
- [全批复算](run_gb.py) 首次 172.56 s，含启动 1.83 s、35 点搜索 42.53 s、主图块及几何核验 70.79 s、诊断 57.39 s。第二次 139.77 s，`results.csv` 和 `tiles.json` 逐字节一致。计时不参与一致性判断。调试重建时 `--write` 生成这两份数据和 `timing.json`。
- [快速复核](verify_gb.py) 全部 33 个主图块及 27 个成功诊断图块的窗口与像素哈希一致。两次主图块复读合计分别 0.133、0.164 s，单块中位数约 2–3 ms，含首次读取和校验两份输入条带，未计解释器启动和遍历失败项。`--write` 可重建 `replay.json`。不同平台和数值库版本可能影响字节复现。
