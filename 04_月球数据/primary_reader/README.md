# 主选 A 双右相机 CDR 小窗读取

仅接受下表两景。**保留 5,064 列原生坐标，返回带掩膜的无量纲 I/F**。2026-12-27 已按[验收范围](PLAN.md)逐字节核对两份独立 XML，运行 20 项离线测试。没有向任何 IMG 地址发送请求，没有读取实拍像元、附着头、其他实景或姿轨内核。下述文件与范围读法供另行授权后使用。

|原始标签|轨道、源号|曝光码、XML 曝光 ms|项目行周期 ms|
|---|---|---:|---:|
|[M188670665RC](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1011/DATA/SCI/2012101/NAC/M188670665RC.xml)|12862 · `nacr00093d7f`|4 · 0.37173333333333336|0.373406133333|
|[M188684964RC](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1011/DATA/SCI/2012101/NAC/M188684964RC.xml)|12864 · `nacr00093d7e`|5 · 0.38026666666666675|0.381977866667|

[固定清单](spec.py) 的 `SCENES[pid]` 提供 `xml_url`、`img_url`、原始号、轨号、三种时钟、XML 和附着头 SHA-256 及文件声明 MD5。PDS4 标签版 2.0，原始几何的标定产品 v1.9，RIGHT，跨轨合并数 1，质量标志 0。两份外置 XML 各 13,217、13,218 字节。附着头散列仅从已公开的文本登记交叉核对。本轮未验证完整文件的 MD5、传输可达性或实际可用率。

## 调用

在仓库根目录运行。第一段只生成读取计划，无需文件、网络或相机。

```python
import sys
sys.path.insert(0, "04_月球数据")
from primary_reader import PIDS, Window, plan, read_local, read_ranges, project_if

pid = PIDS[0]
w = Window(line0=0, line1=2, sample0=26, sample1=28)
print([q.headers["Range"] for q in plan(pid, w)])
# ['bytes=0-5063', 'bytes=5116-5119', 'bytes=15244-15247']
```

集成时由上层传入已批准的本地路径或流式传输函数。以下仅定义函数。

```python
def from_local(path, pid, w):
    return read_local(path, pid, w)

def from_transport(pid, w, open_range):
    return read_ranges(pid, w, open_range)

def sample_model(block, cameras, east_m, north_m, height_m):
    camera = cameras[block.pid]
    hit, values = project_if(block, camera, east_m, north_m, height_m)
    return values.signal, values.valid, hit.margin
```

- `Window(line0, line1, sample0=0, sample1=5064)` 按零基原始行、列，右端不含。空窗、越界、非整数、布尔索引均拒绝。单次打包上限 16 MiB，较大条带分段请求。`block.window.native(row, col)` 返回原生 `(sample, line)`，即 `(sample0+col, line0+row)`。
- [读入模块](reader.py) 的本地入口要求文件名为 `pid+".IMG"`、普通文件且长度精确匹配。无缓冲读取附着头和窗内字节，前后核对文件状态。两个入口均要求头部 SHA-256 完全吻合再读载荷。整宽连续行只需一个载荷范围。窄窗每行一个范围，不擅自扩读旁列。若只准窄窗，不得为省请求扩大到整宽。
- `open_range(request)` 应返回未预读内容的上下文管理器。由上层按 `request.url` 和 `request.headers` 发起流式请求，禁重定向、禁自动解压，负责权限、节流、超时和关闭。`request.stop` 为右开端，HTTP 头中为含尾字节。响应须有 `status_code/url/history/headers/raw.read`，本模块不自带影像联网客户端。响应应逐件符合 206、地址、起止、总长、Content-Length 和 identity 编码。遇 200 整件、地址或版本标记变化、分块编码、多段响应、短读即拒收。
- `block.packed_sha256` 只覆盖逐行紧接的窗口字节，不含标签。两入口都可传 `expected_sha256=` 复核事前固定的同一窗。冻结时将 PID、四个边界、头散列、块散列一起保存。正确头部和长度不能证明载荷正确，缺少独立散列时，同长的内容错位、换端序和同标签换载荷可能漏检。HTTP 验证标记缺失时也没有版本连续性保证。

## 轴序、亮度与三层边界

XML 的 `Header` 从偏移 0 开始，占 5,064 字节。`Array_2D_Image` 从偏移 5,064 开始，先 Line 后 Sample，末轴最快。每行 **10,128 字节**，即两个 5,064 字节记录。零基位置的首字节为 `5064 + 10128 × line + 2 × sample`。52,224 行恰好占满 528,929,736 字节文件，无额外行间或尾部填充。第 0、1 行第 24 列分别从 5,112、15,240 开始。末行第 5,063 列占用 528,929,734–528,929,735。裁列后也不能改用 5,000 列寻址，否则每行累计错 64 列。

`block.raw` 为小端有符号二补码 16 位，数组按 `[row, col]`。先检查原码，再按 XML 的 `3.05185094759972e-05` 相乘，无加性偏移，等价于约除 32,767。`block.signal` 是 float64 的 I/F 辐射因子，未做光度归一、截负、八位拉伸、再次定标或回波校正。I/F 仍受光照和视角影响。

|原码|处置|
|---|---|
|−32768|缺失|
|−32767 / −32766|低端表示饱和 / 低端仪器饱和|
|−32765 / −32764|高端仪器饱和 / 高端表示饱和|
|−32763 至 −32753|低于 valid_minimum 的其余保留码，全部屏蔽|
|−32752 至 32767|`code_valid` 为真，包括零和合法负值。上游丢包的补零约定不能单独证明 CDR 零值无效|

所有行中心为 `[0,52224)`，XML 未另列首尾无效行。以下三个列掩膜均与窗口同形，单独使用只描述位置。`valid = code_valid & interior`，无效位置的 `signal` 为 NaN。仍可用原码和其他掩膜独立复核。

|掩膜|零基右开列区间|依据与限度|
|---|---|---|
|`camera`|`[24,5024)`，5,000 列|现有几何接口的名义支持。保持相机边界不动|
|`imaging`|`[25,5021)`，4,996 列|仪器论文列出的 39 暗、4 过渡、4,996 成像、4 过渡、21 暗。归档右相机按 `5063−s` 反序后得到该区间。SIS 附录 C 图 1 给出的掩膜换向后还放行 5021，取交排除此列|
|`interior`|`[26,5018)`，4,992 列|按官方处理指南中右相机回波校正后的建议，左去 26、右去 46。此处借作保守光度边界，未断言这版 CDR 已消回波或边缘逐列无效|

## 与相机对接

[批量投影](../repeat_projection/forward.py) 的 `pair("primary","A")` 或 `build("primary","A")` 以 PID 索引。原生图像从左向右、从上到下存储。右相机归档时已翻列，不能再翻。降轨标记与 −X 飞行方向不能作为倒行依据。右相机列距 −0.007 mm、光轴一基 2496，即原始零基 2495，在整幅几何列裁剪后为 2471。不要把局部列号直接当相机列号。

[几何接口](geometry.py) 检查 PID、站点、尺寸、光学参数和可见的原始相机行时。脱离上下文的批量相机不暴露原始时钟，只核对仍可见字段。`project_if` 保留几何输出，再对所有正权双线性邻点检查窗界和有效性。任一贡献点无效就拒判，不补零、不在剩余点上重分权。`sample=23.75` 在相机半像素边内，仍无光度支持。精确整数位置不因零权邻点缺失而失效。单独调用 `interpolate` 时必须显式传入对应 PID 的几何有效掩膜。

[计时约定](../repeat_geometry/runtime.py)和[原推扫模型](../orbit/pushbroom.py)使用预卷钟与 XML 全精度曝光。设 `p = exposure_ms × 0.001 × 1.0045`，原生行中心时间为 `ET(预卷钟) + (1024.5 + line) × p`。这是项目约定。不能以窗口首行重新起钟。误用附着头中舍入到六位小数的曝光值会在末边界产生约 −0.04774749 / +0.04667602 行的漂移。UTC 总时长与 `52224p` 之差分别为 +0.2381 / −0.4121 ms，未拿差值校时。

## 核验与待核项

从仓库根目录运行，前两条 Python 调用完全离线。第三条仅供获准时逐字节复核两个固定 XML。所需包为 NumPy、测试用 SciPy 和可选的 requests。使用 PowerShell 7 和约定的 py312。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$d='04_月球数据/primary_reader'
conda run --no-capture-output -n py312 python -B -X utf8 "$d/verify.py"
conda run --no-capture-output -n py312 python -B -X utf8 -m unittest discover -s "$d" -p "test_*.py" -v
conda run --no-capture-output -n py312 python -B -X utf8 "$d/verify.py" --online
```

[核对脚本](verify.py) 已将两份重新取到的 XML 送入按散列固定的原 `metadata()`，核对字段完全一致。默认离线模式只读已提交的 A 登记和代码，不能重新证明 XML 字节。原生相机和批量投影的实现只提取指定定义，不运行模块级实景加载器。

- [15 项字节和插值测试](test_reader.py) 用内存文件替身和伪造响应覆盖全部 65,536 个 int16 值、两景首尾、跨行布局、边列、虚假 200、偏移错一字节、总长错误、短读、错端序但仍合法、越界和无效邻点。没有创建大型仿真文件。
- [5 项相机测试](test_camera.py) 用人工直线平移和固定旋转运行原相机、批量投影、射线及取值接口。每景三个人工位置的原相机和批量行列差均在 10⁻⁸ px 内，射线单位向量各分量差在 10⁻¹⁴ 内。两个 PID 共用同一套人工轨迹。这只验证接口、行列顺序及计时公式。
- **后续另行准入**。先核准读取范围与版本证据，核实真实姿轨、绝对时标、逐行公共域、许可范围内的掩膜及边缘码分布，再检查阴影、饱和、回波、缺包和双轨匹配。质量 0、目录覆盖和合成测试均不能证明任何真实窗口可用。

原始出处和版本冲突见[证据记录](SOURCES.md)。
