# 两期 LROC NAC 批量推扫投影

沿用 [repeat_geometry 的八景、时标、镜头、CK/SPK 和球坐标](../repeat_geometry/README.md)。本目录只计算几何。输入是人工坐标和既有公开内外参，未读像元、测高或地形，未做匹配或选点。事前规则见 [PLAN](PLAN.md)（`7e95349`），实现为 `71d277f`。主、备各两期，期内相机顺序固定。

**建议优先用 `pair` 处理正式边界。** 八景共 8569 次逐行对照，快速解最大二维误差 0.000265 px。两道边距检查中，活动上下文与原解零分歧。脱离 SPICE 的 `build` 有意舍去 0.01 px 临界带。这个误差是有限测试的内部差异，不能换算为真实定位或地形精度，也不扩大 [原有共同覆盖](../repeat_geometry/shells.csv)。

## 最小调用

从**工作树根目录**启动独立进程，确保可以导入已批准的 SpiceyPy。示例只生成 15 窗、5 档径向增量、每窗 3×3 个检查点，不触及影像。

```python
import sys
import numpy as np
sys.path.insert(0, "04_月球数据")
from repeat_projection import pair, build, rays, intersect

east = np.array([-64., 0., 64.])[None, None, None, :]
north = (256. * np.arange(-7, 8)[:, None] + [-64., 0., 64.])[None, :, :, None]
height = np.array([-11000., -1000., 0., 1000., 11000.])[:, None, None, None]
with pair("primary", "A") as cams:
    results = {}
    for pid, cam in cams.items():
        z = cam.project(east, north, height, min_margin=64.)
        u, v, margin, valid = z
        assert valid.shape == (5, 15, 3, 3)
        results[pid] = z
    first, second = results.values()
    both = first.valid & second.valid
    print(tuple(cams), both.sum(axis=(1, 2, 3)))
    camera = next(iter(cams.values()))
    ray = rays(camera, first.sample, first.line)
    xyz, hit = intersect(camera, first.sample, first.line, height)
    usable = both & hit
```

- `site` 取 `"primary"` 或 `"reserve"`，`epoch` 取 `"A"` 或 `"B"`。每期建模一次，批次内复用。`cams` 是按 PID 插入的字典。`pair` 独占进程全局 SPICE 池，禁止与其他核上下文嵌套或并发。结束时即使出现异常也会清池，已取出的相机自动转成脱离模式。若需同时持有多期，可串行 `build(site, epoch)` 后用纯数组投影。两种模式均不改写磁盘缓存。
- `Camera.project(east, north, height=0., *, min_margin=0.)` 将输入转 float64 后广播，返回 `Projection(sample, line, margin, valid)`。每项均为同形 NumPy 数组，标量输出为零维。东 ±250、北 ±2100、高 ±11000 m 的闭区间内计算。位置为原候选框相对于中心的等距圆柱米坐标，东、北正，标准纬线与中心纬度不同。高度为相对 1737400 m 的月心径向增量，正向外。非有限、越域、无解或远侧返回三项 NaN 和 False，形状不兼容、负或非有限边距参数报错。
- `sample,line` 是未翻转的零基原生列、行中心。`margin` 为到四条半像素边界的最小带符号距离，单位 px。LC 科学列区间 [39.5, 5039.5)，RC [23.5, 5023.5)，行 [−0.5, 52223.5)。右端零边距仍无效。**必须使用 valid**，列外有解可返回有限数及负边距，仅供诊断。`min_margin` 可设 64 等非负值，另需按下游实际算子定义窗口支持。
- `pair` 在求解失败或距所设边距门槛 ≤0.01 px 时调用相同目标的原始 `locate`，按原半开科学区和边距判定。`build` 仅接受边距 ≥门槛+0.01 px 的解。两种模式的 `valid` 可能不同。多次重复临界点会提高 `pair` 的开销。若逐个点必须与原模型严格相同，应直接用原逐行解。
- `rays(cam,u,v)` 返回 `origin, direction, valid`，前两项末维为 3，依次是月固系 MOON_ME_DE421 的 m 坐标和单位方向。`intersect(cam,u,v,height=0.)` 取相同半径约定的球面近侧交点，返回 `xyz,valid`，拒绝背向、球内、近切线和非有限项。二者检查原生科学区，不自动继承前向边距、地面框或两景共同掩码。`cam.pose(lines)` 为一维行数组的内插中心与轴阵，轴阵未重正交化，射线方向单独归一。反向接口不带逐行回退。

## 方法及核验

[forward.py](forward.py) 直接复用 [原 pair、coordinates、world、locate](../repeat_geometry/runtime.py)。[旧 Lines](../../05_算法代码/wide_stereo/geometry.py) 的网格采用南向、中心纬线、小范围整数行，且导入会牵连旧场景，所以这里只沿用扫描平面系数法。[_source.py](_source.py) 核对两个源文件的 LF 版 SHA-256，临时满足原脚本的 `pinned` 导入，拒绝跨树同名缓存冲突。

1. 每景从已校验的同日平台和镜头 CK3 读取有效曝光内的时间节点，按精确 SCLK 转 ET 再转原始行。在含首末曝光边界的 16 行网格中插入这些节点，距内部规则点不足半行时替换该规则点。用原姿轨求每节点相机中心 C 和相机到月固旋转 R。无地标拟合，未沿角点修正方向。
2. 固定参考框中心球面点 P₀，以 q=P−P₀ 表示目标。缓存三轴扫描系数 `M(v)=[(P₀−C)ᵀR; R]`，使 `(1,qᵀ)M(v)` 为目标相机坐标。在线性插值的首分量上求零，先用首末弦的根估计行，再用局部线段更新，最多三轮，必须夹根。由另两分量和原 IK 逆畸变求列。显式检查正深度、近侧和科学区。
3. 由三角不等式和球面经纬弧长，`||q|| ≤ B = 11000+2100+250/cos(标准纬线)` m。相邻节点的扫描首分量系数差记作 `(d₀,d)`，全局增减号 s 取自原点首末差。逐段计算 `(s d₀ − B ||d||)/Δv`，八景最小值超过 0.596 m/行。正值表明**插值扫描方程**在盒内严格单调，有括根时唯一。该检查不证明连续原姿轨的插值误差上界，也不保证遮挡、共同覆盖或纹理。

[validate.py](validate.py) 以冻结的 `locate` 为参考，先评估没有回退的快速解，另核验活动上下文的掩码。每景和每组数值见 [accuracy.json](accuracy.json)。随机序列按登记在八景共用，计数为投影次数，包含重复坐标。

| 人工输入 | 总次数 | 原科学区内 | 最大二维差 px |
|---|---:|---:|---:|
| 全域均匀随机 | 2048 | 1139 | 0.0002650 |
| 中间与边界网格 | 504 | 304 | 0.0002504 |
| 15 中心，东、北各 ±64 m 与 0，五层 | 5400 | 3510 | 0.0002629 |
| CK 接缝与相邻 ±0.1 行 | 477 | 477 | 0.00015394 |
| 科学边缘与 64 px 门槛两侧 | 140 | 105 | 0.00020462 |

- 5535 个区内解最大差 0.0002649822 px，3034 个区外解最大差 0.0002592507 px。未缺根。最大列差 0.0000095746 px，行差 0.0002649789 px，边距差 0.0002344675 px。各景 15 个窗口在 −1000、0、+1000 m 三层的 27 点均在科学区内。±11000 m 仍含大量区外点。
- CK 检查由原相机取中心目标的列，在时间结点附近射向参考球，反算东、北并保留盒内点。边缘检查只用原模型，在水平原点和四角依次求解随高度穿过左右边界或 64 px 位置的根，按局部导数在两侧约 0.001 和 0.015 px 处取样。七景各有四个穿越。M167363261RC 在这五个固定水平锚点未找到穿越，未另造样本，不能据此证明全盒都在区内。
- 0、64 px 门槛下原解分别通过 5535、5438 次。各有 42 次落在临界带，活动模式均无错判。按脱离模式规则分别少接受 21、23 次，没有误放行。两道门槛合计计数可能包含同一点。[单元测试](test_projection.py) 另直接核对脱离对象、跨块与空输入、混合精度、半开边界、异常清池。逆向另对照 11820 条科学区内射线，最大球交差 0.00014533 m，仅反映模型内部一致性。

## 资源与重算

[本机单核计时](performance.json) 中，双机建表含缓存核验约 0.46–0.57 s，每机常驻数值表约 0.43–0.45 MB。512 个随机点逐景对比，原 `locate` 每景 207–280 ms（预先给定三维坐标），批量含经纬转换 0.32–0.56 ms（九次中位数）。每景 15×65×65×5 共 316875 个广播输入，三次中位耗时 0.100–0.113 s，约 282 万至 316 万次/s。速度随硬件、批大小、临界比例变化，未含启动时间。基准进程峰值工作集约 104 MiB，包含库及 SPICE。每 16384 点分块，结果本身每点 25 字节，大批仍应分段消费，避免积存多个相机输出。

仅复用本工作树已存在的 `local/repeat_geometry/`，不联网，不在其他实验目录搜索。移至其他工作树需同名同散列的公开几何缓存及 [既有依赖](../repeat_geometry/README.md)。py312、NumPy 1.26.4、SciPy 1.17.1、SpiceyPy 8.4.0、CSPICE N0067。Windows 计时单独使用 psutil。若用批准的只读 SpiceyPy 覆盖路径，将其父级 site-packages 放在进程级 `PYTHONPATH`。以下命令默认只读，验证按登记精度比较 LF 文本，异平台末位可能不同，计时仅打印。

```powershell
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:BLIS_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONUTF8='1'
foreach ($file in 'test_projection.py','validate.py','benchmark.py') {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "04_月球数据/repeat_projection/$file"
    if ($LASTEXITCODE -ne 0) { throw $file }
}
```
