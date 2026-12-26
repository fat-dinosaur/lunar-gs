# 拼接与圆盘接口

[验证报告](README.md) · [实现](ortho_mosaic.py) · [逐段求根](radial.py) · [合成反例](test_mosaic.py)

## 已有 coarse 输出如何接入

在仓库根目录启动 Python。下例只使用固定 L05 已读影像，重算同一组开发结果。合并后把 `Path("../..")` 改成 `Path("local")`。

```python
import sys
from pathlib import Path
sys.path.insert(0, "04_月球数据/ortho_mosaic")
from ortho_mosaic import Tile, Mosaic, regular_grid, directions, disk_nodes, footprint_enu
from replay import config, load_fit, keys, sweep

cfg = config()
center, scope, cells = load_fit(Path("../.."), cfg)
planned = keys()
tiles = []
for key in planned:
    c = cells[key]
    if c["status"] != "ok":
        raise ValueError("missing planned geometry: "+key)
    p = c["pair"]
    z = sweep.estimate(c["images"], p.angles_deg, .6, cfg["sweep"])
    tiles.append(Tile(key, scope, p, c["model"], z))
mosaic = Mosaic(tiles, expected_keys=planned)
grid = mosaic.query(regular_grid(center, n=100, pitch=.6))
disk_center = directions(center, [6., 0.])
offsets, weights = disk_nodes(4., nr=8, ntheta=256)
record = footprint_enu(mosaic, disk_center, offsets, weights)
```

- 替换 `z` 时必须传与 `pair` 同方向、同剪切、同零点的局部切面高度（米），形状 [64,64]，轴顺序行、列，中心为 (31.5,31.5)。输入不能是相机深度、绝对半径或相对参考球高程。无效位置传 NaN 或 NumPy 掩膜。已知几何但整个表面缺失时传 None。
- `Scope(role, block, box_deg)` 指同一来源块及已核验支持框（西、东、南、北）。当前只接受 fit 与 synthetic。fit 框必须完整位于冻结的开发区，所有块必须同一范围、同一标识。原图窗口和成像包络仍要由上游核验，不能只给任意中心范围。计划键缺失、重复、异区、错误框架或跨界查询直接报错。不能把保留数据标作合成。
- `regular_grid` 和 `directions` 用月固 ME 的单位中心向量、东和北米制偏移、固定规划半径生成单位方向。前者给出 [n,n,3]，行向南。若已有上游规定的精确方向，直接调用 `mosaic.query(directions_me)`，不要把投影坐标误当经纬度或重复变换。局部模型须为 `MOON_ME_DE421`、参考半径 1737400 m、列基东南上。
- `query` 保留末轴前的形状。`nearest_m`、`cosine_m` 为相对参考球高程，需月心半径时加 1737400 m。`owner` 为 `mosaic.keys` 中的有序索引，−1 无支持。`planned` 和 `contributors` 分别为计划和成功求交的块数。`spread_m` 是至少两个有效交点的半径极差。`ok` 是共同有效掩膜。无效时两个输出均为 NaN。

## 对接 01 的光斑节点

工作树可见的 [01 圆盘算例](../../01_基础知识/pushbroom_demo.py) 用径向 Gauss–Legendre 和角向中点。这里独立复现其面积权重约定。该算例返回汇总量，当前没有可直接导入的独立 footprint 节点模块。以下是已测试的数组接口，尚未与外部模块作端到端联调。

| 可用输入 | 调用方式 |
| --- | --- |
| 单盘月心方向 [K,3] 和权重 [K] | `footprint(mosaic, directions_me, weights)` |
| 多盘月心方向 [N,K,3] 和权重 [K] 或 [N,K] | `footprints(mosaic, directions_me, weights)`，每盘单独判定 |
| 盘心单位向量、相对盘心的东和北偏移 [K,2]、权重 [K] | `footprint_enu(mosaic, center, en_m, weights, radius_m=1735500.)` |

`footprint_enu` 中 `radius_m` 表示将平面偏移转成方向的规划球半径。激光圆盘物理半径在 `disk_nodes` 中给出。使用外部 ESU 偏移时先把南向分量取负。各节点权重须为有限正数，按整盘总和归一。返回 `n, n_valid, mass, flags, complete, nearest_m, cosine_m`。重叠节点粗差保留。部分覆盖时两种预报都为 None。盘均值为参考球高程均值，不能当作激光波形、量程或真实定位结果。

| flags 位值 | 含义 | 处置 |
|---:|---|---|
| 1 | 可信核无覆盖 | 缺失 |
| 2 | 双线性邻格缺失或超 ±12 m | 缺失 |
| 4 | 没有交点 | 缺失 |
| 8 | 多个不同交点 | 缺失 |
| 16 | 退化、近切或求根数值异常 | 缺失 |
| 32 | 重叠极差超过 2 m | 保留数值并警示 |

标记按位或合并，圆盘完整性应检查 `complete`，不能以 `flags == 0` 替代。区外请求属于协议错误，整个调用中止。

## PowerShell 7 单线程复算

在专题工作树根运行。合并后首行改用 `local`。需要已有 GRAIL 内核、SpiceyPy、2011 双左的 IMG 和同名标签，无测高或 DTM 依赖。

```powershell
$cache = (Resolve-Path -LiteralPath '../..').Path
$env:PYTHONPATH = Join-Path $cache 'pkg/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python '04_月球数据/ortho_mosaic/test_mosaic.py'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python '04_月球数据/ortho_mosaic/replay.py' --local $cache --check
```

`--check` 只读重算并逐字节比较结果，浮点库和版本变化也可能产生差异。只有 `--write` 会重写当前专题内的 CSV 与报告。
