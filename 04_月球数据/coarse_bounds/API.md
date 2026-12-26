# H2 接口与重放

[设计](DESIGN.md) · [推导、数据和限制](README.md) · [纯计算模块](bounds.py) · [固定开发入口](h2_fit.py)

## 可调用范围

`bounds.py` 只依赖 NumPy 和标准库。高度使用米，投影坐标采用全幅零基像元中心，经纬度采用东经和月心北纬度数。

| 函数 | 输入和返回 |
|---|---|
| `affine_width(A, spans, search_m, possible_m, line_px, guard_m, halo_px)` | `A` 为 2×3 的 ENU 投影导数（px/m）。若来自 H1 的 ESU，先将第二列取负。`spans` 为加地面外延后的东西、南北全宽。两个高度参数均为全宽。`guard_m` 为每边总余量。`lower_m` 和 `rect_m` 是 E、N 两轴的仿射必要宽度及未取整矩形宽度。 |
| `height_cap(width_m, fixed_m, slope)` | 假定搜索和反投全宽相同。用上一函数同轴的 `fixed_m` 和 `slope` 求必要上限。0 表示无空间，None 表示该轴无高度约束。 |
| `spherical_boxes(cam, rect, bias, radii, lon)` | 已批准的推扫相机、实际 CDR 半开窗口、观测行减模型行、两端月心半径、当地中心经度。返回边缘样本框和连续列区间外包框，顺序为西、东、南、北。仅几何，不读 DN。 |
| `shrink_test(box, allowed, guard_m, r_min)` | 用球面余量向外扩支持框，等价于向内收缩可用区。接触或越过任一边界都抛出 ValueError。调用方须另行保证分区角色和上下文合规。 |

`h2_fit.run_fit(local, *, images=False)` 只接受已有公开缓存根路径与是否读取开发影像。无任意坐标、测高、角色、覆盖优先级、半径或保留区入口。先核验 H1 实现、协议、fit 记录与 H2 冻结设计的散列。不会改写 H1 的全局常量、相机、清单或成果。

```python
from pathlib import Path
import sys
sys.path.insert(0, "04_月球数据/coarse_bounds")
from h2_fit import run_fit

result = run_fit(Path("../.."), images=True)  # 专题工作树
for cell in result["cells"]:
    if cell["status"] == "ok":
        pair, images, model = cell["pair"], cell["images"], cell["model"]
        print(cell["row"], cell["col"], cell["height_m"], images.shape)
    else:
        print(cell["row"], cell["col"], cell["status"])
```

- `slopes` 和 `widths` 为几何表，`windows` 为双景窗口。默认 `images=False` 只需已有内核，`cells` 为空。开启读图后，两个 H2 窗口必须在原 L05 已读矩形内，且按宽反投仍在 fit。先检查两景再打开影像。整阵身份或几何失败直接停止。
- `cells` 依次为从北到南的行、从西到东的列。ENU 以预设起点半径的切平面为准，中心按月心方向归一化。调用 H1 基变换时使用 `south=-north`。各格按自己估计的球高建立切面。图像、行偏移与位姿沿用 [原输入定义](../coarse/API.md)。
- 粗层步长 2 m，包含 61 个高度，细层按 0.5 m 和 0.1 m 分别搜索 ±4 m、±0.5 m，永不越过 H2。调用 H1 的逐行投影、打分、峰排序、质量门槛及局部整正。近端保留 12.1 m。其余失败条件见 [预案](DESIGN.md)。`candidate_m` 仅为诊断，不能用于缺失替代。数组、位姿和相机只在成功格的内存返回值中。
- 表中的 `witness_e_m` 由真实边缘像素的射线给出必要跨度。`outer_e_m`、`outer_n_m` 为逐行外包值。二者都含每边 61 m。记录的 `width_budget_m` 为同一开发纬度和起始半径下的宽度参照。表中 `mixed` 专指窄搜索、宽反投。几何预算与实测影像质量必须分开判断。

## PowerShell 7

在专题工作树根运行。合并后将第一行的 `../..` 改为 `local`。需要原有的 orbit 内核、SpiceyPy 和两景 2011 LC 的 IMG 与同名 lbl，无需下载。

```powershell
$cache = (Resolve-Path -LiteralPath '../..').Path
$env:PYTHONPATH = Join-Path $cache 'pkg/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python '04_月球数据/coarse_bounds/test_bounds.py'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python '04_月球数据/coarse_bounds/verify_h2.py' --local $cache --check
```

[合成测试](test_bounds.py) 不读取相机内核和影像。[整批复算](verify_h2.py) 逐字节比较三张 CSV 和报告，版本及浮点实现变化可能引起差异。`--write` 只用于生成本目录开发证据。此处没有调度 H1、改变主检或执行保留区实验的命令。
