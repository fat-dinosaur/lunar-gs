# 离线双左推扫相机适配器

**E013 已停止。** [停止记录](STOP.md) 说明总控的位置侧结论和中止阶段。[冻结方案](plan.json) 和 [原交接格式](HANDOFF.md) 只供追溯。这里没有真实双景相机认证结果，不接收区域输入。所有数值例均来自两条直线和人工时钟。

## 可复用接口

- [runtime.py](runtime.py) 的 `pair(records, backend, intervals)` 接受两个有序内存字典、调用方拥有的几何函数对象和已声明的连续时段。按输入顺序返回带 `model` 和 `clocks` 的相机字典。各实例支持 `pose`、`et`、`inside`、`project`、`ray`。上下文结束后不要保留相机。没有默认区域、文件获取、时钟校准或内核池操作。
- 复用 [已有推扫代码](../orbit/pushbroom.py) 的 `Ray`、`NAC` 和 `triangulate` 三个定义。先核对源码 LF 规范化 SHA-256，再仅编译这三个语法树节点。跳过了上层场景表读取和所有默认加载逻辑。依赖 NumPy、SciPy 与这份固定代码，无需安装或调用 SPICE。复制到其他工作树时保留两目录的相对位置。
- `runtime.FIXED` 定义全幅、未合并、左探头、v1.9 CDR 模式，`VARIABLE` 列明产品标识、曝光时长、预卷计数、两端时钟和 UTC 字符串。输入值均为字符串。多余字段不传给相机。仅核验所给元数据的一致性，未验证外部产品来源。
- `backend` 提供 `namfrm, gdpool, scs2e, str2et, spkpos, pxform, vsep`。内参、时间常量、相机姿态与月心位置均须显式给出。位置函数返回 km，接口转成 m。检查曝光两端和中行的旋转正交性、手性及相机位置。`intervals` 的整数键 −85、−85000、−85600 分别对应轨道、平台、左相机，值为若干已合并的连续 ET 秒区间。每段曝光必须被唯一一个区间完整包含。声明区间的真实性由调用方负责。
- `world(lon_deg, lat_deg, h_m)` 用月心东经、北纬和相对 1737400 m 参考球的径向高度。`local(east_m, north_m, h_m, origin=(lon,lat))` 用原点纬度作等距圆柱标准纬线。`esu(point)` 的列为东、南、径向上，行列式 −1。`jacobian` 输出两行分别为列、行，三列按 ESU，单位 px/m。`build` 可接调用方传入的 `Grid/Lines`，只做接口测试，不加载外部模块。
- 原生零基像元中心，连续科学列范围 [39.5, 5039.5)，行范围 [−0.5, 52223.5)。`project` 保留越界列外推值和原因，不钳位。沿扫描方向无根时返回空坐标，内核或其他异常继续抛出。仅适合局部单根几何。`envelope` 逐指定高度返回结果。
- [support.py](support.py) 的 `sweep` 用中心和相对中心东、南各 ±87 m 的四个球面指数映射角点，检查 ±11000 m 间隔 250 m 的 89 级高度和 0、64 px 边距。对采样发现的状态改变细分到 0.1 m，取可行侧并与 500 m 子网格比较。即使两档一致，也可能漏掉窄窗或空洞。五点结果不保证整个矩形的覆盖。

## 人工核查

[人工构造](audit.py) 的原点在参考球 (0°, 0°)。两相机的月心直角坐标为 \((R+60000,\pm18000,1.1(l-26111.5))\) m，光轴对准同一行的 \((R,0,1.1(l-26111.5))\)。人工行周期 1.0045 ms，首行中心为预卷后 1024.5 周期。时间函数仅模拟刻度与毫秒截位，用于检查行边界与行中心的差别。求解器不使用场景文件或真实时刻。

| [人工结果](synthetic.json) | 数值 |
|---|---:|
| 零高中心两景预测 (列, 行) | (2547, 26111.5) |
| 零高交会角 | 33.39849° |
| 30 条光线最大球面往返误差 | 1.92 × 10⁻¹⁰ px 以下 |
| 双景中心、中心加四角可用高度级数 | 43、41 / 89 |
| 留出 64 px 边距后的相应级数 | 42、40 / 89 |
| 43 次交会最大闭合误差 | 1.70 × 10⁻¹¹ m 以下 |

解析检查使用光轴上的深度与焦距推导横向导数。令 \(d=699.62/[0.007(60000^2+18000^2)]\)，解析列导数为 \((60000d,0,\pm18000d)\)，行导数为 \((0,-1/1.1,0)\)。4 m 中心差分与解析值最大相差约 5.1162 × 10⁻⁸ px/m，首次单档 5 × 10⁻⁸ 检查未通过。保留 4 m 默认值，改为核查 4、2、1 m 差分的二阶收敛、1 m 误差小于 5 × 10⁻⁹，以及两档外推误差小于 5 × 10⁻¹⁰。另查重复标识、错误探头、时段缺口与重叠、反射矩阵、半开边界、越界和漏检反例。

## 复算

在工作树根目录用 PowerShell 7 执行。只使用已装 py312 和单线程 CPU。默认逐字比较人工结果，跨数值库版本可能出现末位差异。

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = '1'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$dir = '04_月球数据/reiner_orbit'
& $conda run --no-capture-output -n py312 python "$dir/test_camera.py"
& $conda run --no-capture-output -n py312 python "$dir/audit.py"
```

最小人工调用如下。

```python
import sys
sys.path.insert(0, "04_月球数据")
from reiner_orbit import pair, project, sweep
from reiner_orbit.audit import Rig, records, INTERVALS
with pair(records(), Rig(), INTERVALS) as cams:
    print(project(cams, 0., 0., 0.))
    print(sweep(cams, 0., 0.)["checks"]["five_64px"]["count"])
```

本例只验证约定和程序内部一致性。它不能证明真实推扫时序、轨道精度、地形可见性或任何区域的可测性。
