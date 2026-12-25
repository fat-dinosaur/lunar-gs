# E014 JACKSONPK01 双右推扫几何

本目录对应 `3f163ff` 和 [本支事前方案](PLAN.md)。主景为 2013-01-15 的 M1112885551RC（轨 16254）及 M1112899753RC（轨 16256）。目录中心 196.796934°E、22.053589°N，含界 96 km 禁开发。仅作姿轨、时钟和合成壳层几何检查。未读真实像元、测距、测高、地图、缩略图、成品地形或盲测结果，不据此变更站点、边、轨权或授权。

## 可以移交的结论

**436 窗零高种子全部可投影，单窗全 ±11 km 支持数为零。** 目录中心本身在零高时第二景列为 −337.318，超出科学成像范围。按原始 436 窗分别检查，没有把目录中心当站点，也没有换站、减边、改权或补位。

| 双景范围 | 零高通过窗数 | 89 层全通过窗数 | 通过的窗层数 / 38,804 |
|---|---:|---:|---:|
| 中心，原科学域 | 436 | 0 | 28,157 |
| 中心与四角，原科学域 | 436 | 0 | 27,538 |
| 中心，内缩 64 px | 436 | 0 | 27,504 |
| 中心与四角，内缩 64 px | 436 | 0 | 26,839 |

- 64 px 下，所有中心共同通过的 **250 m 节点** 为 −1,250 至 +6,000 m，五点共同通过的节点为 −1,000 至 +5,750 m。各窗五点共同通过 35–73 层。全体中心细化区间相交约为 [−1,435.97, +6,097.11] m，436 窗的 500 m 子网与 250 m 网切换估计均在 0.1 m 内一致。有限测试不证明连续覆盖，也不能据此事后改窄预定包络。
- 零高五点最小边距 369.70 px。所有窗行根都在原 ±245 行预表内，最大偏离 79.303 px。两景共 13,080 次端点和零高的行平面插值与精确求根对照，最大差 0.000656 px 以内。38,804 个中心层分别核验原域及收缩双景掩膜，一致。四角的精确交叉检查限于包络两端及零高。
- 零高站点交会角 26.292–27.322°，中位 26.950°。局部径向误差放大中位 4.178 m/px。最大双射线间距 0.0000866 m，最大三维闭合差 0.0000436 m。以上是数值自洽检查，不能用作实测精度。
- 主组合两景曝光边界相对 UTC、SCLK 最大绝对差分别为 0.138641、0.015259 ms。轨道、平台、右头连续段最小边界余量分别为 919.62、1,667.81、33,898.40 s。见 [时钟、姿态和探针对照](geometry.json)。30 条独立球交数值复核最大差 6.62 × 10⁻¹⁰ m，回投最大 0.0000651 px。ME 与 PA 坐标复算 FK 中已舍入的地球示例，最大差 0.461 m。

| 固定对照 | 110 个点层中双景有效 | 相对主组合任一景可见性改变 | 共同支持处最大平面位移 | 固定主像素反交径向差中位 |
|---|---:|---:|---:|---:|
| GRAIL、v02、PDS3 | 63 | — | — | — |
| 换常规轨道 | 64 | 2 | 13.153 px | +4.854 m |
| 换平台 v01 | 63 | 0 | 2.850 px | +3.896 m |
| 换 XML 行时 | 63 | 0 | 0 px | 约 0 m |

轨道和姿态选择有米级影响，不能按拟合结果重选组合。常规轨道相对主组合在 51 行中最大平移 17.70 m，v01 平台最大姿态差 17.77 角秒。读取 v01 时首次原始单位四元数检查失败，相关段最大平方范数误差约 3.58 × 10⁻⁷。仅对该对照先逐记录单位化再做球面插值，保留原始偏差和处理标志，未修改内核或主组合。首轮审计脚本还把全站专属的插值检查误列为探针字段，修正字段分工后重跑，阈值与样本未变。

**未完成的登记项** 为 CSPICE `sincpt` 独立核验。当前 py312 环境没有 `spiceypy`，本次没有读取额外的 `local/pkg`。已交付的是限定内核的直接读取器结果，`max_sincpt_m` 明记为空。仅在后续获准且已有可用库时，可用 `audit.py --engine cspice` 复核 30 条交点、完整 CK 链、四组合采样姿态与探针一致性，写到缓存中独立的 `cspice_*` 文件。当前未执行该分支，不能宣称已满足全部事前门槛。

全量站点计算一次，标准库逐轨复核全表统计，首、中、末站重算逐列一致，四组探针重算逐字一致，9 项测试通过。

## 给接手方

- `sparse` 只需 [读取器](support.py)、[每窗表](station_windows.csv) 及 [字段说明](SUPPORT.md)。`read_windows()` 返回保留冻结顺序的字典，键同 `window`。`windows_64_m` 只描述中心。四角加中心取 `supported_nodes(w)`。`check_support.py` 用标准库按轨重算统计，还需 [汇总](station_summary.json)。
- 完整姿轨计算在 **本机 12 号工作树根** 运行。缓存固定为工作树自身 `local/next_orbit`，由 [inputs.csv](inputs.csv) 核对名称、字节数和 SHA-256。`pair(shared=None)` 不搜索其他本机目录，不联网，不写入环境。每批仅开一次。退出后不得重用任何相机对象。独立拷贝本目录不能替代原工程，需已有 `reiner_orbit`、`orbit/pushbroom.py` 和锁定 Git 对象。
- `reference.py` 从本地 Git `50a371f` 按对象散列提取 E008 的右相机、实验检查和 `wide_stereo` 的 `Grid/Lines` 定义，跳过旧区初始化及文件读取。沿用 `907be6e` 的模型装载器，仅取本树已验证散列的推扫相机类、射线与交会函数。`gate.py` 只检查 `4d0dadb` 的指定六个公开位置文件和两项登记对象。无需切换分支或复制另一个工作树。

```python
import sys
sys.path.insert(0, "04_月球数据")
from next_orbit import runtime as orbit
from next_orbit.support import read_windows, supported_nodes

sites = read_windows()
w = next(iter(sites.values()))            # 登记顺序首站示例
lon, lat = w.lon_e_deg, w.lat_n_deg
with orbit.pair() as cams:
    seed = orbit.project(cams, lon, lat, 0.)
    sweep = orbit.envelope(cams, lon, lat, [-11000, 0, 11000])
    xyz_m = orbit.world(lon, lat, 0.)
    first, second = orbit.build(None, cams, lon, lat)
    view = first
    ray = view.grid.radial(0., 0.)       # 东、南米
    sample, line = view.project(ray, 0.)
    print(orbit.PIDS, w.site, seed, sample, line)
```

`build(None, cams, lon, lat, half=245)` 与 `build(orbit.wide, ...)` 等价。返回按 PIDS 顺序的两个时刻，两个都是右相机。`project` 返回每个产品的 `sample, line, inside, reason`，越列界可有有限外推值，必须判断 `inside`，无法求行根时坐标为空。`Lines.project` 默认行段或列界外为 NaN。`diagnostics=True` 可留越列外推，仅供核查。`Grid.radial` 按本站平行圈定义等距圆柱局部坐标。旧接口 `lonlat/local` 以目录纬度为标准纬线，接收东、北米，用于登记探针。球面指数角点与圆柱格点有微小的定义差异。

### 离线复核

```powershell
Set-Location -LiteralPath 'E:\毕业设计\lunar-gs\local\worktrees\12'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = '1'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$base = '04_月球数据/next_orbit'
& $conda run --no-capture-output -n py312 python "$base/gate.py"
& $conda run --no-capture-output -n py312 python "$base/inputs.py"
& $conda run --no-capture-output -n py312 python "$base/check_support.py"
& $conda run --no-capture-output -n py312 python "$base/test_camera.py"
& $conda run --no-capture-output -n py312 python "$base/audit.py" --verify
& $conda run --no-capture-output -n py312 python "$base/sites.py" --verify
```

`--verify` 逐字核对本机输出，跨平台浮点库可能改变末位。去掉该参数只写本工作树的忽略缓存，供比对。`test_camera.py` 含独立直线飞行人工双右、范围拒绝、输入清单、球面与公开几何表测试。一般复核不用执行 `acquire.py` 或 `transfer.py`。

## 约定、来源与限制

1. [交接锁](lock.json)保留 16 轨、436 站、1,015 帧、3,148 个点的公开身份及六字段有序摘要。所有 4,202 条同帧边、6,547 条跨帧边在所属窗内，按类别检验各轨权恰为 1/16。3475 轨跨 UTC 午夜，按轨首日计 16 日，点表覆盖 17 个自然日。旧区锁、所有命中查询轨、已知关联历元及保护圆核对未见已知冲突。不能据此排除未记录的开发暴露。帧是冻结时间键，未用 RDR 核对实际记录号。
2. 官方 PDS4 XML 与 PDS3 头部互验右头、版本、行列、时刻和指针。两份附着标签各只取字节 0–2047、2048–5063，四次 HTTP 206。复用同散列的公开 ES04 GRAIL SPK 和右头 v09 CK，其他内核核对 NAIF 校验表。见[源清单](inputs.csv)、[相机索引](index.csv)和[传输账本](transfer.json)。共 71 次串行，最短间隔 1.55276 秒，成功响应体 860,379,293 字节，含预留 865,621,911 字节。
3. 参考球半径 1,737,400 m，月心东经、北纬，`MOON_ME_DE421`。几何时刻 ET，关闭光行时和恒星光行差。未翻转全幅 5064 × 52224，原生零基，右头列距 −0.007 mm，光轴列零基 2495，焦距 701.57 mm。原标签 0.900800 ms。沿用项目四项行时系数，附加预行 1024，乘性修正 0.0045，加性和固定偏移为零，行中心 ET = 预滚时钟 ET + (1024.5 + 行号) × 0.0009048536 s。四项是固定模型设定，没有另取外部 IAK 或拟合位置。UTC/SCLK 对应首尾行边界，详列行中心差以免误用半行。
4. [直接读取器](direct.py) 限定本次固定内核类型及日期。LRO 相对月心 J2000 的 SPK 13 型 Hermite 插值，CK 3 型单连续区间按编码时钟短弧插值。相机转月固的矩阵为 J2000→ME 乘平台 CK 转置再乘右头 CK 转置。DE421 月球 PA 经 FK 31007 固定小角转 ME。星历及姿态统一用同一时刻。核验 CK 归一化、段界、时钟、FK 发布的 Earth 示例。另以旋转向量插值、平方基函数 Hermite、直线垂足球交独立复算 30 条光线。它们共享底层输入和部分坐标链，不提供外部绝对精度。
5. [合成探针](geometry_samples.csv)每种控制取目录、登记首站及相对首站 ±1024、±2048 m 各四角，共 10 处 × 11 层。历史字段 `overlap` 仅为首站代号，不以可见性选择。主组合为 GRAIL GRGM900C L600、平台 v02、右头 v09、PDS3。逐项改用常规轨道、平台 v01、XML 行时，保留可见性改变。`versus_main` 在两组合同时支持处比较像素，并将主组合合成像素用对照组合反交。`pose_change` 对每景均匀 51 行比较位置和姿态。
6. 全站种子固定在零高。高度层 −11 至 +11 km，每 250 m 一层。中心每层用原始推扫求根，中心及四角用相邻行扫描平面插值，交叉检查两端及零高的原始投影。取同一高程的双景交集。`z_noise_m_per_px` 是四个原生坐标具有独立单位等方差误差时的局部雅可比伪逆高程行范数，不含系统误差。支持不能保证地形可见性、纹理、真匹配或实际高程有效，禁止据此重选或删站。
