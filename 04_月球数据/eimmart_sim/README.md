# E020　EIMMARTA 双右人工五例

[预登记](PLAN.md)与[机器配置](plan.json)于 `db76381` 提交。基准代码 `160d60a`，窗口来自 `b7c22a4`。人工生成的目的是在将来的同一相机几何下检查算法和交接。未打开实拍像素、测高、实地真值、原始核和其他保留样本。**当前已完成替身开发测试，实际姿态及正式五例均未运行。** 未抽正式种子。原生几何、程序及统计规则全部就绪后，种子仅由 00 独立产生、事前承诺并保管。

## 接口

将 `04_月球数据` 加入模块搜索路径。沿用 E014 的模块分工，外部调用可用如下形式。

```python
from eimmart_sim import recipes, simulate, windows
from eimmart_sim.handoff import inputs, METHODS

split, (case,) = recipes.load_cases()
# 仅在总控完成原生几何准入后执行开发例
with simulate.pair() as cams:
    spans, coverage = windows.audit(cams)
    image, truth, diagnostics = simulate.arrays(cams, case)
# 只有 image 允许传入预测进程
lon, lat, strips = inputs(image, eimmart_pair)
```

1. [recipes.py](recipes.py) 逐字节核实[母表](../eimmart_region/centers.csv)的 LF 规范 SHA-256 为 `592e08df1cb39a1a1a31487e7901b7d8d4d0624aac31e0ff59b6e6bc2b95bfc7`，364 窗、13 轨。开发窗 `9686-279-3` 位于 65.73926715°E、24.13704535°N。`load_cases` 仅供这一公开开发例，传入路径直接拒绝。正常模块没有抽正式样例的入口。
2. [windows.py](windows.py) 沿用双景 64 px 内缩、±11 km 高差搜索、250 m 粗采与 0.1 m 边界夹逼。`audit` 是几何预检，不能取代 12 的完整稳定性表。正式使用 `eimmart_orbit/station_windows.csv`，须有 `site,orbit,lon_e_deg,lat_n_deg,stable_64,interpolated,windows_64_m`，顺序与母表一致。其余字段不用于选站。`windows_64_m` 是米制 JSON 区间列表。程序对 364 行逐一核对，检查五纬带和互异轨道的联合可行性。`23da0e3` 静态复核通过，窗口表 SHA-256 为 `3b1a2b0ba60d60e918ba1c5877079493eba73f2f4e13979befc5b90fc7ea8fac`。开发站在整个 [−11000,+11000] m 搜索范围内有支持。308 窗合格，排除开发轨后五带依次为 38、54、54、63、71 窗，各有 10、9、10、11、10 轨。可行的五带异轨分配共 34,832 种，按不计顺序的轨道集合去重为 792 种。只计数，未抽样。
3. [simulate.py](simulate.py) 保留 `Surface, Albedo, render, support, arrays, generate`。使用 [E014 解析地形与辐射](../next_sim/physics.py)和[原探测器](../next_sim/simulate.py)实现。以独立函数命名空间注入新相机编号、站表及同物理配置，原模块全局量不变。[physics.py](physics.py) 和 [checks.py](checks.py) 兼容原导入。开发站位置随试区变更，公开开发人工参数保持不变。[E020 相机源码](../eimmart_orbit/runtime.py)只支持 CSPICE，主组合为 GRAIL、PDS3、平台 v02、右头 v07。它从 [next_orbit.runtime](../next_orbit/runtime.py) 导入 `construct` 并复用该处的 `Cameras` 类型。按该接口修正了预案中暂定的 direct 后端及类型检查，抽样规则、物理参数和阈值未改。仅静态核对，未加载相机或核。
4. [handoff.py](handoff.py) 的 `inputs(image, jp)` 只接受五字段，十法顺序为 `plane, stereo, prior, gs, inverse, joint, traditional, p_direct, p_gs, p_inverse`。图像文件以 `allow_pickle=False` 读取。真实评分、六法主域、D5、压力、斑贴片规则均由外部模块定义，此处不删行、不改顺序、不读取评分值。

| 文件 | 内容与单位 | 可见方 |
|---|---|---|
| `image.npz` | `if_image` 为 float32 [2,400,5064]，零基列 [24,5024) 有限，两侧 NaN。`pid` 为 Unicode 双右编号，`line0` 为 int32 首行，`lon_E,lat_N` 为 float64 度标量 | 算法只收该文件 |
| `truth.npz` | 相同经纬度，加 float64 的 `height_m[129,129], spacing_m, row_bias_px`。参考球半径 1,737,400 m，格距 1.5 m，格心 [64,64]，列东行南 | 保管及独立评分 |
| `checks.json` | 完整支持、射线回投、径向误差、图像及真值摘要等 | 保管 |

双右顺序是 M1098408548RC、M1098422839RC。原生首行为零高中心的投影行取最近整数再减 200。第二景观测行等于原生投影行加偏行，反求位姿时从观测行减偏行。所有 16,641 个真格均按两相机逐点检查。保留 E014 的太阳扰动、反照率、PSF、响应、噪声及所有生成参数，不以结果择窗。

## 本次实测

在本树根目录，以 PowerShell 7 和 conda 的 py312 运行。各命令均禁止生成解释器字节码。实际测试在进程内限制为单线程。

```powershell
$Sim = '04_月球数据/eimmart_sim'
conda run -n py312 python -B "$Sim/release20.py" self-test
conda run -n py312 python -B "$Sim/development.py"
```

- [原 7 项自测](test_gate.py)通过。包括开发入口拒绝放行，人工窗口错行、坏摘要、无效端点、非稳定及不够异轨时拒绝，几何和网格、十法输入白名单、占位键和断点恢复。模拟第三件中断，调用序列为 1、2、3、3、4、5。已封存的前两件不重算，改写副本或绑定会报错。这里只用占位字节，无正式处方。
- [5 项适配测试](test_adapter.py)通过。共 12 项。按 `122d5a8` 的 `inputs.csv` 核验 `both + grail + v02 + v07` 共 16 项，分别为 4 个标签与 12 个核。[camera.py](camera.py) 在打开前、上下文内、关闭后检查 CSPICE 池 0 → 12 → 0。替身另测非空池、缺项、切换后端、错误姿态、异常退出与未清空。此轮只读公开清单和支持表，未加载 `spiceypy`、`eimmart_orbit.runtime` 或真核。`support.read_windows()` 无需作为本模块的依赖。
- [人工轨迹开发例](development.py)取 [E014 理想化双右夹具](../next_sim/development.py)的恒速模型与人工太阳。共 400 万条科学列光线，抽查 300 条投影往返，最大回投误差约 1.48×10^-10 px，最大径向残差约 3.41×10^-7 m。真格最小条带裕量 124.88 px，正确偏行、反号、忽略偏行时相关系数分别为 0.99256、0.12269、0.45297。仅表示替身模型内部闭合。真实照明、真实轨迹、真实高度窗均未由该测试确认。
- 两次独立生成与一次回读复算一致，[fixture.json](fixture.json) 的 SHA-256 为 `a44c9a5cbfcfaf4e48b39f0a97b2b3a0aecd287de12ec9b88100f86bbb7b0492`。首次含双次渲染的进程峰值工作集 226,979,840 字节，回读复算 215,306,240 字节。原生核运行的时间和内存未知。

## 总控接入顺序

- 12 的核与运行接口通过后，由总控用 `simulate.py` 的默认开发模式检验原生开发窗，首次写入忽略目录 `raw/dev/1`，随后用 `--verify` 逐字节复核。不要向预测端直接开放该目录。程序如实报错，不自动回退到人工轨迹。
- 由总控提交完整协议、相机及支持表并固定窗口指纹，再独立抽取和承诺正式种子。正式操作见 [保管命令](RELEASE20.md)。当前工作未触发正式入口，也未调用其他会话。
