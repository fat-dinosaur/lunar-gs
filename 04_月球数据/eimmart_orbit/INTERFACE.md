# E020 隔离环境接口补充

基于本树 `122d5a8` 的公开表和 `cf08492` 的 `05_算法代码/eimmart_image/predict_track.py`。以下为读取窗口、导入几何和打开默认相机所需的依赖清单。没有改变任何已算表、站序、几何判据或相机代码。本次未进入预测、封存、像元或原件读取流程。

## 1　只读窗口

仅需 Python 3.12 标准库和 `04_月球数据/eimmart_orbit/{support.py,station_windows.csv}`，不依赖 Git、内核或 next_orbit。把本树 `04_月球数据` 放入模块路径后可直接使用。

```python
from eimmart_orbit import support
windows = support.read_windows()
w = windows["1168-543-3"]
assert w.stable_64 and w.interpolated == "checked"
bounds = [list(pair) for pair in w.windows_64_m]
assert bounds == [[-11000.0, 8995.05615234375]]
```

- `read_windows(source=None)` 默认读同目录表，也接受 CSV 路径或文本流。返回按原序的 `dict[str, Window]`，键为 site，对应 centers 的 window。冻结数据类的字段名、类型和顺序与 next_orbit.support.Window 相同，两个模块各自定义类型。site、interpolated 及两条 mask 为字符串，orbit 为 int，经纬为 float，stable_64 为 bool，windows_64_m 为浮点二元组组成的元组。旧的 `stations()` 和 `support(row)` 用法保留。
- 锁定 364 行前六字段的有序摘要，检查双景中心区间和 89 位节点、计数、五点子集及缺失状态。摘要只锁身份和次序，完整文件身份仍须按冻结版本核对。预测沿用 `approved_bounds` 的中心区间，不能用角点掩码代替。稳定标记、插值状态由调用方继续把关。
- 单独验证读取器时运行 `python` 的 py312 入口如下。该自检额外读取同目录 station_summary.json 和 eimmart_region/centers.csv。实测三个读取入口等价，提取 `cf08492` 原 `approved_bounds` 在公开中心表逐窗检查 364/364 一致，缺行、错序、身份、范围、状态、掩码等 10 组损坏输入均被拒绝。

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python '04_月球数据/eimmart_orbit/support.py'
```

## 2　公开代码与 Git 依赖

以下路径均相对工作树，按步骤累计。隔离程序应使用 `from eimmart_orbit import runtime` 的包导入，避免与影像侧的同名 contract.py 冲突。要允许 Python 在工作树根目录调用本地 Git 子进程并读取其对象库。使用可独立访问的公开对象，禁止缺失对象时联网补取。即使只导入 runtime，纯文件拷贝且没有可解析的 Git 历史也会失败。

| 步骤 | 公开工作树文件 |
| --- | --- |
| `eimmart_orbit.contract` 导入 | `04_月球数据/eimmart_orbit/contract.py`、`04_月球数据/next_orbit/{reference.py,plan.json,inputs.py,gate.py}` 及 NumPy。inputs 间接导入 gate，不执行 E014 的 locked |
| `contract.locked()` | `04_月球数据/eimmart_region/{audit.json,exclusion.json,centers.csv,spots.csv,cameras.csv,edges.csv}` |
| `eimmart_orbit.runtime` 导入 | `04_月球数据/eimmart_orbit/runtime.py`、`04_月球数据/next_orbit/runtime.py`、`04_月球数据/reiner_orbit/{__init__.py,runtime.py,support.py}` 及 SciPy |
| `runtime.pair()` | 上述 locked 文件、`04_月球数据/eimmart_orbit/inputs.csv`、`04_月球数据/orbit/pushbroom.py`，后者按 LF 核对模型 SHA-256，另需下列相机依赖 |

必须能解析两组指定历史对象及相应目录树、文件 blob。新提交的 SHA 不能代替代码中锁定的 SHA。

1. `b7c22a4f4682b3cec7603544239b3305ad25b180`。导入 contract 时 `git show <提交>:04_月球数据/next_orbit/plan.json`，调用 locked 时同样读取上表六个 eimmart_region 文件，与磁盘文本比对。保持 UTF-8 与 LF，不能改写 CSV。
2. `50a371f3ea74dc592e2521ec46f30340568ded9d`。导入 runtime 时 `git rev-parse <提交>:<路径>` 再 `git cat-file blob <对象>` 读取 `04_月球数据/lunokhod_orbit/runtime.py`（`f5d2877c815f0711161fd0e1401ee853951f13ef`）和 `05_算法代码/wide_stereo/geometry.py`（`0bcddb87dda2b0fc3381a10dc390c35a474110c2`）。只按 Git 对象读取这两个历史文件。默认相机不调用 E014 数据门控，不需要旧实景、旧预测或旧相机缓存。`cf08492` 仅用于核对预测接口。

## 3　打开主组合时的额外依赖

以下按已提交的 runtime.load、inputs.csv 与调用方静态核对。本轮只实测公开表、contract.locked 和 runtime 导入，未打开本地相机资产。`predict_track` 核对 `local/pkg/Lib/site-packages/spiceypy/__init__.py` 的位置及 8.4.0 版本，需要该包自带的 CSPICE 动态库。默认 `pair()` 需空的进程内核池，从工作树根运行，缓存路径须是真实文件、能形成 ASCII 相对路径。`inputs.csv` 保持完整 19 行，默认只使用 solution 属于 both、grail、v07、v02 的 16 项，按长度及 SHA-256 校验。

- `local/eimmart_orbit/` 下的四个文本元数据文件为 `M1098408548RC.xml`、`M1098408548RC.lbl`、`M1098422839RC.xml`、`M1098422839RC.lbl`。
- 同目录九个公共核为 `naif0012.tls`、`lro_clkcor_2026259_v00.tsc`、`pck00010.tpc`、`moon_pa_de421_1900_2050.bpc`、`moon_080317.tf`、`moon_assoc_me.tf`、`lro_frames_2014049_v01.tf`、`lro_lroc_v20.ti`、`de421.bsp`。
- 同目录三个主组合核为 `lro_sm_25_grgm900c_l600.bsp`、`lrolc_2012213_2012245_v07.bc`、`e020_v02.bc`。不需其他三项对照核、临时分段、账本或原始图片即可打开几何相机。此清单不涵盖预测器自身的算法、影像或封存依赖。
