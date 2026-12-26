# E022 双右密集输入扩行接口

在同一冻结树的绝对原生路径上导入 `04_月球数据` 和 `05_算法代码`。py312 单进程、单线程 CPU。主调仍按 [E020 接口](../eimmart_pair/INTERFACE.md) 传入同一对产品、起行、位置、相机与旁证窗口。只更换模型及诊断的包名。以下是正式冻结后由外层调用的接口示意，本目录自测不打开核池。

```python
import aperture_pair as model
from aperture_pair import diagnostics

assert model.PIDS == ("M1098408548RC", "M1098422839RC")
assert model.METHODS == ("plane", "stereo", "prior", "gs", "inverse", "joint",
                         "traditional", "p_direct", "p_gs", "p_inverse")
strips = (model.Strip(data0, top0), model.Strip(data1, top1))
with model.rt.pair() as cams:
    result, maps = model.solve_pair(cams, lon, lat, strips)
    annotated = model.independent_route(cams, lon, lat, strips, result, bounds=windows_64_m)
    if result["status"] == "ok":
        views = model.build_views(cams, lon, lat, strips)
        checks = diagnostics.check_projection(views)
        motion6 = diagnostics.motion_errors(views, maps, six_only=True)
        motion10 = diagnostics.motion_errors(views, maps)
```

- 东经、北纬用度。两片均为 400×5064 未翻转原生浮点数组，绝对首行从零计，缺失为 NaN。保留原生科学列区间 [24,5024)，第二景行偏按实测减名义。姿轨主解沿用原 `eimmart_orbit` 的 E020 身份和 CSPICE 默认项。没有新核或替代解。
- `rt` 和 `core` 在首次访问时绑定。可在同一进程同时导入 `eimmart_pair`，两个包各有求解器缓存，共用 E020 的相机入口、`Strip` 类型和原估计器。调用方管理唯一的相机上下文。模型不修改旧包或全局路径。通过 `aperture_pair.solver.Solver(runtime, identity)` 可显式构建人工测试对象。
- `model.core.cropped` 保持原精搜裁片语义。**仅** `model.core.volume` 的私有 `cropped` 绑定会保留每景全部输入行。其返回的 `local` 同时用于带通后的密集相关和未滤波平面重投影。详见[证明和自测](CHECKS.md)。
- 保留 `ROOT, N, SPACING, SIX, UPDATES, native_strips, orientation, sparse_witness`。高度为相对 1737400 m 的径向米，129×129、格距 1.5 m、中心 [64,64]，列东行南。成功时十法域用 `maps["common"]`，六法域用 `maps["common6"]`。失败时保留状态与已有判据并返回空 maps。方法、掩码、评分和 13,313 格门槛均按原协议。旁证不会反向修改求解，省略 bounds 等价空列表。外层继续负责协议、共同域检查、记账和评分。

## 冻结与封包

同树保留本目录 `__init__.py`、`bindings.py`、`solver.py`、`target.py`、`diagnostics.py`、`sources.json`、`camera_sources.json`。审计时带上本说明及登记、证明、人工自测。正式入口不导入人工自测。

1. [sources.json](sources.json) 的 `sha256_lf` 包含 E020 原 23 份计算依赖与 `eimmart_pair` 的七份 Python 源码。另需 `upstream_sha256_lf` 所列 **两份原清单**，不可用 E022 的清单覆盖。相对路径从整合树根目录起算。
2. [camera_sources.json](camera_sources.json) 保持 E020 的十份相机源码记录。两个本地清单的 LF 摘要固定在 [bindings.py](bindings.py)。导入、构建 core 和调用加载器时核对摘要及源位置，拒绝间接路径、变更或缺失。生产外层还须冻结本目录运行文件。
3. 调用保持 E020 的私有源装配。若密集核或其中 `cropped` 的全局读取命中次数不为一，或查到首峰、精搜、密集体、平面重投影接线不符，绑定即失败。旧模块的全局字典不被写入。这里检查冻结代码和初始绑定，运行期间须保持同树只读。
