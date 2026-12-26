# E014 影像和隔离接口

仅为离线执行做准备。未经总控另行授权，不能访问原件、启动正式作业或评价。开发只用人工替身。禁止在 96 km 区域内选参。

## 给 jackson_image

在 `05_算法代码/jackson_image/predict_track.py` 把 `str(c.HERE.parent/"jackson_stage")` 插到模块查找路径前端，先从 `prediction_stage` 调用 `check_stage(job_sha256, for_prediction=False)`，再依次导入 `sensor`、`spiceypy` 和相机运行模块。应在同一进程内保持导入方式一致。两个文件都将兄弟目录 `jackson_image` 加到搜索路径，以便找到同一 `contract` 和 `delivery`。所有相对路径按仓库根保留。作业根固定为 `local/external/E014/image_run`，执行和封存须在该副本根工作，使用 `-B`。

- `check_stage(job_sha256, for_prediction=False)` 返回 `job.json` 解出的字典。默认只检源清单、作业身份和目录边界，允许离线重封时大文件已移走。预测入口必须用 `for_prediction=True` 复核全部文件与环境。`sensor.images(rt, job_sha256)` 自行强制调用后者，只在完整隔离副本内返回两个只读映射。禁止在根仓回退查找。
- `sensor.geometry(cams, model, position)` 用 `model.rt.project(cams, position["lon_E"], position["lat_N"])` 的默认零高结果。`sensor.native(cams, model, position, pair)` 返回按 `M1112885551RC`、`M1112899753RC` 固定顺序排列的两个 `model.Strip(data, top)`。沿用 E008 零基行列、偶数舍入减 200、连续 400 × 5064、`left=0`，不翻转、不裁列、不根据像值平移。几何检查半宽与预测读带半宽独立。
- 保留带符号小端 16 位、头长 5064、有效 DN ≥ −32752、列 `[24,5024)`、I/F 系数 `3.05185094759972e-5`。无效处记 NaN，输出 float32。越界和标签异常停机，不替换站点。
- `sensor.describe(cams, model, station, strips)` 返回 `zero_height, line0, actual_line0, finite, strip_sha256`，散列用 `delivery.identify`。实景像元不得写入回执。
- 预测包采用 `E014.image-only.1`。每个进程一条 CPU 线程，原序站号 `001` 至 `436`。执行入口与结果封存由 `jackson_image` 实现。本目录不运行求解和评分。

## 给总控

以 `06_实验与结果/protocols/E014_sources.json` 和外部传入的该文件 SHA-256 为信任起点。预冻结白名单必须含公开程序、几何、协议以及全部输入文件摘要。只允许核总控指定的 E014 人工五例汇总承诺，须至少四例合格、危险首峰为零且明确通过。未通过前禁止探查任何资产。副本不含其他测区输入、评分程序、汇总原件、真值、实测量和版本库。只允许显式列举的两件 CDR、主解标签和内核、固定 SpiceyPy 运行文件。[白名单](whitelist.json)中的 `fixed` 已锁定 66 项公开依赖，`at_freeze` 已清空。这些文件连同 `E014.json`、本约定、白名单和三份运行源码一并写入 `prediction`。`inputs` 只允许列出的精确目标路径，按 `sha(encode(inputs(ROOT)))` 写入签发记录 `assets_sha256`。

`next_orbit/support.py` 与 `station_windows.csv` 由影像组对接。只允许影像组向独立稀疏旁证显式传入获准的稳定 64 px 区间。`sensor` 不读区间表，不得据此改变零高裁带、密集搜索或拒判。

稳定依赖依据 `ab3f32c` 的 E008 `pins.json`、`7d06457` 的 `jackson_pair/{sources,camera_sources}.json` 与 `225644b` 的 `next_orbit/inputs.csv`。主解筛 `both/grail/v02`，4 份标签与 12 个内核共用 `local/next_orbit`，2 份 IMG 位于 `local/next_images`，10 份 SpiceyPy 运行文件保留 `local/pkg/Lib/site-packages/spiceypy` 下相对路径。`0ebd215` 的几何读取契约与 `56b2a3b` 的 436 窗稳定区间表按原字节固定。交接未齐时不得从别处查找旧站表、输入或未入库源码。

相机使用主解 `direct`。`7d06457` 中影像入口仍导入 SpiceyPy 做空池检查，故保留其 10 个文件。`sensor` 在隔离根首次导入时先检查已核验作业和这些文件，再用 [history.py](history.py) 将 `next_orbit.reference.git` 绑定到已验证查询的只读副本。必须在 `next_orbit.runtime` 和 `next_orbit.gate` 导入前完成。实际打包时已在发放仓库核对历史提交、亲子关系和原始对象，副本中不调用 Git。任意额外查询、预加载相机或换用父仓均拒绝。详见[交接说明](README.md)。
