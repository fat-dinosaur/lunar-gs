# E022 影像签收

[签收入口](contract.py)用标准库读取 `out/sealed`。几何输入、边编号、方法顺序、D5 与压力字段沿用 [E020 字段定义](../eimmart_image/SCHEMA.md) 的“文件与键”“支持与读数”“压力表”。这里另定身份、作业核验和授权。E020 保留原失败记录，不能提供本次作业或准入。

| 项目 | E022 固定值 |
| --- | --- |
| 签收、配对汇总 | `E022.image-only.1`、`E022.paired.synthetic.1` |
| CDR 顺序 | `M1098408548RC`、`M1098422839RC`，均为右相机 |
| 输入与求解器 | 两幅 400 × 5064 原生图带。实景只调用 `aperture_pair`，不执行旧臂 |
| 位置 | `001` 至 `364`，13 轨，883 帧，3,374 斑，5,648 同帧边，8,179 跨帧边另报 |
| 方法 | `plane, stereo, prior, gs, inverse, joint, traditional, p_direct, p_gs, p_inverse` |
| 域 | `common, fixed, common6`。格数上限 16,641，支撑满足 `common ⊆ common6 ⊆ fixed` |
| 物理量 | 1.5 m 网格，向南行、向东列，1,737,400 m 基准球，径向米。D5 直径 5 m，压力半径 3、6 m |

`binding(station, job, role="evaluation")` 只接受 E022 定义，`verify_receipt(r,b)` 复验签名、方法、键、共同支撑和缺测。每窗 `out/NNN/` 保存 `maps.npz, pressure.npz, receipt.json`。拒判保留原键及空域。封存先重算全部 364 份数组、统计和图带身份，再写 `out/sealed/NNN.json` 与 `prediction.json`，已有文件只接受完全一致的内容。每份公开回执只列图带与投影的摘要。每次评价必须使用独立核验得到的 `eligibility`。`common6=true, common=false` 表示仅六法准入，十法字段保留用于核验，不能据此交付正式十法结论。

`read_seal(directory, prediction_sha256)` 返回 `manifest, rows`，验证全部回执、作业结构与新协议摘要。独立下游用 [verify_public.verify](verify_public.py) 另验总控持有的三个摘要，按[发放合同](../aperture_stage/INTERFACE.md)重新读取公开冻结和双臂两组总报告，再验证水平键、原权与可选压力表。不能只看汇总中的布尔值或把包内自报摘要当外部批准。

```python
from pathlib import Path
import sys
sys.path.insert(0, "05_算法代码/aperture_image")
from contract import read_seal
from verify_public import verify

manifest, rows = read_seal(Path(sealed), prediction_sha256)
stats = verify(Path(sealed), prediction_sha256, job_sha256, sources_sha256, pressure_root=None)
```

以上在独立进程运行，`sealed` 为已公开的回执目录。传入 `pressure_root` 时它须指向存有 `NNN/pressure.npz` 的投递目录。审核不需要加载求解器、姿态核、实拍影像或测高数据。配对面积假设只在人工检验中成立与否，实景运行不能给出新旧臂的配对高程优劣。
