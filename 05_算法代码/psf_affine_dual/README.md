# E021 B 路单窗位移外包

[开发结果与失败边界](RESULTS.md) · [机器可读汇总](development.json) · [连续域证明](PROOF.md)

适用于全轴一维高斯加箱核、未知共用增益和零点。每帧长度为 9 或 17，按从左到右排列。第二帧采样位置为 i+d，正号表示采样点右移。增益范围 [0.75,1.25]，零点范围 [−0.125,0.125]，两帧读数误差上界相同。第二帧允许超出 [0,1]，请传原读数。任意可测的共同辐射限在 [0,1]。模型、声称范围和预算见 [预案](PLAN.md) 与 [证明](PROOF.md)。

## 接入

调用方在同一源码树把 `05_算法代码` 加入 Python 搜索路径。随本包一起保留相邻的 [psf_displacement](../psf_displacement/__init__.py) 和 [proof.py](../psf_displacement/proof.py)，取自本项目 `bc23e38`。推断不需要数据目录、生成器、文件读写或组间状态。生产调用只使用本包的 `__init__.py` 和 `proof.py`。NumPy 用于固定点核表和向量运算，SciPy 只用于 LP 提议。不得在推断进程导入开发脚本。

```python
import json
from psf_affine_dual import interval, certify, verify, safe_step

lo, hi = interval(y, z, eps)
# 若需存证，可直接调用 certify，避免再次搜索。
proof = certify(y, z, eps)
wire = json.dumps(proof, allow_nan=False, separators=(",", ":"))
lo, hi = verify(y, z, eps, json.loads(wire))
direction = 1 if lo > 0 else -1 if hi < 0 else 0
updated = safe_step(0., proposal, (lo, hi))
```

- `interval` 返回两个 Python 浮点数，单位格。未能定位或发现冲突时为 `(-0.5,0.5)`。输入长度错误、非有限数、负 eps 等违反契约的情况抛出 ValueError。
- `certify` 返回可直接序列化的字典。`status` 为 bounded、unknown 或 conflict，`interval` 为位移外包，`gain` 为必要增益区间，`cuts` 为整段排除证据。主法 `inflated` 字段保留膨胀基线外包。独立对照另用 `mode="inflated"` 或 `mode="difference"`，后者不计算膨胀包。验收主法时请检查 `proof["mode"] == "affine"`。
- `verify` 校验所附证明并返回重新计算的二元组，失败抛出 ValueError。读取原始观测与 eps 的精确数值，不能用格式化后丢失精度的打印值替代。证书证明排除有效，不负责输入来源认证、优化完整性或可行性见证。
- `safe_step(initial,proposal,hull)` 只允许从初值向最近可行外包点走且不越过。初值已在外包内就拒更。另有 `project(proposal,hull)` 直接将提议夹在外包内，它保护的是相对原提议的误差。

## 单核复现

在本工作树 `05_算法代码` 目录的临时 PowerShell 7 进程运行。开发脚本固定使用 `bytes(range(32))` 和组 0 到 3。脚本无任意种子、输入路径或正式数据入口。

```powershell
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = $env:OMP_THREAD_LIMIT = '1'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run -n py312 --no-capture-output python -B -m psf_affine_dual.test_affine
if ($LASTEXITCODE) { throw 'test failed' }
& $conda run -n py312 --no-capture-output python -B -m psf_affine_dual.development
```

默认只打印结果，首次记录时使用 `--save` 独占新建同目录的 development.json。默认重跑不会覆盖记录。Windows 峰值采用 psutil 的 peak_wset。测试额外依赖本组 [独立核表复核](../psf_displacement/audit.py)，开发运行另用 [生成器](../../04_月球数据/psf_pairs/__init__.py)、threadpoolctl 和 psutil。
