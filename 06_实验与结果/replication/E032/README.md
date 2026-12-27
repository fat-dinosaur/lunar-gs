# E032 的三层核查

数据来自 [NASA PDS 的两幅 LROC NAC CDR](../../../04_月球数据/primary_reader/SOURCES.md)，[归档及标定出处](../../../04_月球数据/primary_pilot/)按现行任务引注列示。[登记](../../protocols/E032_主选A.md) 明确了范围。这里保留轻量派生记录，不分发原始影像或相机内核。

1. **公开汇总重算**。仓库根目录、项目的 Python 环境运行 `python tools/lunar.py reproduce E032 --out local/replay32`，目标用新目录。从 [两景回执](receipt.json) 和 [15 份记录](windows/) 检查位置、格点数、峰簇、拒判与五种位置关系，重新生成 [结果](../../records/E032/) 并比对散列。此步无需联网，无法从摘要还原逐点相关或检验历史请求。
2. **本机整条曲线**。在仓库根目录把本目录加入 Python 模块路径，执行 `import archive32 as a` 与 `a.verify_arrays(a.f.CACHE / "screen01")`。在 75 组数值上逐项复算掩膜、局部极大、区间、签名和首个最大值，再以 `a.aggregate` 检查汇总。曲线签名对有限浮点数作十亿分之一量化，原始数据、标签和矩形摘要直接取字节散列。全曲线和像元不进 Git。
3. **从公开源重取**。先按 [相机](../../../04_月球数据/repeat_projection/) 与 [读取规格](../../../04_月球数据/primary_reader/) 配好 A 期公开几何、SpiceyPy 及 requests。在根目录运行下列命令。保留已有缓存，新扫描目录名不能与旧目录重合。首次复算以同一版本为目标，若来源更新或 ETag 不同须另案记录，不能重写原回执。

```powershell
python 04_月球数据/primary_pilot/fetch32.py --online
python 04_月球数据/primary_pilot/scan32.py --folder screen02 --workers 2
```

在已激活的项目环境中执行。把第二步的 `screen01` 改为 `screen02`，逐窗核对 `windows` 下 15 份 JSON 及 `receipt.json`。不同平台若浮点量化有差异须定位到具体曲线和判据。`archive32.index()` 只用于首次保存，它会拒绝覆盖字节不同的文件。每份 `kNN.json` 对应北向 $256(\mathrm{NN}-7)$ m，矩形和字节区间均采用左闭右开索引。格点标签是所试的径向偏移，单位 m。第二轨东西南北的查询变化不代表测得的相机误差。
