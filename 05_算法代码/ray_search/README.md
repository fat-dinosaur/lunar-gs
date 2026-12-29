# 不借邻域初值的影像候选

[E056 问题与结果](../../06_实验与结果/records/E056/) · [匹配公式、先例和门槛](../../06_实验与结果/protocols/E056_影像候选.md)

目标是先检验双目照片能否产生接近参考的候选，再研究三维选择。C++17 计算 5×5 特征，以及不同尺度、斜率、行错位下的匹配代价。每个代价体按候选斜率的相位重新编号，矩形求和时窗内格点随相位改变视差。低 20 位保存代价和，高位保存无效计数。最大窗为 31×31，代价和小于 2²⁰，无符号 32 位前缀和即使回绕，矩形差也能精确恢复。每个视差保留最低代价的斜率，后按不同视差计平票。
搜索对比只在相同有效查询点上进行。输入是图片、有效位和地址，不含初始深度或扫描。旧深度文件仅用于匹配地址和后续分层。

在根目录的 py312 环境用 `python tools/lunar.py reproduce E056 --out local/replay56` 重算公开表和判据。原始文件不在 Git 中。完整重跑在本目录，需 MSVC、Windows SDK 和与旧记录散列相同的输入。变量分别指 POLAR 11 本地目录、E044 的预测目录、E049 训练输出目录及新的临时文件位置。每次用全新输出。下例假定已激活 py312，另需 NumPy 与 SciPy。

```powershell
pwsh -NoProfile -File ./build56.ps1 -Output $build
$lib = Join-Path $build 'search56.dll'
python check56.py $lib
python trial56.py $lib "$polar/run" $run
# 核对 $run/predictions.json 与公开清单一致后方可加入评分
python score56.py $polar $photo $e49 $run $scores
python archive56.py archive $scores $public
```

简单直接求和实现独立核对 384 份峰记录及无解、平票和整数回绕。
重建本地库可能改变二进制指纹，此时作为独立复现分支另行锁定和核验，不替换原记录。
