# 复算说明

本目录只依赖项目源码和已有的 Python 科学计算环境。需要带有 `05_算法代码/src/lunargs` 的主仓对应版本，见 [复核设计](design.md) 和 [运行记录](record.json)。工作树中的脚本通过 `--repo` 只读导入固定摘要的源码，不读取其他试验的统计输出、地形缓存或模型。单线程 CPU，未使用 GPU。脚本对并行库的设置仅作用于自身进程。

在 PowerShell 7 从本专题工作树根目录、已激活的 conda `py312` 运行。这里 `$repo` 解析到本工作树外的主仓。若已合入包含相同源码的主仓，改用当前仓库根目录或省略该参数。

```powershell
$repo = (Resolve-Path -LiteralPath '../../..').Path
Set-Location -LiteralPath '02_高斯泼溅学习/fair_ablation'
python -B run.py --repo $repo
python -B analytic.py --repo $repo
python -B verify.py --repo $repo
```

- [control.py](control.py) 核对 LF 规范化的 SHA-256、实际导入位置和单线程。构造反向求交、数据项开关及候选路径。`same_state` 比对原始高度、辐射、校正目标、权重、信息代理、增益、预条件器、边界、动量和学习配置。传统组借用候选的数值优化代码，不依赖候选的前向成像实现。
- [run.py](run.py) 顺序重算两块开发地形。运行会刷新本目录的 `cells.csv`、`means.csv` 和 `record.json`。每完成一格保存累计逐格记录。先生成该格的三份独立预测，评分时才取交集、区域和真值。未保存图像或模型。原始散列按 P、M、F 输入顺序拼接 float32 数据。若支持不足，保留逐格记录并拒绝汇总。
- [analytic.py](analytic.py) 只运行解析算例。包括已知辐射波、三种成像的方向导数和条带梯度、公开入口一致性、锚定等价、增益途径、参考尺度及遮挡。结果写入 [analytic.json](analytic.json)。
- [verify.py](verify.py) 读取本次摘要和表，核对 16 格、每格 10 种读数、三世界有符号误差、共同与自身覆盖、绝对误差及均值。另写入 [stress.json](stress.json) 的高度扰动频率、周期反例和米制尺度结果。无需再次拟合地形。此检查无法仅从标量表重新计算逐像素 MAE。主试验原程序不参与本次重算。
- 输出为 CPU 数值。候选组原开发说明使用 CUDA 批处理。本复核仅在 CPU 上检验自身入口一致性，不能把跨设备末态的小差异直接解释为程序错误。

## 表格口径

[逐格结果](cells.csv) 中 `seed, angle, diameter, changed` 标识母地形、对称角幅值（度）、直径（米）和第二视图是否变光（1 为变光）。`coverage, rim, floor` 为十种输出与三个世界共同有效内窗、缘带和底区的覆盖比例，`coverage_X` 为本方法在 X 世界自身的内窗覆盖。分别以 P、M、F 标识真实坑、同貌背景、普通背景。

`truth_X, pred_X` 为真实、预测的缘底中位高差，`e_X` 为预测减真实，保留正负。`mae_X` 为内窗高程绝对误差均值。`loss` 是 $|e_P-e_M|$，`paint` 是 $|e_M-e_F|$，`mae` 为三世界 MAE 等权平均。所有高程量均用米。`inputs` 为输入摘要。

[每母地形均值](means.csv) 对八格等权。注意该表的 `e_P, e_M, e_F` 是各格**先取绝对值再平均**，逐格表相同列名是有符号误差。`gs`、`pull`、`spline` 和其余控制均读中心，仅 `nadir` 读取最终高斯合成图。各指标较小较好。每母地形仅一份背景构造，不以角度、光照、直径或像元重复代替独立母地形。
