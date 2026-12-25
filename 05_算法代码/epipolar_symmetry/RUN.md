# 复算与表结构

在含 Git `e862d0397b17550f6b093d3a084b3b8a6c6eb2f7` 对象的工作树根执行。仅用 py312 内已有的 NumPy 和 CPU Torch。无需外部下载、影像文件、GPU 或额外安装。`stimuli.py` 限制当前计算进程的线程和设备。单独启动 Python 以便配置 Torch 的算子间线程数。

```powershell
$d = '05_算法代码/epipolar_symmetry'
$c = 'D:/conda/miniconda3/Scripts/conda.exe'
foreach ($script in 'stress.py','analyze.py','test_symmetry.py','figure.py') {
    & $c run -n py312 python -B "$d/$script"
    if ($LASTEXITCODE) { throw $script }
}
```

- [stress.py](stress.py) 默认重新生成全部输入，逐个执行 620 个配置，核对原始记录字节。`--primary` 只重跑 24 个主配置及其纯正则、独立迭代和无分层对照共 96 个配置，包含差分复核。计算进程超过 3000 CPU 秒时，在当前配置后停止。`--seal` 只允许在尚无原始表的目录首建。默认不写入。库版本、平台与压缩库差异都可能造成字节核验失败。
- [analyze.py](analyze.py) 与 [figure.py](figure.py) 默认对照已封存文件，`--create` 仅在目标文件不存在时首建。单独运行 [test_symmetry.py](test_symmetry.py) 不拟合，读公开参考球几何元数据，复算几何、观测恒等性、导数、中心统计和判据。所有业务输入路径固定。
- [stimuli.py](stimuli.py) 含预定条件、相位和连续成像函数。通过 Git 直接取三个固定 blob，拒绝版本不符。两个相机表由各自的 `audit.py` 在给定经纬度、半径和人造偏移下生成。只取参考球零高 `overlap` 和四个 ±1024 m 合成角点的元数据，任何正式样本均不参与。`geometry.json` 存投影矩阵、原生列行导数、换算后的视差向量、相位、库版本与线程数。
- [controls.py](controls.py) 仅作额外机制与步长诊断。用原程序零步返回的支撑、曝光和不透明度，调用同一采样、泼溅和正则原语，在本目录重组目标、预条件、动量与裁剪。无分层组的训练采用归一化质量加权，覆盖仍按原有的分层可见性定义。主判断始终用原始 `refine`。

## 如何读数

- [逐配置记录](measurements.csv) 每行一个固定配置。`id` 与 [design](stimuli.py) 生成顺序一一对应。角度为东向南，投影斜率单位 m/m，PSF 与周期单位 px。`phase` 在单频组是 π/4 的倍数，在三波及 16 波组分别索引各自的预生成相位向量。`height` 为平面真值 m，`gain` 为外加共同增益，`gain1/2` 为求解器内部估得的曝光系数。`scale` 只乘高度步长。`signal` 为沿视差方向附加振幅相对 0.15 的比例。`analytic_err` 为连续真值等像检验的最大强度差，`pair_rms` 为两景中心差的强度 RMS。
- `input_sha256` 依次覆盖两图和斜率，行优先小端 float64。`height_sha256` 覆盖全幅高度，同编码。`masks_sha256` 覆盖初始有效、最终可用两掩膜依次展平后合并的位串，首位在高位。`valid/usable` 为全图计数。`core_valid/core_usable` 为中心 576 格计数。中心不按有效性裁选。覆盖不足的条目照存，统计汇总时单列。拒判时输出中保留的初值不得充当零误差证据。
- `mean_m/sd_m/rms_m/max_abs_m` 为中心 24×24 输出高度的均值、总体标准差、均方根和最大绝对值。因初值为零也等于对应更新量。`rmse_m` 相对已知平面真值。`center2_rmse_m` 取几何中心最近四格。16、32、40 后缀指定中心方块边长。`full_valid_*` 只在初始有效域计算。`minus_main_*` 比较本方向同相位编号的主输出，单频统一对主第 0 组。频谱不同的比较无逐纹理因果含义。全图尺寸不同最大差留空。`rot90_minus_H_rms_m` 比较竖直方向与旋转后的水平方向。
- [中心场](cores.json) 保存主组及相应纯正则、默认独立迭代和无分层对照共 96 组。键为 `id`，值是小端 float64 高度米值的行优先 24×24 数组经 zlib 和 Base64 编码，用 `stress.unpack` 解码。其余配置保留完整逐配置统计与散列，原场按配置重建。
- [导数](derivatives.csv) 与 [微弱信号配对](pairs.csv) 的定义见[审稿报告](README.md)。[散列](seal.json)覆盖五个原始文件。评分后 [summary.json](summary.json) 的三元数组依次是最小值、中位数、最大值。单频另见 [frequency.csv](frequency.csv)。所有跨配置汇总只是描述性比较。

## 本机自检

首次封存运行 620 个配置，程序内计时 407.97 s，进程 CPU 399.70 s。独立重跑主条件及三种对照共 96 个配置，计时 50.21 s，进程 CPU 48.83 s。对应记录和全部 144 条差分逐字节一致。其余配置按封存统计和散列复核，没有第二次全部拟合。九项单元测试覆盖解析等像、旋转、中心域相等、相机坐标、差分分解、独立迭代对照、配对、分母和评分重算。未使用 GPU。
