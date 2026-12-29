# R348　E067 训练器交接

服务[同场分支预案](../../protocols/E067_同场分支.md)。现有证据只覆盖 CPU 人工场，未读取实拍和扫描，未做几何评价。下述训练入口由总控在 E065 的单卡环境运行。冻结实现保留在 [ellipsoid_gs](../../../05_算法代码/ellipsoid_gs/)。

## 入口与交接

从仓库根目录执行。沿用 E065 的 `PYTHONPATH`、`LUNAR_DGR` 和 py312，DGR 组件由原加载器核验。只接受 E044 对应 A_30 的输入散列与一个不存在的输出目录。发生异常时保留未封存的目录，不能当成功运行，也不能覆盖续写。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -X utf8 '06_实验与结果/reviews/R348/train67.py' INPUT_A30_NPZ NEW_RUN
```

正常退出前检查 96 个产物的相对路径集合、公共帧与事件别名、源码散列。最后写 `predictions.json`，打印其 SHA-256。`config.method` 按下表顺序，`config.code` 继承 E065 清单，追加传递依赖、E067 预案与本次预案、实现和测试脚本，全部采用仓库相对路径。`config.inputs` 是输入文件 SHA-256。`files` 覆盖除清单自身以外所有产物。移交时需要整个 R348 目录，包含 `PLAN.md` 与两份测试。输出只保存在本地。

|目录|从步 61 起实际锁定的块|步 80 更新后增删|
|---|---|---|
|C0S1|无|是|
|C1S1|灰度|是|
|C0S0|无|否|
|C1S0|灰度|否|
|XYZ|方向、尺度、不透明度、灰度|否|
|QSA|中心、灰度|否|
|REP|无，复跑 C0S1|是|

- `settings.json` 与 `predictions.json.config` 相同。`mid_state.pt` 是第 60 次更新后的纯数据快照，用 `torch.load(path, map_location="cpu", weights_only=True)` 回读核对。含相机、参数、梯度、Adam 参数组与状态、谱系、热度、可见性及随机数状态。NumPy 的 uint32 随机键无损转为 int64。逐臂使用内存中的相同完整状态深复制，重置随机数，再运行 61–120。未提供断点恢复命令。
- 每臂有 `init.npz`、`mid.npz`、`final.npz`，每个对应 `_view.npz` 左眼、`_right.npz` 右眼。沿用 E065 重读语义，场导出再建模后的双眼帧是评分来源。根目录 `frozen.npz`、`frozen_view.npz`、`frozen_right.npz` 为独立重载的全冻参照，与各臂 mid 三文件核对散列。此处无额外训练步。
- `change1.npz` 与 `change40.npz` 同字节，含 `gone,parent,children`。仅 S1 和 REP 有 `change2.npz` 与 `change80.npz`。每臂 `stats.json` 保留 E065 的 `phases,changes,trace,gradients` 等字段。梯度是各损失在所有原参数上的更新前诊断，不能当作实际位移。单臂时间为公共段加该臂后段，含相应诊断与读写，不能跨臂直接相加。臂内显存峰值从克隆前重新统计，公共段另列。
- `diagnostics.json` 独立于评分。`common.init`、`common.mid`、`branches[arm].final` 分别给固定状态下的 `left`、`right`、`patch`、`patch_raw`。各臂还有 `clone_matches`、`prefix_unchanged`、`adam_step` 与按需的 `change80`。`repeat` 给 C0S1 与 REP 末态、双眼帧和第二次事件按数组下标对比的 `changed,max_abs`。先检查 ID 和谱系，如有重排，逐行差不再对应同一核。REP 只反映执行波动，不是独立验证。

## 干预与诊断

原 `train65.advance` 的 D 训练目标、视角次序、时点与 axis 增删沿用。公共段仅跑一次，种子 62。中心块 p 使用左像素坐标与视差，导出时转成米制 xyz。冻结在优化器步前将相应梯度置 None，避免只清零梯度时历史动量继续更新。步后逐值放回固定块，防止归一化或裁剪改变它们。C1S1 分裂子核直接继承父核灰度 logit。每次增删按 ID 追源，检查幸存核与新增核的矩分别保留与归零，张量时钟延续。末态冻结块时钟须为 60，活动块为 120。不同干预可改变分裂对象，比较是整条路径的改变。

只在诊断中使用 `patch65.terms(..., "DP", ...)` 的补丁项。每眼每个偏移 r 的格数记为 nᵣ，返回的 extra 已是网格均值乘 0.003。令 N 为整窗像素数，`loss` 等于 ∑ᵣ nᵣ extraᵣ / N，逐眼确认 64 个偏移各一次且格数合计为 N。`patch` 为两眼 loss 相加，`raw` 和 `patch_raw` 除去系数。局部纹理阈值仍按 E065 在每个偏移内计算。关门计零。`gate_positive` 是正门像素数，`gate_mean` 是全窗平均门权。`valid` 和 `half_coverage` 是重载照片有效域数量及其内 alpha 至少 0.5 的数量。后一覆盖口径与补丁门不同，均不能代表扫描可答数。补丁在原参数上算，重载差见 `stats.phases[phase].reload`。补丁降低也可能源于关门。

## 合成验收

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
foreach ($name in 'test_momentum','test_branching') {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -I -B -X utf8 -W error "06_实验与结果/reviews/R348/$name.py"
    if ($LASTEXITCODE) { throw $name }
}
```

以上为独立 CPU 测试进程的环境，勿带入总控训练。py312、Torch 2.2.2 CPU 单线程复验如下，耗时不含 conda 启动。

|夹具|实测|能检验的边界|
|---|---|---|
|`test_momentum.py`|4/4 通过，1.30 s|与跳过指定 Adam 块及对应步后投影的独立参照逐位核对。清零后漂移、重复归一化、父子灰度往返误差与注入子矩污染均能检出。人工构造谱系。|
|`test_branching.py`|101×27，10.11 s，公共中期 160 核，末期 S0 为 160，S1 为 176。清单 96 项，冻结参照一致，REP 被比较的数组无差异。|实际调用 D 更新、axis、补丁和阶段文件重读。覆盖不等大网格、空门、七臂谱系及文件、既有目录拒写。采用人工可微相机和 CPU 非融合 Adam，临时产物自动清理。|

未覆盖实拍输入、DGR、CUDA 融合 Adam、GPU 归约波动和显存峰值。合成测试不支持任何几何优劣主张。下一步由总控在指定环境先训练、核验清单、封存，再按 E067 评分。
