# E079　失败盘点与下游接口

## 复验入口

[协议](../../protocols/E079_分块新增椭球.md)、[原分块实现](../../../05_算法代码/ellipsoid_gs/tile79.py)、[封存驱动](../../../05_算法代码/ellipsoid_gs/birth79.py)及[人工验收](PRECHECK.md)。在仓库根以 PowerShell 7 和指定的 conda py312 运行。`$CondaExe` 指向已有的 conda，`$Run` 由本机保管者提供，指向E079 原失败目录。下面的人工测试不用任何实拍数据。最后一行仅对照失败清单和源码指纹，不重读任何 NPZ 数值。没有成功候选锁。

```powershell
$env:PYTHONNOUSERSITE='1'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$r='06_实验与结果/reviews/R396'
$c='05_算法代码/ellipsoid_gs'
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/equiv.py"
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/brute.py"
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/test79.py"
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/checkpoint.py" $Run
```

真实首轮已单独执行 `select A30 E076 NEW`，以独占方式创建目录。输入从 E073 指纹反查，E076 仅读取 base、原左右读出和 camera。选择先锁 [selection.json](selection.json)，再由 `audit A30 E076 RUN` 先核对完整盘点，重建原候选和旧核改色，调用独立全画布重读。两个阶段均非恢复或复跑入口。不得向已封存目录写入训练产物。E078 保持失败，不能拿它的空角色作起点。

## 下游合同，当前阻断

1. 当前 [E079 收据](../../records/E079/candidates.json) 是 E079.failure.v1，training_allowed 和 allow_after_native_check 均为 false，roles 为空。不得将已写场、临时角色统计或选择锁接入训练。以下仅说明原接口。成功所需的 E079.candidates.v1、cpu_verified 和 verify 均未取得。本次只用 checkpoint.py 检查失败盘点。源码指纹以仓库 LF 字节计。
2. `$Run/<role>/state.npz` 为整场八数组。用 `field.read` 加载，旧 13,580 行含 id、parent、born 一律保原，后缀根核 parent=−1、born=121。原定在独立接入时再验正定和训练界。若成功，核数必须等于旧数加 `roles[role].moves`。相机沿用冻结上游，单位 m，主动四元数 wxyz，正三轴是标准差。不要经重置谱系的旧外部初值入口。原生重启使用完整状态，另建空 Adam。
3. `bank/NNN.npz` 按全局原锚号，legal 为原始表的布尔筛选向量，其余按保留下标存。`anchors.json` 给格号、像素索引、尺度、每锚计价和旧色反事实。每臂 `trace.json` 按锚排序，只有 reason 为 birth 的项写回，由 order 定新增行序。`prediction.npz` 为插入增量重构图，`cpu.npz` 为独立全画布的 image、alpha、z、visibility 和新增足迹并集 footprint。`counterfactual.json` 记录与旧投影的近邻及亮度替代。本次只有 keep、guard、ncc 有这两种审核文件。所有重型文件留在本机。
4. CPU 的 identical_files 只判定 NPZ 完整字节相同，不能替代实际重新编码后的逐值比较。今后另立试验并通过 CPU 验收后，才由另行授权的执行者检查原生第 0 步，另封原始读出、等价映射和后续随机顺序。仅对完整通过的收据，allow_after_native_check 才表示主臂是否存在合法新增。本次为失败收据，连第 0 步也禁止启动。此处未运行任何训练、扫描或评分。
