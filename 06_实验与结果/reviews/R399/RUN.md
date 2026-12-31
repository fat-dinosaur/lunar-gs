# E080 / R399　复验与后续原生接口

[技术协议](../../protocols/E080_完整新增复核.md) · [合成准入](PRECHECK.md) · [选择锁](selection.json) · [CPU 结论](../../records/E080/candidates.json)

## 只读验收

仓库根、PowerShell 7、conda py312。`$CondaExe` 取现有 conda，`$Run` 仅指本次全新 E080 目录。以下第一条重验合成，不需要真实材料。第二条只适用于成功锁的白名单目录，核所有工件与 30 项程序和输入来源的相对指纹，检查八场与收据，不调用选择、拟合、重画、训练或计分。合成用时和峰值不作为逐位不变量。

```powershell
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS=$env:OMP_THREAD_LIMIT=$env:VECLIB_MAXIMUM_THREADS='1'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONNOUSERSITE='1'
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 06_实验与结果/reviews/R399/test80.py
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 05_算法代码/ellipsoid_gs/birth80.py verify $Run
```

本次预定的一次性命令序列是 `birth80.py select A30 E076 NEW`，提交 `R399/selection.json` 后执行 `birth80.py audit A30 E076 NEW`。这里 A30 指唯一训练照片包，E076 只提供 E073 zer 的 base.npz、base_view.npz、base_right.npz、camera.json 同字节副本。NEW 是独占的新目录，以 E080/r399-lock 结尾。这两条为操作记录，不得重复执行。任何失败收据、缺失、摘要不合或不完整角色均阻断下游。旧 E078 和 E079 永不接入。本案不写 predictions.json。

## 交付给独立原生接入者

- 首先核 `id=E080`、`schema=E080.candidates.v1`、`status=cpu_verified`、`verify` 成功且无 failure.json。`config.camera` 对应宽、高、左右共用焦距和主点（px）、正基线 base（m）。`config.methods` 是实际八角色顺序，禁止按 JSON 键序推训练优先级。候选清单的 `files` 包含选择锁本身及全部其他本地工件，选择锁的 `files` 只含选择当时的工件。
- `$Run/<role>/state.npz` 是训练输入候选，须用 `field.read` 后核 `13580 + roles[role].moves`。八字段分别为 xyz、scale（米）、quat（主动 wxyz）、alpha、gray、id、parent、born。坐标左眼为原点，X 右、Y 下、Z 前。旧行逐字节保留，后缀按接纳序给根 ID，parent=−1、born=121。直接用完整状态建立原生参数，禁止重排、沿用历史优化器或重置 ID。原生重启时再核对旧前缀、全量、空 Adam 和双眼导出重载。`identical_files` 仅说明文件散列相同。
- `anchors.json` 给各格、真实锚序、噪声尺度、重着色、索引统计与耗时。`bank/NNN.npz` 以锚号编号，legal 标记全库预筛，其余行对应有效集合；保留全部 5 种提名数据。每臂 `trace.json` 按锚号列动作、次峰和否决，`reason=birth` 才写入，order 是新增行相对序。`prediction.npz` 是选择时的稀疏合成；`diagnostic.json` 中 A 对重建稀疏预测要求逐值相等，B 对朴素重画要求全画布最大绝对差 ≤10⁻⁷。各眼首个失败与最大位置为 [眼,行,列]，从 0 开始。若出错先存诊断，再停止。
- `cpu.npz` 保存黑底 q≤16 的独立合成 image、alpha、z、visibility 和新核投影并集 footprint，后者按两眼整幅布尔数组保存，作用域按协议取左眼。`counterfactual.json` 仅含旧近邻及单旧核改色解释。上述 CPU 读数不等价于原生 DGR，也不是地形参考。原场 CPU 与既有双眼原生读数差在 `dgr_contrast`。
- 先由后续授权者进行全部角色的原生第 0 步验收。`allow_after_native_check` 只表示存在通过此次 CPU 审核的主臂新增；false 时不续训，true 也须另过原生检查、锁定等价与区组顺序。沿 [E078 后续计划](../../protocols/E078_从照片新增椭球.md) 保留两份独立 keep、八块洗牌与全部保护。当前基线未包含 R392 的具名入口，按 R396/R389 的场与测量字段交付，未对后续实际加载作保证。
