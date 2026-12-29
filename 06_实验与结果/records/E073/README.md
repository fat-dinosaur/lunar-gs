# E073　重锁二级根能消除大错，也能恢复精细起伏吗？

**九门过七门，联合预报失败。** 同一 T11 A_30 双目裁片上，SG-ZER 和 Global 在第 120 步都答满 75,660 格且无超米。SG-ZER 原细层封顶误差比只筛选低 59.674 mm，达到预报的 40 mm 差距。但仍达 130.354 mm，超出 65 mm 门槛。Global 已经零失败，无法再少 1,500 格。

[预案](../../protocols/E073_重锁.md) · [前端](../../reviews/R354/) · [初场](starts.json) · [九场及双眼预测锁](predictions.json) · [57 行](trials.csv) · [判据](summary.json) · [输入输出清单](manifest.json)

## 初场已答到底覆盖多少

|方法|起始核|主域已答|已答超米|已答超米率|拒答|合计失败|原细层封顶 mm|
|---|---:|---:|---:|---:|---:|---:|---:|
|SG-ZER|11,223|32,126|0|0%|43,534|43,534|563.591|
|FilterOnly|13,834|33,093|591|1.786%|42,567|43,158|571.227|
|Global|9,635|28,682|0|0%|46,978|46,978|609.484|

三臂原始五字段与 R354 散列相符，一级锚 3,834 个逐项同值，左右整数像点各自无重复。SG-ZER 的核数、去重和初始已答超米率均达标。但初始仅答 42.46%，单看已答会把它排在 FilterOnly 之前，计入拒答却多失败 376 格。重锁用支架平面和有限廊搜索，Global 用全范围零斜率，FilterOnly 固定原二级视差筛选。原图同源，比较包含出生和存活数量差异。

## 120 步，均无主域拒答

|方法|终场核|失败|轴深 MAE mm|封顶 mm|原细封顶 mm|横 4 封顶 mm|半覆盖已答|左 / 右 PSNR dB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|原 SGBM|—|7,785|605.216|129.931|13.561|4.069|—|—|
|SG-ZER|13,580|0|135.187|135.187|130.354|15.638|75,369|34.28 / 35.57|
|FilterOnly|16,740|978|224.841|216.032|190.028|30.427|75,611|34.54 / 36.10|
|Global|11,659|0|156.998|156.998|140.691|15.900|75,279|33.59 / 35.44|

按 [R333](../../reviews/R333/) 左眼重载轴深比较，主域为两条带中 Q、双肯定地形和原 SGBM 有效地址的交集。正深度、有限正视差和 0<α≤1 为已答，另列 α≥0.5。原细层同时满足原轴深误差 ≤1 m 和视差误差 ≤1 px，共 50,703 格，横向相隔四像素且两端均在原细层的边共 47,778 对。逐项封顶 1 m，拒答同罚，失败为超米或拒答。未封顶全域均值在有缺时留空。

SG-ZER 达到终态横 4、失败及完整 MAE 三门。但横 4 两条带分别 14.897 和 20.304 mm，第二带高于 Global 的 19.613 mm。第 60 步 SG-ZER 已经零失败，细层 123.013 mm 好于终态，横 4 却为 20.004 mm。不能择步。相较原 SGBM，SG-ZER 未封顶均值较低，封顶均值、细层和横 4 均更差。[E071](../E071/) 的一级场和完整场细层分别 253.558 和 416.254 mm，仅作已知背景。无匹配场大小的归因、随机重复、独立保留或月面验证。

## 冻结和复算

`25c13f15` 预案，`d2896a32` 前端仅含 R354，通过 `b8651a66` 合入。`37133635` 实现初值和场核对，`bc2012cf` 封初场，`baaa94cd` 封三臂的第 0、60、120 步场、双眼图和训练轨迹，`daf79c08` 计分归档。先有预测封条，后开 A 站扫描。用 E062 adaptive，各一次独立进程、统一种子与步数。SG-ZER 分裂 2,827 次，剪除 470 个。三臂训练加读写约 3.57、3.23、2.86 秒，PyTorch 峰值保留显存最多 150 MiB，不含驱动和进程启动。Global 启动前遇负载延迟，待空闲后才训练。

从仓库根使用既有 py312 环境，按 E062 配置本地光栅器和 GPU，仅离线复算表格无需场或 GPU。`$py` 为 conda 可执行文件，`$polar` 为授权数据根，`$front` 为冻结 R354 三文件目录。训练输出须为全新本地目录。复训的耗时、环境或模型散列可能不同，已归档评分只接受原封存包，不能替换本次封条。

```powershell
$c = '05_算法代码/ellipsoid_gs'
& $py run --no-capture-output -n py312 python -B -X utf8 "$c/archive73.py" replay local/e73/replay
# 起点核验和单进程训练，用原许可环境并确认 GPU 空闲
& $py run --no-capture-output -n py312 python -B -X utf8 "$c/starts73.py" starts $front local/e73/starts
foreach ($m in 'zer','filter','global') {
    & $py run --no-capture-output -n py312 python -B -X utf8 "$c/train.py" "$polar/run/inputs/A_30.npz" "local/e73/run/$m" --arm adaptive --init "local/e73/starts/$m.npz"
    if ($LASTEXITCODE) { throw $m }
}
& $py run --no-capture-output -n py312 python -B -X utf8 "$c/starts73.py" seal local/e73/starts local/e73/run
# 以下仅针对与仓库锁一致的封存包
& $py run --no-capture-output -n py312 python -B -X utf8 "$c/archive73.py" score $polar local/e73/run local/e73/scores.json
& $py run --no-capture-output -n py312 python -B -X utf8 "$c/archive73.py" archive local/e73/run local/e73/scores.json local/e73/archive
& $py run --no-capture-output -n py312 python -B -X utf8 "$c/check73.py" $polar local/e73/run
```

R333 原加载器还需要初始 SGBM。这里仅从获准的 A_30 照片重算，内存打包并通过原 R333 的完整文件指纹。训练器原有双目计算不向外部初场分支提供初值。CPU 表格回放与归档逐字节一致。[独立复算](../../../05_算法代码/ellipsoid_gs/check73.py)沿用源标定与地形分区，对全部 57 行重算主域、原细层与横 4 的分母、已答、失败、未答、封顶及完整误差，核对通过。
