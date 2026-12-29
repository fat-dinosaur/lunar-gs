# R312　复查索引与运行方式

[结论](README.md) · [方法预案](PLAN.md) · [E059 评分定义](../../../05_算法代码/paired_light/score59.py) · [分区定义](../R278/terrain278.py)

## 顺序与凭据

1. `cc62c3b0` 固定主 T、九臂差别、门槛和筛选顺序。`5612b7d6` 固定独立计数与人工反证方案。依据为总控转述的双灯经验假说、已有 E059 公开判据和输入格式。未发起外部模型调用。
2. `13449b2b` 固定[融合](fusion.py)、[预测生成](forecast.py)与[人工回归](test_fusion.py)。按 E044 中的 SHA-256 核实 6 份校正照片包和 6 份原 S 预测包。照片包只取左右图和有效性，预测包仅读原视差。各站先在 1216 × 1936 全幅做分量与偏移。输出裁为 6 × 64 × 1936，包含全部六带的每一列，供稍后限定评分列。输入表与实现散列见[预测承诺](predictions.json)。
3. `98997161` 核对三站输出包并提交承诺，之后才读 Q、R278 判读、E059 已有预测与成绩。所有新臂在全宽六带上逐点核对并集和单灯保持。每站每臂的全宽有效数分别为 597,081、572,984、574,063。这三个数没有筛 Q，不是报告分母。
4. `2e250b50` 收录[主评分](score.py)、[独立计数](recount/README.md)、[人工反证](counter/README.md)与[成像复核](audit.py)。[评分清单](results/manifest.json)记录程序、输入依据和输出 SHA-256。评分前核 E042 校准及参考散列，R278 的两个多边形文件和栅格化模块按 E059 清单检查。E059 三站共 18 个条带文件按原锁逐个核验。各方法同原 S 视差完全相等处，轴深优先用 E042 归档值，其余取该站 $f_x B/d$。在两灯都相等处遵循 E059 的覆盖顺序，在评分区域两个原深度没有冲突。
5. 本次重放从照片与 S 重新生成一套新包，封盘及评分输出均逐字节一致。E059 9 个基线或已有方法为 raw、pc、L、R、s、w、M、F、H。重算相关字段并用既有分母核对各臂，共检查 8,505 个单元，最大绝对差为零。另按原始端点直接做预测高差减扫描高差，采用精确求和策略的[独立计数](recount/independent.json)与主结论一致。复核者实施时未读主结果，材料和分区仍与主程序相同。
6. [成像复核](audit.py)仅复查封盘实现。用另一连通标记器及票数、两标签独立传播、排序中位数、滑窗方差与分式加权再算 T。[实测记录](audit.json)显示三站中全宽有限预测的最大视差绝对差 $1.137\times10^{-13}$ px，能量差为零。此步在评分后完成，不能作为事前盲测。

## 文件读法

- [summary.csv](results/summary.csv) 为 3 分区 × 18 方法。[trials.csv](results/trials.csv) 为 3 分区 × 9 起点 × 18 方法。`lower` 是双肯定，`upper` 是至少一人肯定或可能，`full` 只用 Q。`_U` 是站内并集，原分层以 30° 优先，其他两行各按单灯取起点。`raw` 与 `pc` 在两起点分别给本灯答案，L、R 是只要本灯有解就优先固定一灯的共享答案。小写 s、w 是 E059 的最小标准差与水平细节相关选灯。大写代码依[预案](PLAN.md)。
- `n_f,n_g` 是原细层和原超米，`gross,fine` 为新超米和新细层。`keep_bad,new_bad` 相加等于 `gross`。`gross_fine,fine_bad,fine_lost` 分别为原超米转细、原细转超米、原细退出细层。`mae_f_mm` 是原细层绝对轴深 MAE。`x4_mm` 等用两端原细层有效、方向和间隔如字段名，以带内端点计算。并集行留空。`union_mae_mm` 为三站等权，`union_pooled_mm` 逐址合并。
- [contrast.csv](results/contrast.csv)与[transitions.csv](results/transitions.csv)限双肯定。每个比较只用原共同分母；`union_changed` 是视差变化 $>10^{-8}$ px，`x4_changed_edges` 为至少一端变化的原细层边，`rescued,added` 分别相对前一方法，`fine_` 前缀再限原细层。
- [zones.csv](results/zones.csv)限双肯定并集。`any_good` 指存在原灯有解且未超米。`high_mixed` 指大差区内两种符号都有的连通分量，`high_reverse` 是本点选中较小视差。`belt` 不含等距冲突。`outside_B,outside_T` 为小差上越出原闭区间超过 $10^{-8}$ px。`low_far_both` 表示 T 距两候选均超过 1 px，`low_inside_far_both` 再限区间内。`low_abs_offset_gt1` 是未取半前的中位差幅度超过 1 px。
- [x4.csv](results/x4.csv)中按任一端点命中优先级分组，顺序是 `high_reverse, high_mixed, high, belt, outside_B, single, all`，最后一组只收剩余边。`n` 是组内边数，`edge_count` 是该站灯全部合格边数。各组贡献按每组误差和分别除以本对全部边数，再对六对等权，可相加还原总高差均值。这是解释性拆分，不设新增门槛。

## PowerShell 7 复算

从仓库根目录运行，py312。公开检查与分数例只需标准库。以下 `$env:CONDA_EXE` 指向机器现有的 conda 可执行文件，未设置时用本机相应的 conda 完整路径。

```powershell
$dir = '06_实验与结果/reviews/R312'
$py = $env:CONDA_EXE
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
& $py run --no-capture-output -n py312 python -B -I -S "$dir/verify_public.py"
& $py run --no-capture-output -n py312 python -B -I -S "$dir/counter/verify.py"
```

完整开发回放还需要本地授权的 POLAR 根（含 `run` 和 `eval`）、原 E059 条带包目录以及该树忽略区中的新目标路径。三个变量依次为 `$polar`、`$old`、`$dst`。不要覆盖已有包。主程序本次使用 NumPy 1.26.4、OpenCV 4.13.0，独立成像复核另用 SciPy 1.17.1。`score.py` 会强制检查封盘，代码或预测不一致时停止。原始照片、参考、语义逐格数组和预测包均不随本目录发布。

```powershell
& $py run --no-capture-output -n py312 python -B "$dir/test_fusion.py"
& $py run --no-capture-output -n py312 python -B "$dir/forecast.py" "$polar/run" "$dst/pred"
& $py run --no-capture-output -n py312 python -B "$dir/score.py" $polar $old "$dst/pred" "$dst/out"
& $py run --no-capture-output -n py312 python -B "$dir/recount/selfcheck.py"
& $py run --no-capture-output -n py312 python -B "$dir/recount/verify.py" "$dst/pred" $polar
& $py run --no-capture-output -n py312 python -B "$dir/audit.py" "$polar/run" "$dst/pred" "$dst/audit.json"
foreach ($f in Get-ChildItem "$dir/results" -Name) {
    if ((Get-FileHash "$dst/out/$f").Hash -ne (Get-FileHash "$dir/results/$f").Hash) {
        throw "score mismatch $f"
    }
}
```
