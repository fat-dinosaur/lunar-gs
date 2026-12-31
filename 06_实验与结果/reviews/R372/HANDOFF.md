# 给独立复核者的 E075 预测合同

[协议](../../protocols/E075_同像椭球.md) · [入口](../../../05_算法代码/ellipsoid_gs/predict75.py) · [形状与重读](../../../05_算法代码/ellipsoid_gs/predict75_fields.py) · [四查与计数](../../../05_算法代码/ellipsoid_gs/predict75_match.py) · [无标签逐槽查验](check_lock.py) · [公开锁](../../records/E075/predictions.json)

## 运行顺序

在树根用原 py312、CPU 单线程。`$py` 指定 conda。`$img` 是 E074 的 A_30 输入包，`$zer` 是 E073 zer 原训练输出根，`$prev` 是 E074 原锁目录，`$orbit` 是 R368 五个子目录的父目录，`$run` 是 E075 整包目录。以实际授权范围为准，以下不需任何扫描、评分域、标注或历史深度参考。首次生成不得使用已有目录。常规核验只需运行相应的只读入口。

```powershell
$env:PYTHONNOUSERSITE='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENCV_OPENCL_RUNTIME='disabled'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$c='05_算法代码/ellipsoid_gs/predict75.py'
$r='06_实验与结果/reviews/R372'
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/test75.py"
# 仅首次另建原包，不能用再生成物替代公开锁
# & $py run --no-capture-output -n py312 python -B -X utf8 $c generate $img $zer $prev $orbit $run
& $py run --no-capture-output -n py312 python -B -X utf8 $c verify $run
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/check_lock.py" $img $run
& $py run --no-capture-output -n py312 python -B -X utf8 $c replay $img $zer $prev $orbit $run
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/crosscheck.py" $run
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/rows.py"
```

- `verify` 比对仓库和本机总锁、文件清单、当前代码、三个旧臂的原始哈希，重读整图重算所有对照和预测一。`check_lock.py` 不导入预测实现，按公开锁只读全体本地密集输出与原始照片，独立按各槽实测分决定第四查、提名、收费、顺序、赢家、后备，重算 256 个无标签抽选地址的所有可用槽。`replay` 只读，从指定上游重算共同库、改形状、两眼重放和各臂完整推断，比较逐包字节及摘要，耗时和峰值不参与相等检查。`rows.py` 只用公开总锁复算轻表。`crosscheck.py` 按锁重读统计六乘六转移矩阵，−1 表示有支撑却未选中槽，另核 strict、admit 和 endpoints 的前三查及前两者的第四查相同。这些是预测端自检，不代替另一组验收。
- `config.code` 的键相对仓库；`inputs` 依次绑定 photo、E073 训练场及相机和视图、E074 原锁及引用的文件、R368 原有逐臂工件。R368 原记录只签字段包和斜率包，actions 由已锁更新器从 E073 生成并在内存打包，散列吻合后才读取，再逐数组复核。五套上游不在本包重复保存。`median/{final,actions,lift}.npz` 是新增实体、每核动作、两种 lift。几何检查见 `geometry.json` 和公开总锁 `geometry`。
- `files` 的 SHA-256 键相对本次密集输出目录，排除总锁本身。验收前先确认本地 `predictions.json` 与公开文件字节一致，确认没有删改。严禁将评分产物写入原包或根据评分重选方法。首批与全回放的环境身份由总锁和旧 E074 代码绑定。不要在别处打开旧评分输入。

## 坐标与字段

全图 (385,1281)，左眼零基整数像素中心，d=uL−uR，单位 px，缺失为 NaN。只读开方归一照片、两眼相机有效标志和标定。`original.npz` 是裁片 SGBM，不能冒充满幅旧双目。`zer.npz` 是训练场原视图正覆盖深度的 fb/Z。均以 `d` 为键。满幅旧双目和零起伏由独立评估端依协议处理，不给预测端。

- `common_bank.npz` 内 `bank,usable` 尾维依次为原双目、三绝对峰、训练场原解，`backup` 形状与整图相同。这是唯一共同库。两眼重放的光栅只做同像验收。支持由共同窗口保守包络决定，不用另一臂的可见性或其反投影重新裁剪。支撑与后备资格不同。
- `config.arms` 给出文件名前缀到斜率与开关的映射。无后缀为 strict，另有 `_admit`、`_endpoints`。每个 `<臂>.npz` 含 `d,winner,reason,zeroed,slopes,fallback`，真实提交后的终值只读 `d`。winner 为 0…4 或 −1，reason 按 `config.reasons`，0 表示更新成功。fallback 为未更新且后备可用时的 0、1、4，其余 −1。slopes 是进入回退前的 (du,dv)，zeroed 表示非有限或绝对值和 >0.75 导致整向量归零，原本零斜率不算失效。
- `<臂>_trace.npz` 沿用旧四字段和尺寸，mid=中心相关，peak=是否有槽提名（诊断臂不要求严格峰），estimate=该槽读出的连续视差，score=裸分。**先用 peak 过滤**，不可把未提名占位也当成候选。`<臂>_votes.npz` 的 samples 顺序为中心、−1、+1、实际第四查，delta 为第四查位移，adjusted 为扣罚分，competes 还要求原答未锁死，penalized 表示合格提名被罚，entered/left 按槽中心与实际提交值对原答的距离比较，updated 是曾经更新当前最优，未必最终胜出。无支撑为 NaN 或 False，方差不足为 −2。
- 原答存在时，仅当提交值与原答差 **严格大于** 1 px 扣 2/49。不按槽中心收罚，不回选次优。原答中心裸分是初始下限，原槽无支撑或无对比时强制保原。固定顺序每次须严格超出现值 1e−9。strict 移动最多 0.5，另外两种最多 1。诊断近解的必要槽中心范围分别为 1.5 和 2 px，必须另查提名、保护及最终选择。
- `<臂>_samples.npz` 沿用 R364 的 PCG64(364) 整图均匀无放回 256 地址，不用任何评价信息。y、x、slot 按槽和行列排列，仅存可用槽。xr 与 right 为实际运行时从函数返回帧截取的右列坐标和去均值亮度，每槽 4×49，窗内行优先。没有给赢家追加查询。各臂计费按全图实际计数，不能用抽核数代替。

## 判据一

`contrasts` 的 `a__b` 从 a 到 b。`full` 含整幅，`usable` 仅用共同支持末维 any，两者重叠。`finite` 按原斜率两项都有限、`active` 按实际没有归零，在 usable 内各拆为双有效、仅先、仅后和双无效。零臂本身有效。swap 必须两次都有赢家且索引不同；distinct 与 coincident 再按未经移动的两个 bank 中心精确不等或相等拆分。winner_index_change 还含 −1 的转换。same_slot_move 限定同一有效赢家；moved、gt01、gt1 只在双答时比较实际 d。support_lost/gained 按终值有限性，fallback_source_change 按后备索引（含 −1），不能当作换槽数。预测一只用 trained__flip 的 usable，整数判断 100·swap ≥ n。它不检验谁更准。
