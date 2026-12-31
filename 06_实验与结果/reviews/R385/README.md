# R385　E077 独立验收与交叉计分

[正式判决](../../records/E077/README.md) · [预登记](PLAN.md) · [无参考验收](PREFLIGHT.md) · [逐块原始量、漂移及每条失败](BLOCKS.md) · [结论 C082](../../claims/C082.json)

**可以判定保住了更多动作，不能据此判定几何更好。** plane 和 thin 的联合比同步稳定各多留 3 和 2 颗。两族初态改到的轴深都在两条评分带之外。初始相对旧三轮未通过保护，末态相对稳定或相对双 keep 未通过重复门。两个局部三轮各自对旧三轮的几何门通过，属于第 0 步的对照，不能代替未通过的主判。

## 审查顺序

|提交|锁定内容|
|---|---|
|dc42ce61|读取协议、公开交接，登记反证和已见背景|
|42364486|完整无参考验收、计分、9 个合成测试及公开回放程序。此后才打开本批旧参考|
|dc8e43d8|59 份正式左读出、旧场和旧双目，分带、合并、方向共 7,878 行统计|
|7be76cbd|封存标准记录及判决，再解释分数|
|92a8d4b3|见到联合与稳定的聚合打平后，登记[定位复查](SUPPORT.md)|
|588b9654|第二路计算、定位结果和逐块显示表|

主路 [score385.py](score385.py) 使用冻结 R333 三份输入的 SHA-256、R278 两份既有地形多边形、R359 的支撑与统计、R378 的左眼回读和配对量、E076 的判决函数。重读封存预测，未从核自行渲染新正式视图。E073 原解和 zer 共 336 个旧值、E076 同原件起点及参照共 510 行与旧表在固定容差内相符。再次从实测材料算出的四张分表字节完全相同。

### 冻结动作与工作量

[无参考动作表](material.json)中 rounds 每行依次是轮首活动数、失败并集、左失、右失、双失。plane 和 thin 在第 3 轮失败的最后 2 颗和 1 颗触发全退，整场已无冲突的下一轮在同步稳定法下能保住 119、118 颗。仅处理原冲突分量的三轮方法则各保住 22、24 颗。同期其他来源的原提议及实际原三轮保留数分别为 keep 0→0、volume 490→105、window 562→105、sheet 517→111、image 490→105。后两者只作无参考核查，不参加新比较。

本审在每个来源内按真实动作集合缓存全幅双眼份额，plane、thin 各 7 次，keep 1 次，其余各 4 次，合计 31 次，另算原场。独立的[执行核查](execution.json)还逐件检查实际重启与训练后导出和重载，共 114 个不同场指纹。不同程序统计单元不同。原 [R380 计时](../R380/cost.json)共 43 次双眼重渲，其中 plane 与 thin 原表建表分别 2.888、3.516 s，求解 0.055、0.054 s，均含在各自总计 19.050、20.927 s 内。不能把求解这一项当成全流程成本或与稳定的净成本差。

### 公开表的含义

- [两带合计](raw_pooled.csv)、[480](raw_480.csv)、[672](raw_672.csv)各 2,312 行，含全分母、共同已答、未答、严格超米、补丢答、过米变化、局部分层、六方向和半覆盖压力。[分方向配对](raw_directions.csv)另有 942 行。五类主域在[标准表](../../records/E077/trials.csv)中摘出 1,452 行。唯一键为 kind、method、band、scope、part。score 是正式读出，half 附加 α≥0.5，pair 的 part 是比较对手。legacy 单独出现是旧整幅 SGBM，作为角色后缀才指原三轮。base 为 E073 zer 的原视图。
- 误差和收益用 mm，收益一律对手减本臂。conditional_mae_mm 只在本臂已答上平均，complete_mae_mm 缺答即空，capped_mm 全分母，未答罚 1000。pair 中 both、added、lost、neither 的和为全分母。raw_shared_gain_mm 只在共同作答内，paired_gain_mm 是该交集按全分母折算的封顶贡献，与 added_gain_mm、lost_gain_mm 恰加成完整封顶增益。新增超米同时查 introduced_gt1m 和 new_gt1m。端点不差按 10⁻⁸ mm 同值线，edge_reversal_exact 则两端都直接要求误差不大于对手，两者的边恶化仍须超过同值线。both_better_harm 要求两端均严格改善仍反转。
- [汇总](../../records/E077/summary.json)列 61 个角色与参照、157 对比较。comparisons 逐项记录本臂对对手，包含每个末态对自身起点。ranges 汇总各角色八块范围和中位数，contrasts 先逐块相减再汇总。vs_keeps 取**逐项逐块**两个对照的较好值，vs_stable 对稳定也用同一双 keep 最大波动门。protected 是每个对手通过 E076 保护的块号，above_noise 是单项严格越线的块号，accepted_blocks 必须是它们的交集。未定义就不通过。equivalent 是第 0 步逐值等价代表，mapping 是实际训练映射，不把两个同解角色记为两份算法证据。
- 五类主分母外的 [480](raw_480.csv) 和 [672](raw_672.csv) 保留旧解有答与未答分层。举例，plane 联合相对旧三轮在 23,496 个旧无解点平均改善 0.311355 mm，另 75,660 个主域点退步 0.011885 mm。两者按点数加权解释全地形改善 0.064710 mm。原细保留与主域平均的方向亦可不同。原细从 6,149 个达标增到 6,265 个，旧解误差在一米内却未达细阈值的 17,172 点误差反增 0.129743 mm，原超米的 7,785 点反增 0.271283 mm。
- [事后定位](support385.py)在扫描掩膜之前就排除了“带内有改动、仅平均抵消”的解释。初态两条整带内两族各 0/99,200 点改变轴深或透明度，故不再为定位重开参考。末态联合对稳定在同一矩形内轴深差超过 0.1 mm 的位置，plane 每块 24,647–52,601 点，thin 每块 11,064–34,249 点，详见 [support.json](support.json)。这说明训练后可区分读出，不能把全部变化归因于额外几颗核。

## 第二路反查

一位独立复算者在看不到本审代码和分数的条件下完成 [peer.py](peer.py)，只接触既有定义与获准的左眼及原扫描。以整数射线法重建两读者地形掩膜，平铺两条带，直接用左眼 Z 减参考，先作点残差再相减或作三点对比。主路先分别计算预测和参考几何量再作差。两路使用同一对照片、原扫描、固定定义与预测，属于实现交叉核验。未复核 GPU 反传，也没有建立一份独立实测参考。

[独立表](peer.json)重跑与首次锁定一致。[交叉程序](cross385.py)核全部 59 角色、100 对比较，包括分母、分带、六方向、反转、漂移及合并裁决。四个对 keep 的比较由同值原三轮替代，另两对直接核身份。按[核对记录](cross.json)，1,748 个毫米量最大绝对差 5.685×10⁻¹⁴ mm 内，1,162 项离散检查一致，未删任何相异结果。额外的零容差反转检查中第二路连边差也用零容差，本批计数仍一致。压力、逐核可见性和末态对自身起点等额外诊断未全部进入两路交集。

## 复算

在仓库根使用 PowerShell 7。`$py` 表示现有 conda 程序，`$dst` 指向本地全新目录。第一段仅需 py312 标准库，重算表格和判决，验证 67 个输入及两个输出散列，不训练也不读取影像。总表与命令注册由总控另行接入。

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$d='06_实验与结果/reviews/R385'
& $py run --no-capture-output -n py312 python -I -B -X utf8 '05_算法代码/ellipsoid_gs/archive77.py' replay $dst
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/cross385.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/tables385.py"
```

第二段仅在持有原授权及相应封存文件时使用。`$run` 和 `$prev` 分别指向 E077、E076 预测锁目录，`$polar` 为 R333 的旧开发输入根。合成反例不需要实物。下列命令均为复核模式，按已锁汇总验算，无覆盖写回。无参考三项应先通过，再核正式分数与另一实现。CPU 单线程，依赖同版 NumPy、SciPy 和项目原模块。

```powershell
$image=Join-Path $polar 'run/inputs/A_30.npz'
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/test385.py"
foreach ($check in 'material','execution','projection') {
    & $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/$check.py" $run $prev $image
    if ($LASTEXITCODE) {throw $check}
}
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/score385.py" $run $prev $polar
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/peer.py" --lock $run --polar $polar
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/support385.py" $run
```

公共回放只能复现封存聚合表所支持的结论。预测指纹、逐步原生参数、时钟及 Adam 末步核对给出必要的一致性证据，不能替代对训练后端的逐算子重放。读出来自训练照片，地面仿月开发例不可外推为月面验证。
