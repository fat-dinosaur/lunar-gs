# R378　E076 独立验收与复算

**技术复算通过，作用量及几何联合预报未通过。** 仅为 T11 A_30 已披露开发对。见[正式结果与分带反例](../../records/E076/README.md)及 [C081](../../claims/C081.json)。本审未调用预测、渲染、训练程序或 GPU。没有将 E074 的 field 或其胜负门套到 E076。测量对象为各左像点的完整场合成轴深，核中心仅供动作核对。

## 冻结与证据顺序

|阶段|提交|核对事项|
|---|---|---|
|预测总锁|`232e0bd9`|[R374](../R374/README.md) 保留全场、两眼视图、原生轨迹、参数和诊断。本审已知移动数量和相同初态的公开事实|
|审查预案|`232eb9af`、`472472f8`|[主路](PLAN.md) 和[另一路](independent/PLAN.md) 均在各自接触实测数组前固定预计和反证|
|程序和人工例|`43476404`|[主路](score378.py) 从 d 回读 Z，复用 R359 测量量，[另一路](independent/recount.py) 在稠密重编号上计算残差及支撑|
|无参考核验|`afdda700`|[检查](check378.py)、[收据](preflight.json) 与[核查边界](PREFLIGHT.md)。完成后才读取评价参考。原生视图只作重载诊断|
|旧表闭合修正|`59e13a85`|[中止记录](INCIDENTS.md)。补齐 P95 后，336 项原 zer 与原整图双目对照均在规定容差内|
|两份聚合封存|`1095580b`|两进程先后运行。独立者未获任何本次误差答案，只先回传文件散列。主路生成[清单](../../records/E076/manifest.json) 后才对读结论|

[第二路聚合](independent/audit.json) 与[交叉入口](cross378.py) 共核对 5,837 项，含 16 份正式重载、32 个成对比较、分带及合并误差、重复漂移与稳定性。2,449 个毫米量最大差不超过 $5.685\times10^{-14}$ mm。视差与轴深回转未改变 tt 超米或原细双阈值判定。另一实现先求点残差，再作边和模板差分，主路先分别计算输出与参考响应，再相减。共用同批原料及掩膜来源，不能当作独立测量。额外同起点对照、半覆盖、分位与重载诊断不都在两路交集中。

## 读表

[trials.csv](../../records/E076/trials.csv) 按 `kind, method, band, scope, part` 唯一定位。`init/final` 是第 0/30 步。`base` 是旧场重编码之前的左读出，`legacy` 是旧全图 SGBM，`flat` 只预测零起伏。`score` 用正覆盖，`half` 另加覆盖 ≥0.5，`pair` 的 part 为比较对手。两带各自计及合并。点域含 tt、main、fine、middle、coarse、outside、q 和 q_s。`edge_fine` 只用横跨 4 px 的原细两端。`h_*` 分方向，`relief` 将六类模板等权合并。

- `answered + missing = n`，`gt1_answered + missing = fail`。条件均值、P95、P99 和最大值只计已答，完整均值有缺即空。原细达标同时要求轴深差 ≤1 m 和视差差 ≤1 px。
- 成对增益均为对手误差减候选误差。`both/added/lost/neither` 四格合为固定分母。`shared_a_mm/shared_b_mm` 是共同已答的均值，`raw_shared_gain_mm` 是此子集未截断均值差。`paired_gain_mm/added_gain_mm/lost_gain_mm` 分别将各部分封顶改善求和后除固定总分母，三项合为全量封顶改善。`better/worse/tie` 在共同已答上按逐项未截断误差比较。`introduced_gt1m` 和 `new_gt1m` 分开记已答中的新增超米和新补答中的超米。`edge_reversal` 是两端均未变差而边变差，按 $10^{-8}$ mm 计同值，`edge_reversal_exact` 要求端点逐点精确不升。
- [summary.json](../../records/E076/summary.json) 的 `comparisons` 含 24 个同期正式比较、八臂各自 30 对 0 及六个附加诊断。`stability` 只看主臂两次运行分别相对六个同期对手的第 30 步通过与漂移。未移动的 plane 对 keep 仅是同起点重启的名义通过，不据此修改门槛或选择对手。
- 全部五个参数块在每个训练段均有变化和 Adam 终态，不能从终场文件证明每一步内部执行。后续建议另行固定高差反转的保护试验并保留不动复跑，不在本批结果上回调。

## 复算

PowerShell 7 从仓库根执行，`$py` 指向指定 conda 可执行文件，`$dst` 为未占用的新目录。下列命令不需要私有数据。主路 8 项人工测试与第二路自测通过。公库入口以标准库核对输入和输出指纹、表键、分母及成对分解，从表、预测锁与无参考收据重建判定。CSV 直接复制，JSON 重新生成并与封存字节比较。

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$r = '06_实验与结果/reviews/R378'
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$r/test378.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$r/independent/recount.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$r/cross378.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error '05_算法代码/ellipsoid_gs/archive76.py' replay $dst
```

另有获准输入时，`$run` 指向 E076 预测总锁所在目录，`$polar` 指向 R333 同站开发根。以下命令用同依赖先重复无参考核验，再在内存中复算 2,154 行，实测与封存表逐字节相同。不写回原件或成绩。

```powershell
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$r/cross378.py" --run $run --polar $polar
```
