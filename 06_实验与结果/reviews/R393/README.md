# R393　E080 从候选锁到原生场的独立验收

[正式裁决](../../records/E080/README.md) · [C083](../../claims/C083.json) · [原假设](PLAN.md) · [无参考验收](PREFLIGHT.md) · [视差端点](RULING.md) · [逐块明细](TABLES.md)

**结论。** guard 保住 23 颗新核，防住无保护 joint 的大量超米错误。相对更强的 keep 和同保护 ncc，没有保住原细层与横四的联合精度。尤其要区分“带内没有改动”和“有改动但改善很小”。ncc 的 4 颗新增核没有触及两条带，guard 有 4 颗触及，原细层只碰到其中 2 颗。不能将 ncc 的起点同分解读为其在别处没有改写几何，不能以足迹内局部好转替换全域。

## 时间顺序与验收

|提交|证据|
|---|---|
|399adf3a|在检查异常实物前冻结[判据解释](BOUNDARY.md)，列明已知背景、反证和停机线|
|cfaa97e2|[原生全轨迹、旧前缀、物理读出和双眼贡献](chain.json)。无参考核销端点偏差|
|bf745308|[全部提名与材料](ballot.json)、[作用域冻结](domain.json)、独立复算程序|
|1f76ce83|提交评分与公开回放、合成反例和验收报告，然后才允许两路读固定参考|
|b1aa7ca6|另一实现已封表且尚未对读。主路首次使用参考时在附表生成处[中止](INCIDENT.md)，尚未算误差|
|cee350ff|只改左右眼分隔常量的模块引用，补完整函数回归，11 例通过|
|e6778e8a|六张聚合表，未先看独立者数字|
|7224e2be|[标准记录](../../records/E080/manifest.json)提交后才比较与解释|

只读 CPU 核验依赖 [R399](../R399/RUN.md) 与 [R392](../R392/FREEZE.md) 两套来源。未启动候选生成、后端重训或原技术中止实验。独立性分三层。

1. [check393.py](check393.py) 对签名、起点、洗牌表、物理重编码、全程硬界、时间与文件链、真实双目和训练域权和独立核对，另运行原只读 verify80.build 深验 Adam 末步及记录。轨迹与校验支持必要条件，没有重算 GPU 梯度。完整 72 条轨迹均不同，双 keep 的 16 次末态指纹互异。第 0 步可重载训练的门与第 30 步只读测量门不同。不能把 joint 的 47.9999961853 px 测量编码当作合格的新训练参数。
2. [ballot.py](ballot.py) 重算 128 锚、可试槽、同深 NCC 与约束物理提名。用既有全库收益重排，不再生成候选。独立逆序、正序遍历旧场，为每个已提名槽算透射和后景。三角形边与内部最小二乘重价、旧核改色、冲突条件及撤一颗的物理收益均交叉核实。第 0 步每臂新增足迹以 [domain393.py](domain393.py) 的左眼整数像心 q≤16 并集定义，0.30 px² 低通固定。CPU 交接核和初态物理重读核的并集逐位相同。联合比较用双方并集，两期不变。原生光栅器实际读出可能不覆盖整个足迹，因此另查 Z、α 及答案状态。不能从足迹推断测量精度。
3. [主路](score393.py) 从重载读出按 E076 以视差回到 Z，使用 R333 原扫描和旧解、R278 双肯定地形、R359 的点、横四及六类模板、R378 的配对记账与 E076 原判决。E073 的 336 个值和 E077 同原件的 222 行通过闭合。独立者的 [peer.py](peer.py) 未见主路程序和分数，直接从 Z 求残差，独立光栅化同一标注多边形，另算端点与模板残差。两路共享一次开发参考，不提供第二份物理测量。

[独立表](peer.json)覆盖 80 份正式读出、71 对 guard 同期比较。独立者首先封存，重复计算一致。[交叉程序](cross393.py)和[差异记录](cross.json)比较了分带与合并、分母、缺答与超米、双阈值、方向、实际改变、反转、漂移及各门。5,200 个毫米量最大差 5.685×10⁻¹⁴ mm 以内，10,825 项离散核对一致。附查横四严格零容差反转未见差异，第二路在此附加列对高差也使用零容差。半透明度压力、逐核足迹、末态对各自起点与非主臂互比等未全部独立重算。

## 数据字典与反例

- [两带合并](raw_pooled.csv)、[480 带](raw_480.csv)、[672 带](raw_672.csv)各 3,367 行。[逐方向](raw_directions.csv) 1,578 行。score 为正式读出，half 额外要求 α≥0.5，pair 的 method 对比 part。base 是原 zer 场，legacy 是旧整幅双目，zero 是零起伏对照，flat 是一条真实提名臂。标准 [trials.csv](../../records/E080/trials.csv)摘取 2,213 行。[summary.json](../../records/E080/summary.json)含每个起点与末态、263 对比较及全部失败。gain 一律对手减本臂，未答和超米按不同列保留，缺答时完整均差为空。raw_shared_gain_mm 只在共同作答计算。paired_gain_mm、added_gain_mm、lost_gain_mm 的和为完整分母的封顶增益，不能拿条件均值代替。
- [各臂核数与命中](raw_kernels.csv) 144 行。touch 是命中至少一个该分母实读点的核数，hits 是被命中的不重复计分位置数。strong 是这些核中双眼份额都至少一半的数量，retint 是旧核单独改色解释成立的核数。足迹统计不按实际权重后筛。原细横四用任一端命中，起伏以中心和对称两端任一命中，模板资格仍要求整段都在地形支持。六种方向和尺度按模板数量加权。
- [双方并集及实际触达](raw_reach.csv) 1,278 行。每一对、每条带、每个支持各一行。only_a、overlap、only_b 分别为 guard 独有、双方共同、对手独有的命中数。diff_a、diff_ab、diff_b 是其中真正变更轴深的数目，changed 和 large 是整个分母内共同作答时任一读数点 Z 不同与变化大于 0.1 mm 的数目。端点改动不保证高差改变。alpha_only 表示读数点中至少一个只改透明度，且整个模板没有共同有效 Z 改变。共同答、补答、丢答与双缺保留在分母里。part_gain_mm 和 other_gain_mm 分别为冻结并集内、外的封顶收益贡献，二者均以全分母摊算。mae_a 和 mae_b 仅是并集内完整均值。earned、broken 指并集内双阈值达标的得失。反转统计只在原细横四上解释。
- [逐块表](TABLES.md)按实际次序列每个末态、每个同期对手的失败项和双 keep 波动。原细点、横四分开取更好 keep 与最大漂移。accepted_blocks 为各项门同时通过的区组编号，必须八组全过。局部反例为第 30 步 guard 对 ncc 的横四，478 条命中边内每块均贡献正增益，但全域每块均恶化。相对 keep 两重启，原细足迹内每块 430 点全被改变，每次 395 或 396 个点恶化。不能用确认作用替代确认质量。

## 复核命令

PowerShell 7 仓库根，`$py` 为已安装的 conda，`$dst` 为本地全新目录。公开回放使用 py312 标准库，核对包括六张统计表在内的 97 项输入，重建两个带散列的标准输出。既有结果不会被覆盖。

```powershell
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:OMP_THREAD_LIMIT=$env:VECLIB_MAXIMUM_THREADS='1'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:CUDA_VISIBLE_DEVICES='-1'
$d='06_实验与结果/reviews/R393'
& $py run --no-capture-output -n py312 python -I -B -X utf8 '05_算法代码/ellipsoid_gs/archive80.py' replay $dst
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/cross393.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/tables393.py"
```

仅在原批准范围且具备同版 NumPy 和 SciPy 时，`$sel`、`$run` 是 R399 和 R392 两个原锁目录，`$polar` 是获准的 R333 输入根。先做无需实物的人工测试，随后按序检查无参考证据，再核原分数与独立表。下列命令仅为只读核验。未授权实物时只运行上方的公开回放。

```powershell
$image=Join-Path $polar 'run/inputs/A_30.npz'
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/test393.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/check393.py" $sel $run
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/ballot.py" $sel $run $image
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/domain393.py" $sel $run
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/score393.py" $sel $run $polar
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/peer.py" --lock $run --polar $polar
```

本次主路重读六张表、另一路重读独立表与公共回放均逐字节一致。[C083](../../claims/C083.json) 的 25 项检查与正式汇总一致。初始技术中止与修复记录如上，未改原锁、成绩标准、工具或总表。命令注册由总控另行处理。
