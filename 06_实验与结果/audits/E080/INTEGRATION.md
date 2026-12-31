# E080　完整新增复核的公开回放接入

[验收登记](REGISTRATION.md) · [协议](../../protocols/E080_完整新增复核.md) · [开发记录](../../records/E080/README.md) · [C083](../../claims/C083.json) · [独立回归](test_registration80.py)

**通过的是记录与公开回放验收。** 这是已披露的 T11 A_30 开发对。guard 确有新核参与双眼成像，守住了对无保护 joint 的优势，未过原定双 keep、同保护 ncc 及波动门。无需借助 joint 端点异常就能作此否定。未证明照片提名带来独立几何增益。

## 接入前问题和处理

- 在 `485284a2` 原入口先跑 E078、E079 的验收测试，15 项及 88 个子检验通过。`reproduce E080` 却误入旧的评估分组要求，退出 1，报 `nonempty evaluation split required`，未生成目录。保留 `development`、唯一来源 `POLAR-11-A_30` 和 observation，未增设测试分组。项目 `verified` 只表示记录可复算。
- 复用开发实验现有校验，在 [统一入口](../../../tools/lunar.py) 固定清单与主张 SHA-256，只经 [archive80.py](../../../05_算法代码/ellipsoid_gs/archive80.py) 的 `replay` 从公开表重建两份文件。独立核验 97 项清单输入、原两份输出、C083 的 25 个互异路径及类型和值。E073、E076 提供既有起点证据，E077 提供仪器及重复判据依据。旧计数中止 E078 和重读中止 E079 仍各验原回执，四次 `run` / `reproduce` 调用均退出 1，未建目录。E080 没有继用这两个实验的选择或训练起点。
- 另查 [原评分事故记录](../../reviews/R393/INCIDENT.md)。原主路首次在附表生成处中断，`cee350ff` 修复模块引用，`e6778e8a` 固定分表，`7224e2be` 归档标准表，`c56f73fd` 交付主张。本次没有重做那次运行或修改作者记录。

| 固定文件 | SHA-256 |
|---|---|
| [manifest.json](../../records/E080/manifest.json) | `9ff43928eb188315764cc498a5f968afc5af259abb5f391a2c279b9774c6ae01` |
| [C083.json](../../claims/C083.json) | `8f23ce56e96a903521d099dc81a0e398d4c3dc3572f44f2638efb57c6f899a65` |
| [trials.csv](../../records/E080/trials.csv) | `bf87a13cf382d4bffe00f6062abef8c6cce965b540c063248b74790ca95776e2` |
| [summary.json](../../records/E080/summary.json) | `4d136b357502ac23b1eb85fec76b8904f4ceb40ce7c5efa6a0b5ccd4a33f4a0f` |

## 计数与判读

六张 [R393 分表](../../reviews/R393/) 按 pooled、480、672、directions、reach、kernels 依次有 3,367、3,367、3,367、1,578、1,278、144 行，共 13,101 行。标准表只取 pooled 的五类主指标。411 行 score 含 82 份读出各五项与零起伏一项，405 行 half 含 81 份读出各五项，1,397 行 pair 含 263 组各五项及 82 行对零起伏，共 2,213 行。分带、方向、作用域及核级表不重复相加。

| 作用域 | 固定分母 | 初态 guard 对 keep 足迹命中 | 实际改变 | 改善 | 恶化 |
|---|---:|---:|---:|---:|---:|
| 原细点 | 50,703 | 430 | 266 | 7 | 259 |
| 横四高差 | 47,778 | 478 | 302 | 190 | 112 |
| 主域 | 75,660 | 695 | 433 | 54 | 379 |
| 旧无解区 | 23,496 | 307 | 209 | 202 | 7 |
| 全地形 | 99,156 | 1,002 | 642 | 256 | 386 |

横四取同一行相隔 4 px 的原细双端，任一端命中即计作用。实际改变指至少一个读数变化，不预设高差必变。完整主表收益定义为对手减本臂，单位 mm。guard 对 keep 原细 −0.0003294167、横四 +0.0000125426，主域与六类起伏也未通过。480 带有 6 条端点都不差而高差变坏的边，672 带横四平均反而变坏。六类起伏固定 570,604 项。guard 对 ncc 的末态八块在足迹内 478 条横四都贡献正值，但全分母均退步。作用域不替换全域。

## 三道证据及限制

1. **选择与原始作用。** [新选择](../../reviews/R399/selection.json) 的 154 个指纹均在 [180 项候选锁](../../records/E080/candidates.json) 中。八臂逐眼的 A 逐值相等，B 最大绝对差不超过 10⁻⁷，状态为 `cpu_verified`。46,531,508 是双眼事件总量，常驻峰值 5,777,460 符合本案分批上限。旧 13,580 行在初态保持原前缀，原 31 行轴界问题单列。guard 新增 23 颗，双眼正贡献 23、无旧近邻 20、训练区双眼正贡献 19、双眼份额过半 9，触及计分带 4，触及原细层 2。原生重读对同层 keep 左裁片有 1,341 点变化超过 0.1 mm，补答及丢答均为零。照片侧预期成立不等于几何胜出。
2. **起点与重启。** [预测锁](../../records/E080/predictions.json) 1,495 项。按 [块链](../../reviews/R393/chain.json) 对照 8 个互异起点、每块九角色的同源初值与左右原生读出指纹、固定洗牌和位置。keepA、keepB 共用起点但不合并。72 个不同轨迹摘要、16 个不同 keep 末态摘要，合计 2,160 次更新。固定拓扑允许旧核与新核共同优化。guard 末态每块仍有 23 颗双眼正贡献、5 颗过半，同时旧核失去和新增可见各 1、12 颗。不能把足迹外漂移归给特定新核。同一开发对八次重启没有八个独立地形。
3. **联合保护。** 独立重算 263 个比较的收益和失败项。原细与横四完整 MAE 收益均须严格大于 10⁻⁸ mm，主域和全域全答，原始、封顶及六类合计封顶允许等差至 −10⁻⁸ mm。超米数不增、无新增超米、细点命中不降均逐个计数。ncc、flat、front 初态相对 keep 的七项收益均精确为零，两个严格门均失败，三者新增都未触带。末态按每指标八块双 keep 绝对差最大值再加 10⁻⁸ mm 严格比较。原细、横四最大差为 0.003769910192、0.007900283088 mm。每块均须对该指标更好的 keep 和 ncc 越线，并分别对三者过完整保护。guard 胜 joint 为 8/8，必要对手合取为 0/8。

**48 px 是视差下端点。** 按 [事前解释](../../reviews/R393/BOUNDARY.md) 与 [独立裁决](../../reviews/R393/RULING.md)，只在 joint 八块终态见同一新增核 16902 的该偏差。原生为合法闭端点 48 px。按单精度倒数再乘 fB 重得 Z=13.027444839477539 m，原精度重编码 47.999996185302734 px，低一个单精度间隔。未改顺序、截回或删臂。仅保留原定终态测量，不能认证成新起点。另有 joint 两条、ncc_raw 一条新增物理轴回算略越界，分别保留记录。这里复算了标量及公开越界计数，没有独立检查真实数组、优化器、轨迹逐步数值、逐点读出或参考。

## 失败记录和交作者项

- 本项首次试写断言把全部配对都当成全答，测试报 416,256 ≠ 570,604。仅旧双目 legacy 对零起伏这一行丢答 154,348。已单列核准，不删行。正式 80 份读出各五类都全答。另列 legacy 全地形缺 23,496，附加 α≥0.5 的 405 行均有缺答，完整均值均空。缺答罚 1,000 mm，严格大于 1 m 的已答也计失败。
- **分表校验器有局部缺口，转交原作者。** 在内存中合并 pooled、480、672 和 directions，令 `half/guard/tt` 三行的 `capped_mm` 同时为 0，缺答仍为 2,666、121、2,545。实测单独调用 `archive80.validate` 仍通过，三个零保留加权恒等式。实际合并封顶均值 170.2214567 mm，仅缺答就要求至少 26.8869257 mm。此构造破坏原指纹，不能通过统一回放。新增测试独立检查每个非空 score/half 行的罚款下界及无已答超米时的计罚等式，原表均满足。建议原作者在后续版本把该条件纳入分表检查，本项未动原程序和判定。

## 复验

仓库根，以 PowerShell 7 执行。`CONDA_EXE` 指向已有 conda。用全新相对目录，仅回放公开表。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:OMP_THREAD_LIMIT='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_ADDOPTS='-p no:cacheprovider'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$py = @('run','--no-capture-output','-n','py312','python','-B','-X','utf8')
$out = "local/reg80-$([guid]::NewGuid())"
& $env:CONDA_EXE @py tools/lunar.py reproduce E080 --out $out
if ($LASTEXITCODE) { throw 'E080' }
foreach ($file in 'trials.csv','summary.json') {
    if ((Get-FileHash "$out/$file").Hash -ne (Get-FileHash "06_实验与结果/records/E080/$file").Hash) { throw $file }
}
$a = '06_实验与结果/audits'
& $env:CONDA_EXE @py -m pytest -q "$a/E074/test_registration.py" "$a/E076/test_registration76.py" "$a/E077/test_registration77.py" "$a/E078/test_abort78.py" "$a/E079/test_abort79.py" "$a/E080/test_registration80.py"
if ($LASTEXITCODE) { throw 'audits' }
& $env:CONDA_EXE @py tools/lunar.py report
if ($LASTEXITCODE) { throw 'report' }
& $env:CONDA_EXE @py tools/lunar.py check --light
if ($LASTEXITCODE) { throw 'light' }
```

实测 E080 两份输出逐字节相同，分别为 529,799 和 332,841 字节。`report` 列 71 个计分记录、82 条主张，两项中止单列。专项回归 46 项与 152 个子检验通过，含 E080 新增 11 项。另跑 `check --light` 通过 157 项与 29 个子检验。
