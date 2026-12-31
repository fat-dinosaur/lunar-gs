# R407　复算与披露边界

[几何判决](README.md) · [协议](PLAN.md) · [开参考前验收](AUDIT.md) · [程序](../../../04_月球数据/通用立体验证/score86.py)

## 证据顺序

- 45e59882 预登记。原始 R406 是同一开发场，先验已知 R402 的几项历史数值。
- d8413d8f 提交无参考审查程序和审查表、两路计分器、人工反例。无参考检查对每颗实物恢复三轴在 (u,v,D) 的条件因子，验证旧位置、角色和菜单。核验抽样行是带坐标 32、34、35、67、112、191、244、302、371、416、417、419，包含边界外无贡献行。此检查不会重启 R406 生成过程。
- ba1d3ca2 先封主路四张聚合表和决定。[独立实现](peer.py)未见本审程序或成绩，分别从已有正式读数和同一份左参考重算。其[封表](peer.json) SHA-256 为 `6942b17ccf5ca51f623eac26118316748511aae582b250c703abcb4c162995d2`。两个分支都只解码获准核心。独立算术复核仍共用开发对与参考，不增加独立场景数。
- 4a811147 交叉复核。[核对表](cross.json)中独立离散检查 2,218 项、误差均值 468 项，另核 R402 的 126 个历史对照，全部相同。两个脚本的完整输出字段不同，交集以 [cross.py](cross.py) 为准。交叉程序初稿误用了旧列名 fail10 和 common_mae_a/b，首次对读时先后中止。改用总失败减未答以及 before_mae/after_mae。两份计分代码、结果和阈值未改。R402 的原表区分大小写 d 与 D，使用 Python CSV 解析。
- 主路从原锁复读，预审、四表与判决逐字节相同。另一实现重新执行也匹配其封表摘要。人工反例含空行、近远误差、门等号、同答翻转、错误中心、高差反号和失访。主路的空行整数缓冲区故障已在开参考前修正，见 [AUDIT](AUDIT.md)。

## 读表

- [points.csv](points.csv) 有 120 行。按 half 与 native 两门、十臂与两直接表、all/O/H/near/far 统计。near 和 far 是在 H 内到最近 O 的欧氏像素距离 ≤4 与 >4。too_near 和 too_far 则分别是有答轴深误差低于 −100 mm 和高于 100 mm，单位和定义不同。pass10 包含等号，fail 含未答。missing 是整个原域未答，lost 是有参考未答，raw 只在已答，cap100 在有效参考全分母。原答正确转错与修复用原生直接轴深作基准。
- [edges.csv](edges.csv) 有 192 行。横四和纵一分别取右减左、下减上。strong 只计参考绝对高差 >10 mm 的边。reversed 为反号，erased 为预测零，lost_strong 另计。空值表示相应均值无定义。
- [pairs.csv](pairs.csv) 有 378 行。从 before 到 after 计共同答、补答丢答、改对改错及两端近远方向。H/O 的 ±10 mm 方向以参考为准。prior_near、prior_far 是旧值分别偏近或偏远而改对，to_near、to_far 是原来正确随后出错。中心表和合成表各有独立名称。
- [moves.csv](moves.csv) 有 128 行。距离是合成读数相对同族固定中心的毫米偏差绝对值。enter、leave 为跨进和跨出 ≤10 mm，stay 为始终在内，away 为始终在外。gain、lose 则看相对参考的命中变化。kept_wrong 指中心本来超差且后值也超差。gain_mm 为该组平均未截尾误差的降低量。无跨族中心归因。
- [decision.json](decision.json) 中 H、O 为 dual 减对手的命中数，raw_gain、cap_gain 为对手减 dual 的全域平均误差，正数有利。with_cap、with_raw 分别报告两种误差门，passed 要求两门全过。七个同中心挑战者单判，跨中心及免渲染对手另保留。zero_old_loss 额外检验有无原准失守。

受读入限制，未核对任何原图灰度或重算原观察颜色，也未按原照片灰差分层。前层混合比例和 MSE 在 [audit.json](audit.json) 取自封存摘要。可以核对固定域和原统计与几何、覆盖罚的组合，不能将右眼费用解释为对独立右眼真值的改善。没有运行设备或训练，未检验实物菜单选项在照片代价上的全局最优性。

## 命令

仓库根用 PowerShell 7，`$py` 指向已配置的 conda。公开交叉检查只需标准库，人工检查在 py312 中使用 NumPy 与 SciPy。

~~~powershell
$d='06_实验与结果/reviews/R407'
$src='04_月球数据/通用立体验证'
$env:OMP_NUM_THREADS=$env:OMP_THREAD_LIMIT=$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/cross.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/test407.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/peer.py" --test
~~~

仅持有同一授权时可继续。`$dev` 是原封存材料的共同父目录。无参考验收错误则立即停。主路默认只比对已有成绩。独立路在无 `--save` 时输出紧凑 JSON，不覆盖既有文件，此处只核摘要。所有命令只读原件。

~~~powershell
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/audit407.py" --root $dev
if ($LASTEXITCODE) { throw 'audit' }
& $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$src/score86.py" --root $dev
if ($LASTEXITCODE) { throw 'score' }
$body = & $py run --no-capture-output -n py312 python -I -B -X utf8 -W error "$d/peer.py" --root $dev
if ($LASTEXITCODE) { throw 'independent' }
$bytes=[Text.Encoding]::UTF8.GetBytes(($body -join "`n").TrimEnd()+"`n")
if ([Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)) -ne (Get-FileHash "$d/peer.json").Hash) {throw 'peer'}
~~~
