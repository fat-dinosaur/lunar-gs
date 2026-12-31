# R402 离线复核

[开参考条件与执行记录](AUDIT.md) · [两路核验](verify402.py) · [独立方法](independent/README.md)

## 环境和命令

从工作树顶层用 PowerShell 7。`$conda` 指向已批准的 conda 可执行文件。数值库变量只限本进程和子进程。首组三条不需要实物。`verify402.py` 先核程序锁和放行，再核计数、配对守恒、判决与独立者结果。

~~~powershell
$dir = '06_实验与结果/reviews/R402'
$env:OMP_NUM_THREADS = '1'
$env:OMP_THREAD_LIMIT = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:CONDA_OFFLINE = 'true'
function Invoke-R402Python {
    & $conda run --no-capture-output -n py312 python -I -B -X utf8 -W error @args
    if ($LASTEXITCODE) { throw 'R402 failed' }
}
Invoke-R402Python "$dir/checks402.py"
Invoke-R402Python "$dir/independent/cross.py" --test
Invoke-R402Python "$dir/verify402.py"
~~~

若持有当前审批、原锁及同机缓存，`$root` 为既有 R384、R387、R391、R401 和 R402 目录的共同父目录。只读重放命令如下。需要原 R402/identity.json、已有的 R391 单件和项目公开依赖，不下载、不写回缓存。先核全部物件、重载 26 眼次并比对独立预测，再按原约定读取左参考，要求四张表逐字节相同且判决相同。

~~~powershell
Invoke-R402Python "$dir/verify402.py" --local $root
~~~

实际执行全部通过。核表 925 组、1500 条配对，核另路 481 组、37 套原准损失、8 组联合计数。全重放峰值 309161984 B。双路分表首次提交 `b25eb9d2`。代码依赖按 py312 和锁定算术，跨实现或版本若字节变动应先定位，不许据此改原锁。

- [lock402.py](lock402.py)、[audit402.py](audit402.py)、[score402.py](score402.py) 为首次执行入口，使用独占创建。本轮已完成，不要再次运行其创建逻辑。除本项新缓存的启动、状态及汇总外没有改动其余缓存。实际放行前，独立者只收到计划与许可范围，预核成功后另给 [seal](seal.json)、[release](release.json) 两个已提交的 LF 摘要，另路按相同旧参考收据执行。复核者完成后已停止。
- [主人工检查](checks402.py)八项包括负原生 d、单位、两种字节序与上下翻转、窗外异常、行线性与空行、α 等号、前后次序和同深度键、未答与高差、无净变化但互换胜负及全表小例。人工例中 1 m 和 2 m 两层各 α=.5，前者在前，归一 Z=4/3 m。其倒数并非相同前缀权的逐层倒深度均值。另一个反例中通过数净变为零，有两个位置翻转，丢掉一处原准，且共同作答 MAE 改善而全域封顶恶化。
- 不重复作者的候选生成。按 [原记录](../R401/README.md)，共享稠密计算约 11.05 s，全部选择臂合算约 25.01 s，含 11 场写入和共同域至最终散列前约 104.15 s。不能把合并计算开销当作单臂成本。R402 只重放存盘物理场。

## 表键

- [points.csv](tables/points.csv) 的无后缀角色为实际中心，`.main` 为主滤波，`.small` 为额外小滤波。表面读数默认 α≥0.5，带 `_loose` 表示 α>10⁻⁶。`N`、`no_ref`、`ref` 为原总数、缺参考、有效参考。`predicted` 和 `missing` 按原分母，`both` 和 `lost` 仅在有效参考上。`ok10`、`fail10` 为已答通过和已答超差，`total_fail10` 包含未答。`old_loss` 包含 `old_missing`。超差量、分位数和视差只按有答且参考有效计算，空集留空。`below100` 与 `above100` 对应预测减参考小于 −100 或大于 100 mm。
- 点层 `nearH/farH` 以到 O 的 4 px 闭圆分，`sameH/diffH` 延用 R391 两种原供者法的同异 d 掩膜，仅作历史分层。`accept/fallback` 指 group 的 H 签收与回退，`change` 指 group 相对 classic 改变 D 超 0.5 px 的 H。`open_delta/plane_delta/photo_delta/no_anchor_delta` 换相应对手作同一筛选。`contrast` 以锁定左灰度 5×5 极差 ≥40 DN 分。所有像素来源均由候选端或旧输入决定。
- [edges.csv](tables/edges.csv) 的 `x4/y1` 为向右四格或向下一格，后端减前端。对级 `contrast` 按端点灰差绝对值 ≥40 DN。双端有参考才判高差，双端都预测才算回答。`relief_gt10` 是参考绝对高差 >10 mm 的对数，`flat_reverse` 限有答且预测与参考高差乘积 ≤0。`relief_missing` 另记未答。
- [pairs.csv](tables/pairs.csv) 的方向为 before 到 after，`common` 限参考有效共同已答。`gain/lose` 含进出覆盖引起的翻转，`new_good/lost_good` 单列其中新覆盖达标和原达标掉答，`add/drop` 仅计覆盖增减。`common_shift_mm` 是两次输出在共同作答位置的平均绝对差。
- [joint.csv](tables/joint.csv) 依次编码 classic 中心、group 中心、classic 合成、group 合成。0 未答、1 已答超差、2 通过。只列正计数，状态按四字符文本读取。半门及副门各算一次。有效参考内所有状态的和等于固定分母。`decision.json` 只按主门判。统计单位共享同一对照片，未作独立像素假设。
