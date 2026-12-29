# R294　复算入口

## 公开复核

在项目根目录用 PowerShell 7 执行。第一条只需标准库，检查发布清单、汇总逐层加总、缺测回执、误差档、各域交集、W 独有来源、供给复用以及分区假设下的算术界。后两条是 NumPy 人工测试。三条不需要实拍包、扫描或网络。

~~~powershell
$py = 'D:\conda\miniconda3\Scripts\conda.exe'
$d = '06_实验与结果/reviews/R294'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/check.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/forward.py" --selftest
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/ray/ray.py"
~~~

## 原授权环境下逐格重演

本次用 Python 3.12、NumPy 1.26.4、SciPy 1.17.1。脚本按工作树的相对位置查找数据。需要同级的 `dec29-polar/local/polar/run/{inputs,predictions}`、`dec29-polar/local/polar/eval`，`dec29-lab/local/e49/run` 下 sgbm 各带 `init.npz`，`dec29-lab/local/e57/run`、`dec29-lab/local/e58/run` 中 A、B 两灯对应条带和清单。旧 T 来自 E057 存档。只读这些位置和本树公开文件，缺少授权旧数据时只能做上面的轻核查。

本树 `local/r294` 为临时区，重演会覆写其中同名复核缓存。先用独立程序在所有接收格投送和算图像证据，检查锁后再评分。`lock.py` 按公开清单验证 24 件预测、回执、四个方向标签及其锁内源码，不加载作者 DLL。参考指纹与当前持有的 Q 档比对，不能证明历史访问顺序。`mass.py` 为核对全幅计数单独累计近层贡献，不在带外评分。`--local` 还要求本机数组指纹和汇总一致，换后端有末位不同应核查实际差分。

~~~powershell
$ErrorActionPreference = 'Stop'
$py = 'D:\conda\miniconda3\Scripts\conda.exe'
$d = '06_实验与结果/reviews/R294'
$img = '../dec29-polar/local/polar/run'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
function Invoke-R294Review {
    & $py run --no-capture-output -n py312 python -I -B -X utf8 @args
    if ($LASTEXITCODE -ne 0) { throw 'R294 复算失败' }
}
Invoke-R294Review "$d/forward.py"
Invoke-R294Review "$d/evidence.py"
Invoke-R294Review "$d/votes.py"
Invoke-R294Review "$d/lock.py"
Invoke-R294Review "$d/ray/ray.py" --run $img --out local/r294/ray
Invoke-R294Review "$d/zones/zones.py" --run $img --out local/r294/zones
foreach ($part in 'mass','reconcile','trials','fill','rejected','reuse') {
    Invoke-R294Review "$d/$part.py"
}
Invoke-R294Review "$d/check.py" --local
~~~

## 读表规则

- [首次结果](frozen.json)和[全量差分](compare.json)用于查投送前后的身份与计数。`fields` 是原 S 有值处，D1 及各提案可算性单列。`ray` 比较全宽独立射线。`mass` 区分全幅与六带。`missing` 是各带无 S 的提案数。[原计分核对](trial_check.json)核对 `trials.csv` 所有非空数值列。
- [分母](population.csv)中 `holes` 是全宽无 S，`hole_roi` 再限横幅，`hole_q` 再与 Q 交。`old_q` 是原分母。`N_outside`、`N_noq`、`N_q` 依次是 N 在横幅外、横幅内无参考、可评分的缺测供给。`any6`、`all6` 都在 `hole_q` 内。
- [缺测结果](fill.csv)的 `own` 在固定的 `hole_q` 上计数。`provided` 加 `empty` 等于 `holes`。`hit50` 为严格小于 50 mm，`other_le1` 为其余不超过 1 m，`over1` 为大于 1 m。`onepx` 独立判断不超过 1 px。`sum_m`、`sum_px` 只累加有提案者的绝对误差，除以 `provided` 才是条件均值。`six` 限六法都能投到的地址。`same` 是同址选择较小半径的反例，`holes` 仍为全组缺口。没有有值项时条件均值未定义。
- [竞争明细](conflicts.csv)区分 `all` 六带全宽、`hole` 全宽无 S、`scored` 原有 S 且有 Q、`hole_q` 无 S 且有 Q。`events` 包含同格多次，`supplied` 每格只计一次，`multi` 至少两次。`front_events` 和 `multiple_front` 只看距最前不超过 1 px 的视差层。`different` 与 `beyond1px` 是最近半径与最前深度的差分别超过 $10^{-8}$ 及 1 px 的格数。W、Z 末四项未计算，留空。[例和分位数](details.json)含 N 的条件中位数、95% 分位数、最大误差，单位 m。
- [交集](overlap.csv)与 [W 独有拒因](excluded.csv)加和恢复 W。胜出者为独立三维路径按同深最小下标取得的源格。`both_low` 等为窗口标准差不足，`corr_low` 只含相关能算但低于 0.8。[示例](examples.json)为各站灯符合分类的首个行主序地址。[同站两灯重复](repeat.csv)仅检验同址，不择优。[源地址复用](reuse.csv)的 `distinct` 是当前站灯和子集用到的胜出源格数，`band0` 至 `band5` 依次为六条带。
- `lower` 双方 T，`band` 任一 T/P 去掉双 T，`other` 双 X，`unresolved` 其余。`upper` 为前两者并，`not_other` 为去掉双 X。`full` 含所有分区。T、P、X 在这里是照片语义，和方法代号语境不同。见[分区交叉复核](zones/README.md)与[原有值和缺测分母](zones/denominators.json)。
