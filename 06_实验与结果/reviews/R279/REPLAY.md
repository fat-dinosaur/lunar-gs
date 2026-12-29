# R279　复算与读表

## 公开核查

在项目根目录执行。第一条只依赖标准库，检查七份汇总证据的计数恒等式、覆盖上界和预定判据。后两条用 NumPy 在人工输入上检查边界、微分与核。三条都不需要任何影像、扫描、预测包或网络。

~~~powershell
$py = 'D:\conda\miniconda3\Scripts\conda.exe'
$d = '06_实验与结果/reviews/R279'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = '1'
function Invoke-R279Check {
    & $py run --no-capture-output -n py312 python -I -B -X utf8 @args
    if ($LASTEXITCODE -ne 0) { throw 'R279 核查失败' }
}
Invoke-R279Check "$d/check_public.py"
Invoke-R279Check "$d/geo/geometry.py" --selftest
Invoke-R279Check "$d/patch/check.py"
~~~

预期两池 H 均为 `[False, True, True, True, False]`，顺序为超米净降、全域 MAE、细层保护、站别超米、可修组捕获。T 的 G 和 F-D 均为 False，P 的 G 是 None。公开算术不能验证像元或替代原始数组复算。

## 授权旧包的重演

下列步骤只适用于原有的受控开发目录布局，本次使用 Python 3.12、NumPy 1.26.4、SciPy 1.17.1，逐项串行。`locked.py` 列出固定的五份公开预测清单散列。读入 E057 签名之前不打开参考或分数。旧输入以工作树的父目录为起点，仅用本题 A、B 各 30° 与 270° 的文件，运行不需要其他站的像元。

- `dec29-polar/local/polar/run/inputs` 和 `run/predictions` 给出同灯校正图和原 S，`dec29-real-init/local/polar_init/run/predictions` 为 photo。
- `dec29-lab/local/e49/run` 只用两种初值的 `init.npz`。`dec29-lab/local/e56/run` 核查包字节，解码只取 T。E042 另一灯的位姿来自公开清单。
- `dec29-lab/local/e57/run` 的预测清单 SHA-256 为 `b58294f0ae42729e678c618f8d50b0b960f1f8dc932a7e72b8dd284df83f3ef9`。预测回执做 JSON 内容核验，24 件 NPZ 按字节核验。对照阶段还核对公开清单列出的源码散列。没有运行作者评分器，也没有重建作者 DLL。
- 预测核准后，使用 `dec29-polar/local/polar/eval` 中的 A、B 两份旧参考。只在对照阶段使用 `dec29-lab/local/e57/scores.json`。本机参考和分数的散列是本次核查记录，不能倒推这些输入在历史上何时可见。

接续上面的 PowerShell 会话。标准输出与临时二进制留在本机，专属工作树的 `local/r279` 会生成或覆写复核缓存，不写任何输入目录或已提交记录。

~~~powershell
Invoke-R279Check "$d/locked.py"
Invoke-R279Check "$d/geo/geometry.py"
Invoke-R279Check "$d/geo/geometry.py" --verify-cache
Invoke-R279Check "$d/patch/check.py" --sample
Invoke-R279Check "$d/source.py"
Invoke-R279Check "$d/direct.py"
Invoke-R279Check "$d/account.py"
Invoke-R279Check "$d/compare.py" --first
Invoke-R279Check "$d/matched.py"
Invoke-R279Check "$d/compare.py"
Invoke-R279Check "$d/score_audit.py"
Invoke-R279Check "$d/dissect.py" --check
~~~

第一阶段的记录见 [independent.json](independent.json)。`compare.py --first` 对照首次分数与两个独立分支，普通模式增加对齐后的全量五纹理核验。`score_audit.py` 分别用原预测分数和复算分数计票。`dissect.py --check` 从中间结果再生成七件，逐字节和仓中证据比较。更换浮点后端或归档方式可能导致末位与包散列不同，需查看 `local/r279/out` 和原证据的具体差别，不能默许换解或有限性改变。

## 文件与分母

所有表以 t、p 表示 T、P 备选池。每条带的编号为 96 行的首行，取中间第 16 至 79 行，坐标为零基绝对格心。

|文件|读法|
|---|---|
|[checks.json](checks.json)|清单核验后两路的全表差异、独立复算差、未评分域、反例及求积方向干预。`first_switch` 的 gained 与 lost 均从首轮看向作者，n 含未评分。`fixed` 是抽查样本。|
|[loss.csv](loss.csv)|按站灯、站、灯和合计的固定分母。`sum_m`、`sum_d` 是绝对误差和，除以 n 得米或像素 MAE。`fine_m` 除以 `n_fine`。`saved` 与 `new` 分别为修回和新增超米。`T0D` 对应作者 T0。|
|[rates.csv](rates.csv)|各格都是计数。`alt` 有备选，`centres` 两解双眼中心有效，`old_ok`、`new_ok` 均限有备选，`geo` 两解均合格。`both_F` 只要求两解 F 有分数，`own_F` 还需几何，`all_five` 是严格共同分母。F 为在自身域支持换解，`shared_F` 为共同域内换解，其他分数同理。`gain_F` 和 `flip_F` 的分母也为 `all_five`。|
|[gates.csv](gates.csv)|在每组有备选者中互斥计数。`old_only` 与 `new_only` 指只有该解失败，`both_fail` 两解都失败。`no_G` 已几何可比却不满足 G。后三项仅在 G 换解时计。|
|[states.csv](states.csv)|两解首个失败原因或有效状态的联合表，仅有备选者，未列组合计零。状态码依次为 1 背后、2 出框、3 最近格坏、4 邻域不全、5 极差过大、6 疑遮、7 相容、8 冲突。|
|[quality.csv](quality.csv)|分双中心、几何合格、G 换解三个条件域。`lost_` 前缀各列可重叠，`only_` 前缀只缺该方法。`F_ok` 到末列组成按址互斥分解，`footprint` 包含越界及坏像元。`all_five` 在本表只检查当前域内五纹理齐全，未额外加几何门。|
|[flips.csv](flips.csv)|首轮与对齐后所有不同换解决定，按方法和地址保留，重复地址可有多行。`first`、`matched` 为两个版本的选择位。空白分差表示不能比较。除首轮 D、F、X 和主决策，还列了忽略几何的纹理诊断。|

`fix` 为原超米新准，`hurt` 为旧低于 50 mm、新超过 50 mm，`recover` 为原超米、新不超过 1 m。`wrong` 为备选绝对轴深误差严格更大。`good`、`fix`、`bad`、`rest` 划分有备选者，依次为原低于 50 mm、原超米新准、两者均超过 50 mm、其余。`fine`、`mid`、`big` 沿用 E042 归档层，`big` 指原超米，`wide` 才是合并的大连通块，`blob` 单列各块。原超米标签在这批记录上用归档深度和 E049 初始读数得到完全相同的布尔结果。
