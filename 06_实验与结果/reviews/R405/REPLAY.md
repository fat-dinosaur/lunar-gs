# R405　离线复核

按 [开分前的判据](PLAN.md) 与 [审计记录](AUDIT.md) 复算。本项只读取已封存数据，不调用训练或 DGR。复算需要对应原始程序版本、LF 受控字节和 py312 数值库环境。首错记录和恢复说明应与成绩一起保留。

## 公开检查

从工作树顶层打开 PowerShell 7，`$conda` 为已批准的 conda 可执行文件完整路径。以下命令不使用任何实物。数据分组和口径来自 R391、R402，核对公开表时也需要其公共程序和结果。

~~~powershell
$dir = '06_实验与结果/reviews/R405'
$env:OMP_NUM_THREADS = '1'
$env:OMP_THREAD_LIMIT = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:CONDA_OFFLINE = 'true'
function Invoke-R405Python {
    & $conda run --no-capture-output -n py312 python -I -B -X utf8 -W error @args
    if ($LASTEXITCODE) { throw 'R405 failed' }
}
Invoke-R405Python "$dir/checks405.py"
Invoke-R405Python "$dir/recover405.py" --test
Invoke-R405Python "$dir/independent/verify.py" --test
Invoke-R405Python "$dir/verify405.py"
~~~

仅在已有本次授权和本机原件时可把 `$root` 设为 R384、R387、R391、R401、R403 与 R405 的共同父目录。R405/identity.json 为既有本地身份记录。用下列只读命令复核原始字节、各步轨迹、预测、计分与判决，不改缓存。

~~~powershell
Invoke-R405Python "$dir/recover405.py" --local $root
~~~

首次运行中的身份核验、预测审计和计分均独占创建记录。不要再次执行创建或训练入口。只读重放保留原封存程序，显式传入原标定的主点差。程序按初次授权只复用 R391 缓存件，先比文件长度、SHA-256 和头字段，再取固定左芯像素。两路独立评分不相互调用。

## 表键

`old`、`row`、`classic`、`free`、`photo`、`open`、`plane`、`group`、`pin`、`no_anchor`、`strict` 是 R401 直接中心。`cpu.` 前缀为 R402 主滤波。`z0.` 为相应角色 DGR 真实初读。`b0.` 和 `b1.` 为两次独立重启后的 60 步读数。`root.` 前缀表示随核轴深按出生 ID 回填，单列作诊断。表面默认主门 α≥.5，后缀 `.loose` 表示 α>10⁻⁶。`accept` 是训练前 group 签收，`change` 是 group 对 classic 的直接 D 改动 >.5 px。`nearH` 和 `farH` 相对初答以 4 px 闭圆分界。`sameH/diffH` 对应 R391 历史两种补法。`contrast` 是点上左灰度 5×5 极差 ≥40 DN、边上端点灰差 ≥40 DN。额外的 `*_delta` 为 R402 固定删项差异域。

- [点层](tables/points.csv)、[横四](tables/x4.csv)、[纵一](tables/y1.csv) 共 3564 行。点层保留原总数 N、no_ref、ref、predicted、missing、交集 both 和参考有效但未答 lost。边层只按参考有效的双端对判。ok10 为完整 10 mm 通过数，fail10 仅计已答超差，total_fail10 另含未答。cap100 统一以有效参考数为分母，逐处最大 100 mm，未答取满。条件 MAE、分位、偏差仅限交集，空格表示无样本。原生和修正视差相减时主点差抵消。old_loss 为原准确点变超差或未答，含 old_missing。高差超 10 mm 的反号含抹平，失答另记。
- [点层得失](tables/points_pairs.csv)、[横四得失](tables/x4_pairs.csv)、[纵一得失](tables/y1_pairs.csv) 共 4914 行。before→after，add 与 drop 是覆盖进退，gain 与 lose 是通过进退，new_good 和 lost_good 单列其中支撑变化造成的部分。common 只限双方作答。signij 表示参考高差绝对值 >10 mm 的对从状态 i 到 j，0 未答、1 反号或抹平、2 同向。
- [联合表](tables/joint.csv) 的 216 个分组仅写正数，状态按四字符读取。各位 0 未答、1 超差、2 通过。formation 依次为 classic 和 group 的两种直接中心、两种 DGR 0 步。train0、train1 分别为同两种 DGR 0 步及该次末态。mix 依次为 b0.double、b0.mix、b1.double、b1.mix。两门均保留。判决见 [decision](tables/decision.json)。
- [独立复核](independent/verify.py) 另行核了 55 件，按自己的 PFM 逐行解码、闭圆和高差实现重算。在 `2bc7c977` 一次提交全表和[另路结果](independent/score.json)后对读。两门各 528 项点和横四分组、420 项配对得失，以及各臂两次 H 通过、极差、强胜、mix 保护和最终判决均一致。逐计数精确相等，均值容差 10⁻⁸ mm。对照 R402 历史中心与 CPU 主滤波的同口径点和边共 825 行也一致。复核者未另做整条轨迹、纵一及移动核诊断，不把这些说成双路独立成绩。
- 计算限单进程单线程 CPU。初次指纹 13.99 s，完整审计 66.13 s，峰值 1046114304 B。主计分首次在 11.54 s 因缺常量导入终止，同一缓存和原函数补接常量后 70.52 s 成功，峰值 524644352 B。全套只读重放逐字节复现各 CSV 和相同判决，峰值 1052082176 B。峰值为进程工作集，包含内存映射页。主审实际运行不计原训练，独立者已交接停止。没有新增下载、候选、训练或设备调用。
