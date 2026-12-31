# R391　复算与执行记录

只限本次公开训练首对的已批准裁片。公开包不含照片、原始场、缓存、系统配置、机器路径或逐像素答案。既有离线复算只复用已授权缓存。本文不授予外部下载、扩展区域或迁移用途。

## 证据顺序

|本分支节点|内容|
|---|---|
|`71bf6d4e`|固定 H、O、双门、保护、反证、失败和接收规则。此前已读 R384、R387 的公开汇总|
|`f132c166`|本方接收、审计、评分与九类合成反例，尚未读实件|
|`f5e88ae6`|读两包及 80 件锁后固化 [轴深与分组摘要](seal.json)|
|`205f8c3b`|修正直接视差的像素边界，增两项测试和 [复核](proof.json)。重算轴深与原摘要完全一致，未读参考|
|`3cede75d`|[另路解析器](independent/cross.py)、[无参考预核](independent/precheck.json)、[对照器](compare391.py) 均已提交|
|`f20eee36`|两路无参考判定合规，[放行锁](release.json) 固定程序与接收对象|
|`85f102ab`|仅一次官方 HTTPS 接收，固定 [收据](receipt.json)|
|`66c81230`|两路评分文件同批封存，之后对读。另一实现未读本方解析程序或成绩|
|`dc7144c5`|[公开表验证与离线双路复算](verify391.py)。不改判据或分数|

## 命令

从库根用 PowerShell 7，`$conda` 传入本机已批准的 `conda.exe` 完整路径，固定 py312。数值库限制仅作用在本进程及其子进程。首组三条检查不访问实件或网络。

```powershell
$dir = '06_实验与结果/reviews/R391'
$env:OMP_NUM_THREADS = '1'
$env:OMP_THREAD_LIMIT = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:CONDA_OFFLINE = 'true'
function Invoke-R391Python {
    & $conda run --no-capture-output -n py312 python -I -B -X utf8 -W error @args
    if ($LASTEXITCODE) { throw 'R391 failed' }
}
Invoke-R391Python "$dir/checks391.py"
Invoke-R391Python "$dir/independent/cross.py"
Invoke-R391Python "$dir/verify391.py"
```

完整离线检查需已有的授权资料根 `$root`，其下为原 `R384`、`R387` 和本次 `R391` 单件缓存。可在批准环境内执行下列只读命令。两条均不下载，第一条只检查预测，第二条先重核封存，再在内存复算全部表与另路关键数。文件锁按 LF 字节计算，依赖原 py312 下的 NumPy 与 SciPy。跨版本末位或换行差异应先调查，禁止用重写锁来消除告警。

```powershell
Invoke-R391Python "$dir/compare391.py" --before $root
Invoke-R391Python "$dir/verify391.py" --local $root
```

若确有重建表的授权，`$new` 必须指向获准区域内不存在的新目录。下列命令依旧只使用缓存，不替换原结果。

```powershell
Invoke-R391Python "$dir/judge391.py" $root $new
Invoke-R391Python "$dir/compare391.py" $new
```

## 实测与失败边界

- [无参考审核](AUDIT.md) 逐文件核对 716635649 字节的 80 件 R387 封存结果，另核输入及清单。独立实现对每列求最近行再遍历列，合成穷举 511 个非空 3×3 支撑。两路预核 2×15 幅预测的双精度毫米值连同 NaN 字节相同。核验者使用 `struct` 逐行寻址，本方用负行步长视图，均只解码目标区。
- [授权的官方左文件](https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Adirondack-perfect/disp0.pfm)首次 HTTP 200，22901783 字节，含 23 字节头，净载荷 2880×1988×4 字节，约 12.30 秒。未重定向，无重试。SHA-256 见收据，记录的是此次所得字节，未发现可据以声称官方签名的依据。比例行 −0.003922，据 [Middlebury 格式说明](https://vision.middlebury.edu/stereo/submit3/upload-format.html) 使用小端且不乘比例绝对值。裁片正无穷 912 个，NaN、负无穷、有限非正 D 均为 0 个。未访问其他参考或新图像。
- 本方合成检查 11 项通过。一次含入口与指纹核查的计分墙钟约 14.61 秒，单 CPU 进程按单线程数值库运行。输出 240 行点层、150 行横四层和 1066 行配对。另路复核覆盖两门 15 法的 all/O/H 及 all/OO/HH/mix 共 210 组，含分母、未答、厘米通过、横四反号/抹平与封顶均值，另有 26 个 H 配对得失。整数全同，最大封顶均差 0 mm。离线自验约 21 秒（含启动），重新解析的参考逐点相同，本方三表字节及判决、[另路汇总](independent/numbers.json) 均复现。另路未独立重算灰度对比分层、细距离层、所有分位数或渲染过程，不把本方重放计作额外独立样本。
- 主要失败来自未通过事前的比较和保护。唯一开件前的数值订正是直接像素边界，反例及验证见 [审计记录](AUDIT.md)。配对项按同一坐标归因，不能将错误转正确等同于同一核被移动到正确深度。参考缺失处的质量未知。
- [原执行成本](../R387/README.md) 逐个 50836 核臂为 3050160 核步，逐个 196608 核臂为 11796480 核步。原 60 步时间按 sparse、swap、nearest、row、repeat 分别约 0.519、0.395、0.732、0.805、0.732 秒，含建场与读回约 2.210、0.975、2.367、2.611、2.163 秒。固定次序、启动与硬件影响使其不能外推稳定吞吐。直接法额外训练为零，未单独测其拷贝吞吐。R391 未重训、未运行匹配、未用 GPU。

## 字段索引

`half` 是 α≥0.5，`native` 是原始 α>10⁻⁶。另路的 `positive` 对应后者。无尾数的方法为直接取值，0 和 60 为场读出。`N` 为原始像素或边数，`ref` 为有效参考，`predicted` 含没有参考的预测，`both` 是交集，`lost` 为参考有效而未答。`fail10` 只计已答超限，`total_fail10` 加未答。`ok_px1/2` 及 `over_px1/2` 分割交集。`below100`、`above100` 各表示有符号误差 <−100、>100 mm。绝对误差分位和偏差均按交集算，无样本留空。高差 `flat_reverse` 只在有双端预测、双端参考且参考高差绝对值超过 10 mm 时计抹平或反号。

`paired.csv` 每行从 before 到 after。`add/drop` 为有参考位置的覆盖得失，`gain/lose` 为通过与否的得失，`new_good/lost_good` 是其中因支撑变化的一部分，`common_*` 严格限共同已答。`net=gain−lose`，`flips=gain+lose`。原答和空白分组不会移位。所有封顶值都是误差损失，数值越小越好。
