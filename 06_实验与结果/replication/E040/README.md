# E040 复算与字段

[预登记](../../protocols/E040_东向亮差.md) · [开发记录](../../records/E040/README.md)。在项目工作树根目录使用 PowerShell 7、py312 和单线程。全流程离线。

## 统一命令

在项目根目录按下节设置单线程后运行，使用空目录或上次相同内容的目录。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B tools/lunar.py reproduce E040 --out local/rehearsal/E040/replay
```

从公开逐窗分位数重算判据。75 行是 15 窗各 5 个位移，每档 59,535 对，主判据分母为 15 窗。输出目录保留清单中的 windows.csv，另写字节相同的 trials.csv 供统一命令核对，别名不属于原清单。 这里只执行公开回放，不读观测缓存。入口先核对原清单及其输入、输出散列，保持预登记和原证据字节不变。

## 公开复核

```powershell
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:OMP_THREAD_LIMIT=$env:MKL_NUM_THREADS=$env:BLIS_NUM_THREADS=$env:NUMEXPR_NUM_THREADS=$env:VECLIB_MAXIMUM_THREADS='1'
$e='06_实验与结果/replication/E040'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$e/test_e040.py" -v
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$e/replay.py"
```

[test_e040.py](test_e040.py) 使用 NumPy 和人工网格检查边界、插值、非正值、共同分母、对数和等号。标准库 [replay.py](replay.py) 固定协议与 E032 清单，核对 15 个原窗口摘要文件、全部 75 行分母与有效性、门槛、各窗比较和三个输出的字节。公开回放从逐窗聚合开始，不能从中恢复原分位数的输入。

## 仅限获准的原首景本机复算

仅在具备原 E032 授权分片、A 首景公开几何内核、首景 XML、NumPy、SciPy 和已批准的 SpiceyPy 时使用。保持上述进程变量，必要时用当前进程的 `PYTHONPATH` 指向已批准的覆盖包。不下载、不重建缓存。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$e/measure.py"
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$e/crosscheck.py"
```

- [measure.py](measure.py) 仅以首景 XML 构造 [原相机](../../../04_月球数据/repeat_projection/forward.py)，只用主选首景姿轨对应日的核。读入复用 [R189](../../reviews/R189/readings.py) 的 `rectangle(0,k)`，逐行只读原矩形对应列段，核对 512 与 701 行分片、E032 散列及有效性。若工作树位于主项目的 `local/worktrees/` 下，仅取分片时切至主项目根。其余情况直接以项目为根。原始数组仅在内存使用。默认与已提交结果逐字节比较；首次生成用了 `--record`，只创建缺少的固定汇总文件，不覆盖。精确字节复现依赖运行环境。
- [crosscheck.py](crosscheck.py) 是测量后添加的独立数值检查，未列入初次生成清单。只针对本次全有效情形，以相同首景范围和相机，交换格心遍历的快慢轴，逐次投影，由 `map_coordinates(order=1)` 在线性原码上采样，乘性 I/F 换算因子在比值中相消。中位数、P90 与发布值差异不得超过 10⁻¹²。若有效性或边界变化则停止。没有改变主结果。

## 读表

[windows.csv](../../records/E040/windows.csv) 每窗五行。`shift` 的 E、N 为东、北，数字为十分之一米。`edge_excluded` 为方窗边界预排数，`planned` 为剩余公共起点数。先按每对两端最早的失效原因，依次扣除 `projection`、`neighbor`、`invalid`、`nonpositive` 后得 `pair_n`；再扣 `other_excluded` 得五项共同有效数 `n`。`eligible` 要求 n≥3,573。`east_ratio_min/max` 是起点所在参考球纬圈长度与名义东向长度的比值范围。`shared` 是两端正权地址有交集的对数。`px_min/median/max` 为原生零基 sample、line 两端二维欧氏距离的最小、中位、最大值。`median/p90` 为绝对自然对数差的分位数。

[summary.json](../../records/E040/summary.json) 的 `le025/le0174` 为达线窗编号，`diagnostics` 为各项描述性对照的窗编号，`hits/verdict` 只依赖东移 1.6 m 主判据。缺失不计通过，也不改变 15 的分母。
