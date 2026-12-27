# E035 · 部分信息下选峰的独立数值核验

[预登记](PLAN.md) · [数值结果与反例](RESULTS.md) · [机器摘要](summary.json) · [R168](../../reviews/R168/README.md)

**只做人工高斯试验。** 先看部分坐标挑一行，再用整行做单侧检验。可见行完全相同的 16 候选例，单次 5% 门槛仍对应最坏 5%。64 个正交候选各暴露 10% 噪声能量时，最坏误报已达 17.3081%，按可见信息校正后回到 5%。固定 Pearson 规则的最坏均值未必全零。没有真实影像或高程结论。

## 入口

从工作树根目录用 PowerShell 7，以下命令只读已归档的表。按项目约定以 py312 启动。若没有设置 `$env:CONDA_EXE`，请把代码中的 `$condaExe` 赋为本机 conda.exe 的完整路径。轻量复算和失效注入均加 `-S`，无需 site-packages。

```powershell
$condaExe = $env:CONDA_EXE
$dir = '06_实验与结果/replication/E035'
& $condaExe run --no-capture-output -n py312 python -B -X utf8 -S "$dir/audit.py"
& $condaExe run --no-capture-output -n py312 python -B -X utf8 -S "$dir/test_audit.py" -v
& $condaExe run --no-capture-output -n py312 python -B -X utf8 -S "$dir/audit.py" --rates
```

- CI 只需第一行复算命令。默认输出 JSON，失败非零退出。`--rates` 在标准输出给每个事件的分母、计数、概率和标准误，`a_hit_first` 等也是联合事件，求条件率要另除以对应的 `first` 计数。
- [audit.py](audit.py) 的 `verify(root)` 接收含四张 CSV 及 `summary.json` 的 Path，返回核验后的摘要。`evaluate(tables)` 接收四个文件名到 bytes 的映射，重算摘要，`canonical(...)` 将浮点数保留 12 位有效数字。核对顺序、键、分母、数值、解析等号、统计判据和 LF 字节散列。仅标准库独立积分的三个最大误差诊断允许跨系统末位差 $5\times10^{-14}$，登记的积分验收容差始终为 $2\times10^{-9}$。集成时优先用脚本子进程，直接导入需让本目录的同级模块可见。
- [reference.py](reference.py) 与 [schema.py](schema.py) 只用标准库。前者独立计算最大值密度积分及另一路二元角度积分，后者列出固定键、种类和文本精度。[test_audit.py](test_audit.py) 在内存中注入缺行、重复、错误分母、非有限值、非法计数、积分两列同错和异常频率。轻量复算无法从汇总计数恢复原随机向量。

**离线全量重演**用下一条命令。原环境为 Python 3.12.13、NumPy 1.26.4、SciPy 1.17.1，单进程，BLAS 单线程，分块 2,048，首次模拟约 9 秒。没有安装步骤。

```powershell
& $condaExe run --no-capture-output -n py312 python -B -X utf8 "$dir/run.py"
```

[run.py](run.py) 默认重算四表并与归档逐字节比对，仅把 CRLF 规范为 LF。`generate()` 返回相同四表的文件名到 bytes 映射，在独立进程导入数值库之前限定线程数。全量重演对数值库版本及末位敏感，若发现差异保留输出。`run.py --save` 与 `audit.py --save` 只用于首次建档，已有对应材料会拒绝覆盖。统一记录与项目入口另由总控维护。

## 四表的含义

| 文件 | 行数 | 读法 |
|---|---:|---|
| [finite.csv](finite.csv) | 96 | `case,cut` 对应预登记的 16 例 × 6 个门槛。c 以噪声标准差为单位。`p_comp,p_all` 为压缩尾和全同时尾，`_alt` 是另一条积分或解析对照。 |
| [hits.csv](hits.csv) | 96 | 同一行键。除键外均为整数。`comp,all` 使用两条独立的对照流。`fixed,visible,frozen,attack,pearson` 是 F、V、Z、A、P 规则的联合误报数。`noise,observed` 是 A 的选中噪声超限及观测超限数。`a_first,p_first` 记录选中第一项，`a_hit_first,p_hit_first` 记录同时误报。`changed,gain,loss` 为 A 相对 Z 的换标签、误报新增及丢失。P 只适用例 7–10，空白不计零。 |
| [limits.csv](limits.csv) | 120 | `k,family,cut` 对应 8 种规模 × 5 族 × 3 个固定门槛。$m=2^k$，`log_m` 为自然对数。`lambda` 为正交族的可见能量或同向族第一层能量。`width` 为可见高斯宽度。`p,p_alt,p_limit` 是两路积分和理论极限，`mills_lo,mills_hi` 只用于正交三族。 |
| [ranks.csv](ranks.csv) | 21 | 第 13 例独立模拟校准。`k` 代表表内不小于观测的个数，0 到 20 均保留。 |

[experiment.py](experiment.py) 先从可见数据作出六组选择，再生成完整的不可见坐标，按行的真实方向投影。压缩对照改用另两条流生成可见向量和同一个公共标量。[laws.py](laws.py) 不读取实际试验向量，直接按预先规定的相关或正交几何计算分布。

**复核记录。** 预登记提交后才运行专用积分和抽样。初版 Pearson 规则用最大负符号评分，非零输入与登记相同。为覆盖训练差恰为零的边界，改成预登记的严格不等式，零输入和平局取第一项。固定六点边界检查通过。按原种子重新生成的四表散列均未变。未以重跑增加分母。摘要中误差用有效数字表示，避免把极小的核对差舍成零。
