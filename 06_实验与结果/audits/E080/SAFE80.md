# E080 公开入口的缺答罚分检查

## 接入前登记

基线 `00e3f2c5`。按[原验收反例](INTEGRATION.md)预期，把合并与两带 `half/guard/tt` 封顶均值同时置零，原分表检查仍会接受。只在内存重现，不能据此判断原表错误。保留原清单、指纹和判据，不改作者程序，不重签，不接触照片、模型、评价原件或扫描。

在统一入口加一层通用必要条件。每个非空 score 和 half 行，未答与已答超米每项须至少贡献 1,000 mm 的封顶损失，封顶不许高于逐项上限，也不许超过未截断已答总损失加未答罚款。无已答超米时应满足等式。空域、全缺、部分缺与全答按定义分别验收。内存三表改零、超界与错误分母须拒绝。用实际公开表、新目录逐字节回放、旧中止与普通登记回归及轻量检查验收。

## 基线复现

`00e3f2c5` 的 `archive80.validate` 对四份公开分表 pooled、480、672、directions 解析合并后的原行及三行同时改零的内存副本均返回成功。三行分母为 99,156、49,598、49,558，未答 2,666、121、2,545，合并封顶均值原值 170.22145666357025 mm，仅未答就要求至少 26.88692565250716 mm。原脚本已有范围、汇总及文件指纹检查，因此这个问题限于分表数值检查，不能由此断言磁盘替换可通过完整回放。

## 新增检查的边界

[统一入口](../../../tools/lunar.py)在 `verify_development` 原有清单、散列和主表行数检查后，仅对 E080 调用 `verify_e080_costs`。三个 R393 分表有 5,910 个 score 或 half 行，另独立检查 2,213 行主表里的 411 个 score 和 405 个 half 行。pair 是成对差额，不能按单臂损失套此公式。原始主表与判定没有改写。`report`、`check --light`、`reproduce E080` 都经此检查，最后一项在启动回放脚本前即拦截。直接调用原 `archive80.py` 的行为不变，其 SHA-256 仍为 `074e42c9b783861d9f3082eba493f0107f63711a55757bbeedee155fa3e9ac5b`。

设分母为 n，已答 a，未答 m，已答严格超米 b，失败数 f。要求 0 ≤ b ≤ a ≤ n、a + m = n、f = b + m。非空时，若已答条件 MAE 为 r，按 1,000 mm 封顶的全分母均值为 c，则必须满足

`1000 f / n ≤ c ≤ min(1000, (a r + 1000 m) / n)`。

每个失败项都贡献 1,000 mm，其他项非负且封顶不能提高已答损失。b = 0 时 c 必须等于未截断已答总损失加未答罚款后的均值。按原 10⁻⁸ mm 处理浮点差，计数无容差。n = 0 时三种均值都空，a = 0 且 n > 0 时已答总损失按空和处理，条件与完整均值空，c 必为 1,000 mm。全答时完整与条件均值相同。所有应有均值均须有限且非负。公开分表恰有 82 个空域行、6 个非空全缺行。legacy 与零起伏基线各依自己的已答数检查，不借用正式场的全答状态。

[专项回归](test_registration80.py)把原测试中的罚款计算移到日常路径，另用手算边界及内存替身测试。原三行同时改零、三行逐个改零、仅主表对应行改零，在未改磁盘字节且原指纹均匹配时，新入口均报错，未派发回放。另核部分未答、超米与未答同时存在、计数错位、非有限值、恰在界上、超过条件均值推得的上界和超过硬上界。这里只保证汇总的必要条件，不能从均值还原逐点损失。

## 复验

仓库根、PowerShell 7，`CONDA_EXE` 指向本机 conda。下列命令不重训，回放只写全新本地目录。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:OMP_THREAD_LIMIT='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_ADDOPTS='-p no:cacheprovider'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$py = @('run','--no-capture-output','-n','py312','python','-B','-X','utf8')
$out = "local/safe80-$([guid]::NewGuid())"
& $env:CONDA_EXE @py tools/lunar.py reproduce E080 --out $out
if ($LASTEXITCODE) { throw 'E080' }
$a = '06_实验与结果/audits'
& $env:CONDA_EXE @py -m pytest -q "$a/E074/test_registration.py" "$a/E076/test_registration76.py" "$a/E077/test_registration77.py" "$a/E078/test_abort78.py" "$a/E079/test_abort79.py" "$a/E080/test_registration80.py"
if ($LASTEXITCODE) { throw 'audits' }
& $env:CONDA_EXE @py tools/lunar.py report
if ($LASTEXITCODE) { throw 'report' }
& $env:CONDA_EXE @py tools/lunar.py check --light
if ($LASTEXITCODE) { throw 'light' }
```

实际运行通过。新目录的 `trials.csv` 2,213 行、529,799 字节和 `summary.json` 332,841 字节与归档逐字节一致。跨版本专项 48 项及 172 个子检验通过，`check --light` 通过 157 项及 29 个子检验。`report` 仍列 71 个计分记录与 82 条主张，E078 和 E079 分别中止。未改作者程序、原表、分数、协议、主张或封存指纹。
