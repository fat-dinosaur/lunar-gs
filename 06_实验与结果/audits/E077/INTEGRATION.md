# E077　成组重复的公开回放验收

[登记](REGISTRATION.md) · [原协议](../../protocols/E077_遮挡冲突.md) · [记录](../../records/E077/README.md) · [C082](../../claims/C082.json)

## 接入前

在 `5bc5b2d7` 的未改入口实跑 `reproduce E077`，因旧检查要求非空 evaluation 而退出 1，未创建目标。原协议只有 development，不能增设测试身份。回放须核对全部公开源及输出、C082 原字节。C082 有五个 JSON 整数 0 对应摘要浮点 0.0，数值精确相等。须保留这五个零、布尔假、空区组列表、未定义完整均值的区别。

## 接入结果

`282fd8a2` 将 E077 按 observation、development 登记，依赖 E073 起点和 E076 提议。保留旧门，核实 [清单](../../records/E077/manifest.json) 的 67 项输入和 2 项输出。统一入口先核清单与 C082 原字节，强制使用新的本机普通子目录，分派 [archive77.py](../../../05_算法代码/ellipsoid_gs/archive77.py) 的 replay。它读取 R385 四张公开分表（合计 7,878 行）、材料及执行回执和预测锁，重建 1,452 行主表及摘要。两份输出均与归档逐字节相同。C082 共 19 项取值一致。

### 科学判断与技术回放分开

1. **第 0 步。** plane 联合保住 122 颗移动核，超过同步稳定的 119 颗，作用预报成立。相对原三轮，原细点完整误差降低 0.067859 mm，横四高差误差增加 0.007236 mm，整体保护也未全过。两族联合相对稳定的五项名义几何均值差都精确为零，不能据此通过严格改善门，也不能推出整个场相同。两族局部三轮分别胜原三轮，仅为第 0 步对照。
2. **第 30 步。** 核对 8 块各 6 个执行角色，按 `Random(77100+i)` 从同一顺序分别洗牌。锁与回执列 48 次执行，keepA 与 keepB 均映射到自身。16 份 keep 的初始参数同指纹，轨迹与最终左读出各有 16 个不同指纹。仅能核对已经登记的执行身份和结果差异，不能从摘要独立证明后端实际执行或随机独立性。
3. **双 keep 的严格门。** 每块每项分别用两个 keep 中误差较小者减本臂误差。第 0、1、2、3、5、6 块的两项较好者分属不同 keep。八块内原细点和横四的最大绝对控制差分别为 0.009759073、0.007997406 mm。逐项改善须严格大于本项最大控制差加 10⁻⁸ mm，缺值不通过，同时须逐块通过双方原保护。相对稳定方案也用同一波动线。plane 对稳定仅第 5 块原细越线，横四仅第 6、7 块越线；thin 只在第 6 块通过原保护，两项都未越线。两族都没有同时过门的区组。不能把八次重启称为八个独立场景。
4. **分母和缺答。** 主域 75,660 点、全地形 99,156 点、原细 50,703 点、原细横四 47,778 条、起伏 570,604 个模板。主表含 306 行常规评分、300 行半覆盖诊断、846 行配对。缺答罚满且完整均值无定义的共 302 行，含全部半覆盖诊断及旧整幅双目 legacy 的全地形和起伏两行。未将其置零，亦未混同两族原三轮。按主表独立重算 157 组比较、1,099 个增益、每组失败集合和通过位，与归档一致。

公开回放不能重新生成候选、验证逐核可见性或重建逐地址参考，不能给出真实误差硬界或其他场景的置信保证。未打开实拍或训练原件。`verified` 只说明记录可回放。

## 复核

仓库根下用 PowerShell 7，`CONDA_EXE` 指向 conda.exe。每次换新的输出目录。均为单线程 CPU。负例用进程内替身及临时目录，不写旧档。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:OMP_THREAD_LIMIT='1'
$py = @('run','--no-capture-output','-n','py312','python','-B','-X','utf8')
foreach ($id in 'E077','E076') {
    & $env:CONDA_EXE @py tools/lunar.py reproduce $id --out "local/regression-$id"
    if ($LASTEXITCODE) { throw $id }
}
& $env:CONDA_EXE @py tools/lunar.py report
if ($LASTEXITCODE) { throw 'report' }
& $env:CONDA_EXE @py tools/lunar.py check --light
if ($LASTEXITCODE) { throw 'light' }
foreach ($test in 'audits/E078/test_abort78.py','audits/E077/test_registration77.py','audits/E076/test_registration76.py','audits/E074/test_registration.py','reviews/R385/test385.py') {
    & $env:CONDA_EXE @py -I -W error "06_实验与结果/$test" -v
    if ($LASTEXITCODE) { throw $test }
}
```

E077 和 E076 回放的四份文件与归档逐字节一致。报告与轻量检查均识别 [E078 中止](../E078/INTEGRATION.md)。轻量检查 157 项与 29 个子检验通过。专项依次通过 6、7、7、6、9 项。[本项单测](test_registration77.py) 含越权目标、覆盖写入、删项、改字节、严格等号、缺失和双 keep 参照。
