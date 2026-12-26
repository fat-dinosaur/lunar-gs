# E020 · EIMMARTA 双右影像交付

本目录沿用 E014 的十法次序、固定支撑、六法主域、十法共同域、D5 均匀圆盘和两档压力表。仅更换区域绑定、水平清单、轨道分母和接入路径。旧目录不参与导入。离线计算继续使用原公共几何库及已冻结的方向检查函数。

[签收合同与接口](SCHEMA.md) · [水平样本](../../04_月球数据/eimmart_region/README.md) · [预测入口](predict_track.py) · [公开核验](verify_public.py) · [人工测试](test_delivery.py)

## 交接给打包与判分方

- 从 `b7c22a4` 的 `04_月球数据/eimmart_region/` 按原序读取 `centers.csv`、`spots.csv`、`edges.csv`。两景依次为 `M1098408548RC` 和 `M1098422839RC`。共 13 轨、364 窗、883 帧、3,374 斑、5,648 条同帧边和 8,179 条跨帧诊断边。两类原权重分别核验，每轨各占 1/13。跨帧边不加入同帧分母。
- 预测承诺为 `E020.image-only.1`，人工承诺为 `E020.double-right.synthetic.1`。`contract.py` 文件 SHA-256 为 `cc0b6db1e91b1625909289ff023ad3433f3da67a4523c042858ff02abbd2b400`。作业承诺和最终预测摘要由保管方另行产生。不得以合同文件摘要代替两者。
- 隔离预测目录只纳入本目录的 `contract.py`、`observables.py`、`delivery.py`、`predict_track.py`。其余源文件由总控按作业白名单和实际版本锁定。包括 `eimmart_stage`、`eimmart_pair`、`eimmart_orbit`、`eimmart_images` 和原有公共 `beam_group`、`beam_shift`、`laser_support`、`external/guarded.py` 等依赖。`delivery.orientation` 保持原读法，只从白名单中已有的公共文件提取纯方向检查函数，封存无需启动相机。禁止加入测高数据、评分程序或测试脚本。
- `eimmart_stage` 的 `prediction_stage.check_stage` 和 `sensor.images` 分别核验隔离作业及影像资产。原生条带 400 行、5,064 列，科学列为零基 [24, 5024)。零高行取最近偶数舍入后减 200，起行合法范围为 0 至 51,824。两景身份、裁片起行、有效像元数和摘要随窗保存，续跑逐项比对。
- `eimmart_pair.solve_pair` 负责原 ±11 km 全域搜索及十法求解。`predict_one` 调用该入口时不传旁证区间。随后 `independent_route` 单独接收 `eimmart_orbit.support.read_windows()` 对应的 `windows_64_m`。要求窗序、站点、轨号、经纬度、`stable_64` 和 `interpolated == "checked"` 通过。稳定而无区间时传空列表，旁证不能替换首峰或拒判。
- 输出沿用 `out/NNN/{receipt.json,maps.npz,pressure.npz}`，封存后 `out/sealed/` 只含 `prediction.json` 和 `001.json` 至 `364.json`。公开读取只需标准库和签收合同，复核压力表时另需 NumPy。`read_seal` 检查回执与记录承诺，外部还须核对冻结作业摘要。公开核验不复算私有网格，完整网格与盘值由封存步骤复算。

## 仅人工自检

从仓库根目录以 PowerShell 7 执行，`$conda` 指向已有 conda 可执行文件。测试只用公开水平表、人工数组和构造的传感器元数据。临时文件在本目录内建立，测试结束自动清理。不会调用正式阶段、求解器、相机或评分器。

```powershell
if (-not $conda) { $conda = $env:CONDA_EXE }
if (-not $conda) { $conda = Read-Host '输入本机 conda 可执行文件路径' }
& $conda run -n py312 --no-capture-output python -B 05_算法代码/eimmart_image/test_delivery.py -v
```

测试覆盖 364 个全拒判人工窗的封存与重复签收、13 轨原权重、无压力表及含表的两条核验路径、五种 D5 支持分类、错误首峰和掩膜、严格相切、两档压力算子与边差、传感器边界、断点与分片、摘要篡改。全拒判是刻意构造的测试输入，不能作为真实覆盖率。另用人工成功窗检查十法网格和实际的读回重算逻辑。

本次自检基线为 `160d60a`。四张公开水平表（含 `cameras.csv`）逐文件与 `b7c22a4` 比对相符。14 项单线程测试通过，Python 进程峰值工作集约 104.2 MB。另用 `python -B -S` 的 py312 进程核对合同、公开验证器及水平表读取，不加载 NumPy、SciPy、相机或作业环境。五个迁移文件共 49 个函数定义（含内嵌函数），逐个用语法树核对参数与默认值，与原接口一致。这些检查未验证其他组的最终打包、影像资产、正式窗口的成像支持或实际峰值内存。

## 保管方的接入命令

以下命令供冻结完成、另行批准后的隔离作业使用。本次开发未运行实景。各进程独立启动并禁写字节码。`$jobSha` 为预先持有的作业摘要，`$workers` 从 1 到 364，`$worker` 从 0 到 `$workers-1`。每个进程一个 CPU 线程，按零基窗号模进程数分派，没有任意选站开关。

```powershell
& $conda run -n py312 --no-capture-output python -B 05_算法代码/eimmart_image/predict_track.py $jobSha predict $worker $workers
```

每个窗的缺测都保留原键。完成窗只核绑定、裁片和重算摘要，未完成文件仅接受字节相同的前缀。相机和求解模块按路径核验，已有输出不覆盖。日志与监控留在隔离目录外。全部进程正常退出且没有其他写入者后，另行执行封存。先遍历全部窗口回读并重算，再建立公开目录、逐份写回执、最后写清单，回读后打印摘要。封存中断只重试封存命令。

```powershell
& $conda run -n py312 --no-capture-output python -B 05_算法代码/eimmart_image/predict_track.py $jobSha seal
```

从独立核验目录运行，`$sealed` 是公开包路径，`$predictionSha` 和 `$jobSha` 取自包外，`$tables` 仅需按 `NNN/pressure.npz` 摆放压力表。不核表时省略 `--pressure-root $tables`。

```powershell
& $conda run -n py312 --no-capture-output python -B 05_算法代码/eimmart_image/verify_public.py $sealed $predictionSha $jobSha --pressure-root $tables
```

`all_tracks` 与 `by_track` 各按斑、同帧边和同帧边原权重汇总。单斑取自身，边要求两个端点均有完整 D5。各状态互斥。原权重保持冻结，不在成功子集内归一化。

| 字段 | 含义 |
|---|---|
| `refused` | 求解器拒判 |
| `fixed_missing` | 成功返回网格，固定域盘不完整 |
| `lost_at_six` | 固定域完整，六法主域盘不完整 |
| `lost_at_ten` | 六法主域完整，十法共同盘不完整 |
| `full_ten` | 十法共同盘完整 |

`common_disc_reasons` 单列十法共同域名义盘的支持原因。压力圆域、压力方框及逐站交付另行核验。冻结协议、打包、实拍运行、判分及人工门禁均由各自责任方控制。
