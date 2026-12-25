# E008 双右影像预测端

[事前预案](PROTOCOL.md) · [评分端数据字典](SCHEMA.md) · [开发例回执](development_receipt.json) · [依赖清单](pins.json)

本目录只负责准入后的影像预测与封存，正式场景、门槛、签发和评分由总控管理。**这里没有正式五例或实景结果。** 开发只用已开放人工 dev/1、空白图带、公开水平几何和相机内核。工具不下载任何东西。公开回执不含任何影像数组。

## 操作顺序

以下为总控在独立授权后运行的接口。先在合并后的主仓根目录执行，使用 PowerShell 7。选择外部摘要时必须取事先单独保管的值。作业、预测两个摘要也要分别登记。不要在发布、交付或评分时依据本地现有文件补算授权。

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$job = '05_算法代码/double_right_image'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$listing = & $conda run --no-capture-output -n py312 python -B "$job/prediction_stage.py" inventory
if ($LASTEXITCODE -ne 0) { throw '未能核对源清单' }
$source = $listing | ConvertFrom-Json -AsHashtable
```

1. `inventory` 只读白名单代码、公开位置表、配置和事先登记的 `06_实验与结果/protocols/E008.json`。返回 ASCII 转义 JSON，`$source.prediction` 是全部 57 项源文件的路径到**原字节** SHA-256 映射。48 项公共依赖还要与主树 2d815f2 的 LF 摘要一致。由总控将 `prediction` 原样写入 `06_实验与结果/protocols/E008_sources.json`，另写 `gate` 对象。仅有三个门禁字段，`summary` 为 `06_实验与结果/replication/…/summary.json` 或 `local/…/summary.json` 的正斜线相对路径，`summary_sha256` 为该文件原字节摘要，`prediction_sha256` 为独立保管的正式人工预测承诺。锁定 E008_sources.json 原字节小写 SHA-256 作为 `$freeze`。这份文件本身不参与自指。
2. `stage` 按指定清单和摘要核验唯一汇总、类型、角色、分母、合格数、危险数、proceed、五张表的摘要字段和正式预测承诺。只读汇总，不打开五例任何个体工件，不读表内容。门禁未通过时不接触实景。审核通过后复制到此前不存在的 `local/external/E008/image_run`，全程校验原始字节。已有目录不覆盖。首次复制异常时记录原因，保留未完成目录，不把它视为可运行作业。

```powershell
$staged = & $conda run --no-capture-output -n py312 python -B "$job/prediction_stage.py" stage $freeze
if ($LASTEXITCODE -ne 0) { throw '未生成有效作业' }
$jobSha = @($staged)[-1]
$stagePath = (Resolve-Path -LiteralPath 'local/external/E008/image_run').Path
if ((Get-FileHash -LiteralPath (Join-Path $stagePath 'job.json') -Algorithm SHA256).Hash.ToLowerInvariant() -cne $jobSha) { throw '作业摘要不一致' }
Set-Location -LiteralPath $stagePath
```

3. 记录 `$jobSha` 后在隔离目录执行。同一进程只占一个 CPU 线程。`predict` 省略 worker/workers 时为 0/1。若总控另外分配 W 个 CPU 进程，各自在隔离根指明 `predict i W`，i 为 0 至 W−1，W 在 1 至 219 之间。不要让两个进程处理同一站。按固定顺序取模分工，线程数、完成时间与进程号均不进入科学预测摘要。没有站点筛选选项。所有进程均需结束且退出码为零再签发。

```powershell
& $conda run --no-capture-output -n py312 python -B "$job/predict_track.py" $jobSha predict
if ($LASTEXITCODE -ne 0) { throw '工作分片未完成' }
```

4. 同一命令可续跑，已完成站核验图带、回执、保存数组、定向掩膜和全部盘预测。未完成站重算后只接受完整相同的旧文件或可确定为同一内容前缀的 `.part` 文件。差异立即停止，不能覆盖。科学拒判按原状态保留且零交付，技术错误需另查。续跑不接受已开始签发的目录。
5. `seal` 仅用已锁定的源码、公开几何、job.json、219 站私有数组和回执，可在原目录重复执行。无需载入原影像、内核、SPICE、PyTorch、OpenCV 或门禁原文件。需 py312 的 NumPy 和 SciPy 来重新积分与复核。未全部完成或多出文件时停止。逐站重新核对图件、共同掩膜、有限域、六路同域、定向、D5 和压力表，最后写 `out/sealed/prediction.json`。重复签发要求已有工件字节一致。只有命令成功退出并且返回独立登记的摘要，公开包才完整。

```powershell
$sealed = & $conda run --no-capture-output -n py312 python -B "$job/predict_track.py" $jobSha seal
if ($LASTEXITCODE -ne 0) { throw '签发未完成' }
$predictionSha = @($sealed)[-1]
if ((Get-FileHash -LiteralPath 'out/sealed/prediction.json' -Algorithm SHA256).Hash.ToLowerInvariant() -cne $predictionSha) { throw '预测摘要不一致' }
```

读取 `out/sealed` 只需 Python 3.12 标准库和 [contract.py](contract.py)，接口为 `read_seal(directory, prediction_sha256)`。必须先独立保管预测摘要，再按总控协议开放下一阶段。摘要链能检查封存后的修改，不能证明操作者身份、锁定时刻或阻止同时改写程序和外部承诺。复制白名单和联网阻断属于进程内防误用措施，不构成操作系统级的安全隔离。

## 依赖、方法与验证

- 预案版本 58f4747 初列 47 项。首次隔离启动发现已锁定相机助手导入时还需要同提交的公开 `04_月球数据/lalt_orbit/plan.json`，当场在读取科学资料前停止。保留原清单，另在 [prediction_stage.py](prediction_stage.py) 锁定这份纯配置的 LF 摘要。无新增观测、相机参数调整、方法变更或门槛改动。
- 固定软件运行文件 10 件，仅从已备本地 SpiceyPy 8.4.0 复制。相机资产为 13 个指定内核和四份相机标签。两幅双右 NAC CDR 仅正式阶段允许复制。所有资产均保留在本地。每次打开影像前检查隔离路径、作业身份、原始字节、原生顺序、产品与内嵌头。既有相机导入链需要两个 acquire 模块中的常量和摘要函数，脚本不调用采集入口。开发演练及预测入口禁止网络连接。不要把全仓、其他 Python 项目路径或测试目录加入 `PYTHONPATH`。
- 求解器固定调用 [双右接口](../double_right/README.md)，ES04、v02、PDS3、相机 CK v09。两个右探头均按 scan order，零高投影中心行偶数舍入减 200 起，列 [24,5024) 为科学区，绝不翻转。宽域主解与后续优化不接收斑键、光斑位置、位移压力或实测值。稀疏解只作旁证。求解完成后才按原位置归档六路 P1 圆盘值。
- 本地 `maps.npz` 保存 31 个非影像数组，重投影影像仅保存散列。共同域和固定域都交付中心点与 D5。主域在 ±3 m、±6 m 两档检查完整支持，用一份独立 NPZ 留存最大压力表。任何阶段不得因为缺点、拒判或支持缺失删掉站。约 1.8 GB 原资产副本外还需留足 219 站的压缩数组和回执空间。按此前单站人工运行约 26 秒简单外推，串行约 95 分钟，实际随纹理、拒判及硬件而变。
- [开发演练](development.py)将开放 dev/1 的求解结果和全部 32 数组与旧封存记录对照，复算并核验 35,219 字节的 [回执](development_receipt.json)，LF SHA-256 为 `bdc1a70fa2ccb51b22569f9a26843f53116ac45961241f7c08d06ea89f54cf8b`。两次回放一致。全空图带密集和稀疏分别拒判为 no_overlap 和 insufficient_valid_pixels，全站定点与盘预测为空。
- [10 项测试](test_delivery.py)检查门禁、错误摘要、直接访问、白名单、网络、DN 转换、分片、续跑、独立运行库与相机投影、两档位移交叉核对、空白全量签发与篡改。隔离测试只复制公开源码和已备软件、相机标签及内核到临时目录。逐站投影核验 219 个站都能从零高中心截取 400 行。219 站空白测试用同一固定空记录与各站公开几何检查分母和重复签发，没有生成测试场景，也没有运行真实求解。测试目录退出清理。真实成像可用性、正式门禁和最终精度均未经此处验证。

在合并前的独立开发树或合并后的主树根，按前述环境运行下列验证。演练固定读取已授权 dev/1 中的 image.npz，不接受其他路径。临时相机副本约 680 MB。

```powershell
& $conda run --no-capture-output -n py312 python -B "$job/test_delivery.py" -v
& $conda run --no-capture-output -n py312 python -B "$job/development.py"
```
