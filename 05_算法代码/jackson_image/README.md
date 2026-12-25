# JACKSONPK01 双右预测交付

本目录提供逐窗影像预测执行器、5 m 均匀圆盘观测量、位移表、封存与离线核验。目标为 E014 的 436 窗全量交付。此处没有实景运行、正式准入判定或测高成绩。详见[签收合同](SCHEMA.md)、[水平样本](../../04_月球数据/next_region/README.md)。

## 开发检查

从项目根目录运行。开发测试只用人工数组和已公开的水平几何，并在本目录内创建和清理临时文件。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B 05_算法代码/jackson_image/test_delivery.py -v
```

测试覆盖全量人工拒判、重复签收、逐数组身份、伪造首峰、掩膜、单斑和边的签名核对、严格相切、名义盘的独立积分、两档方框和圆域差异、间断续跑及分片互斥。公开回执仅须标准库，解包压力表另须 NumPy。

## 执行顺序

正式作业由总控单独授权、冻结和隔离。输入依赖 [jackson_stage](../jackson_stage/INTERFACE.md)、[jackson_pair](../jackson_pair/INTERFACE.md)、[next_orbit](../../04_月球数据/next_orbit/SUPPORT.md)。预测端只纳入本目录的 `contract.py, observables.py, delivery.py, predict_track.py`。不得将测试、测高数据或评分脚本复制到作业里。

1. 在已获准的独立副本根运行，固定 `-B`。每进程一个 CPU 线程。令 `$jobSha` 为外部持有的作业摘要，`$workers` 为 1 至 436，`$worker` 为 0 至 `$workers-1`。每个进程单独执行下列第一条指令。先在各进程核对完整环境与输入，按原零基窗号模进程数分派。没有单站筛选开关。
2. 每窗先记录零高投影、原生带身份和有效数，再求解十法，随后用该窗公开且已核的 `windows_64_m` 运行稀疏旁证。只有稳定而无区间时传空列表。身份、区间或接口异常停止。拒判仍写空盘与原键。逐窗回读所有数组并重算盘值。重启同一分片时，已完成的窗只核对绑定、裁片身份和重算摘要，不重新拟合。仅允许字节前缀一致的 `.part` 文件接写。运行日志、临时脚本及监控输出放在隔离副本外。
3. 确认全部进程退出码为零且没有其他写入者后执行第二条指令。先复算全量交付，再写 `out/sealed/` 下逐窗回执，最后才写清单并回读。单独保管输出的 SHA-256。封存若中断，仅重新运行封存指令。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B 05_算法代码/jackson_image/predict_track.py $jobSha predict $worker $workers
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B 05_算法代码/jackson_image/predict_track.py $jobSha seal
```

## 独立核验

从项目根另开进程。传入 `$sealed`、包外持有的两个承诺和仅含压力表的 `$tables` 根目录。表按 `NNN/pressure.npz` 排列。省去 `--pressure-root $tables` 只核回执。此工具不加载求解器或相机，不读取私有网格或测高值。签收者仍须核对冻结清单来源和测高材料隔离。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B 05_算法代码/jackson_image/verify_public.py $sealed $predictionSha $jobSha --pressure-root $tables
```

按斑、同帧边及其原权重列出五项互斥计数。边以两端同域都有完整 D5 为准。圆盘失效仍保留点支持。全轨原权重之和为 1，单轨原权重之和为 1/16，禁止在成功子集内再次归一化。

|字段|D5 分类|
|---|---|
|`refused`|求解器拒判|
|`fixed_missing`|求解成功，固定域盘不完整|
|`lost_at_six`|固定域完整，旧六法共同盘不完整|
|`lost_at_ten`|旧六法共同盘完整，新增四法求交后丢失|
|`full_ten`|十法共同盘完整|

`common_disc_reasons` 另按共同域盘支持原因聚合。此处的 `full_ten` 仅表示名义 D5，压力圆域、压力方框和整窗交付各自有独立条件。
