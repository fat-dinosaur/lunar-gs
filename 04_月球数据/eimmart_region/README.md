# E020 EIMMARTA 水平交接

[登记](PLAN.md) 提交 `0b5f45a`，复用 `6a8bc27` [第 4 名](../next_region/queue.csv) 与原筛选器。冻结中心 65.623708°E、24.117900°N，半径 76 km。双右 M1098408548RC、M1098422839RC，轨 14225、14227，飞行均 −X。沿用原双侧合并的查询框及 53,119 条已有水平记录，不对左景重新选窗。[摘要](audit.json) 的 checked 原样保留当初的两侧环境，selection 和下表只交付 RR。

- [cameras](cameras.csv) 仅两行，[tracks](tracks.csv) 覆盖全部 29 条查询轨。原 600 m 内缩及 UTC 归轨得到全部 13 条合格轨。依次安排 4992、7601、3081、1863、8296、4124、8991、1168、6730、7773、8468、2038、9686，每轨在 28→12 的首档可行。
- [centers](centers.csv) 364 窗，[spots](spots.csv) 883 帧 3374 点。[edges](edges.csv) 同帧 5648、跨帧 8179。与 next_region 各表列序相同，按 window、local_id 在本次范围内连接，clock_key 为轨号/MET/二进制小数刻度/光斑号。方向 b−a，权重 1/weight_denominator，same 与 cross 各自归一至 1，逐轨分数精确为 1/13。勿因后续几何失败改权或删站。
- 独立球面指数映射检查 170 m 方格连续周界到代理内缩边界的最低余量 1.56673 m，点最大单轴偏移约 74.090563 m。该检查使用目录角点，尚不能证明真实像面支持。
- [累计隔离表](exclusion.json) 纳入原历史清单、JACKSONPK01 全部查询轨、相机、关联观测和本区。新旧轨及观测交集为空，最小圆间隔 785.2185 km 以上。7601 是本区关联观测 M152451994 与入选轨的内部重合，按原约定整轨禁开发。相关观测双侧均封锁。清单外开发史与月序列控制仍需总控核实。E014 已考察过本区水平元数据，不声称首次发现或盲选。未读取任何高度、原始 RDR、科学像元或交付包。

## 复算

在工作树根目录运行。只按名读取 01 树内 `next_region/raw/points4.xy` 及 `lro_v68.nrb`，校验原 requests.csv 两个 SHA-256。默认重算并逐表核对，`--create` 限空输出时首次写入。勿从原始数据重新下载。

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS=$env:BLIS_NUM_THREADS='1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python '04_月球数据/eimmart_region/replay.py'
```
