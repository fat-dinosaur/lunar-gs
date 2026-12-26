# E020 影像预测签收合同

只用水平几何和影像预测。此目录不含测高值、真实回执或判分程序。评分时在单独进程中只读公开包。保管方从包外提供 `prediction.json` 的原始 SHA-256 和事先登记的作业承诺。

```python
from pathlib import Path
import sys
sys.path.insert(0, "05_算法代码/eimmart_image")
from contract import read_seal
manifest, rows = read_seal(Path(folder), prediction_sha256)  # folder = out/sealed
assert manifest["job_sha256"] == registered_job
```

## 联调签名

- 标准库入口为 `contract.read_seal(directory, prediction_sha256) -> (manifest, rows)` 和 `contract.binding(station, job, role="evaluation") -> dict`。`job` 在后者中是 64 位小写十六进制作业摘要。方法、域和单位由合同固定。保留 `contract.verify_receipt(r, b)`、`encode(obj) -> bytes`、`sha(raw) -> str` 等原签名。在独立进程将本目录置于搜索路径首位，避免其他区域同名模块缓存。
- `SCHEMA="E020.image-only.1"`，`ARTIFICIAL="E020.double-right.synthetic.1"`。`PIDS=("M1098408548RC","M1098422839RC")`，两景均为右相机。`COUNT=364`，`TRACKS=13`，`FRAMES=883`，`BEAMS=3374`，`SAME=5648`，`CROSS=8179`。`KEYS` 从 `001` 至 `364`。每轨在两类原边权重中各占 1/13。
- 作业脚本按 `eimmart_stage/prediction_stage.py` 的 `check_stage(job_sha256, for_prediction=False)`、`sensor.py` 的 `images(rt,job_sha256)`、`native(cams,model,position,pair)`、`describe(cams,model,position,strips)` 接入。`eimmart_pair.solve_pair(cams,lon,lat,strips) -> (result,maps)`，再调用 `independent_route(cams,lon,lat,strips,result,bounds=bounds) -> result`。`eimmart_orbit.support.read_windows()` 须按 `centers.csv` 顺序给出稳定且通过插值核验的窗口。主搜索不裁成旁证窗口。

## 文件与键

- `out/sealed/` 仅有 `prediction.json` 和 `001.json` 至 `364.json`。清单 `schema` 为 `E020.image-only.1`，`job_sha256` 绑定规范编码的 `job`，`records` 各含 `key,site,receipt_sha256,status`。全部 JSON 使用 UTF-8、键排序、两格缩进、LF 和末尾换行。`contract.read_seal` 只用标准库。读取后仍须比对登记的作业、冻结代码和[水平清单](../../04_月球数据/eimmart_region/README.md)。
- 每窗 `out/NNN/` 有同字节 `receipt.json`、`maps.npz` 和 `pressure.npz`。可独立交付压力表。原图和重投影影像不入包。勿改行尾或重压缩。单窗 `files[文件名]` 给原始 `sha256` 及 `arrays` 的逐数组摘要。逐数组对 `[dtype.str,list(shape)]` 规范编码后接 C 序原字节取 SHA-256。
- `binding.position` 字段为 `key,site,orbit,frames,lon_E,lat_N,point_keys,same_edges`。三位字符串 `key` 按 `centers.csv` 原序，`site=window`，`point_keys` 是 `spots.csv` 该窗原序 `local_id`。共 13 轨、364 窗、883 帧、3,374 斑、5,648 条同帧边。其余 `binding` 字段按 E008 的作业、两景、基准球、网格、方法、掩膜、盘和压力轴定义，`signature` 为规范编码的 binding 的 SHA-256。
- `sensor` 为零高投影、计划及实际裁片起行、有效像元数及裁片摘要。`result.status` 为求解状态，`ok` 表示返回网格，拒判仍交付键和缺测标记。`projected_images_sha256` 拒判为 null。旁证不能修补拒判。
- `spots` 按 `point_keys` 排列。每斑含 `key,record,spot,lon_E,lat_N,es_m,common,fixed,common6,pressure`。`record` 是 `orbit/seq/spot` 的局部帧序号，不等同于原始记录行号。经纬度为度，`es_m` 为本站格网东、南偏移米。按 `window,local_id` 关联水平表中的 `clock_key`。
- `same_edges` 列表的每条边含 `key_a,key_b,bin15,inv_weight,baseline_m`。取 b 减 a，`inv_weight=weight_denominator`，`baseline_m` 为格网上的距离。按原键与原边表关联，不用格网距离重新筛选或分箱。8,179 条跨帧诊断边另从 `edges.csv` 取 `kind=cross` 匹配同一批斑，不能混入主类。

## 支持与读数

方法顺序固定为 `plane, stereo, prior, gs, inverse, joint, traditional, p_direct, p_gs, p_inverse`。域顺序为 `common, fixed, common6`。十法共同域 `common` 和固定域 `fixed` 均给十个值，旧六法共同域 `common6` 给前六个值。高程为相对 1,737,400 m 基准球的径向米。129 × 129 格，步长 1.5 m，行向南、列向东。

- `center[域]` 含 `n,fraction,point_m,disc_m`。格数和比例以 16,641 格为基数，中心点取中心格，D5 取直径 5 m 的完整均匀圆盘。
- `spots[j][域]` 含 `point_full,point_m,disc_full,disc_m,clearance_m,reason`。点和盘按西北至东南对角线分片线性插值。净空取到边界或无效节点相邻闭格并集的最短距离。点需严格大于零，盘需严格大于 2.5 m，均加浮点保护。盘相切即失败，点仍可有效。`reason` 为空表示盘通过，`empty` 为全空域，`missing` 为孔洞，`edge` 为越界。失败向量全部为 null，不能填零或以点替盘。
- 必须有 `common ⊆ common6 ⊆ fixed`。逐斑和逐边分别统计 D5 支持，两端均完整才算边有效。令 S6 和 S10 为同一原边在两个共同域上的有效标志。单列原权重总和中 S6 且非 S10 的部分，并按轨列出。有 S10 而无 S6 属交付异常。拒判、全空和局部缺口保留在原分母中。比较新增方法时，旧方法也从十法共同域读数。六法主域用 common6，十法比较单独保留，不能改变六法准入。

## 压力表

`pressure.npz` 只针对十法 `common`，以 `allow_pickle=False` 读取。先核对文件摘要。每窗 B 个光斑。

|字段|形状与含义|
|---|---|
|`key`|[B] Unicode，与 `point_keys` 完全相同|
|`axis_m`|[17]，−6 到 6 m，间隔 0.75 m，两轴共用|
|`disc_m`|[B,10,17,17]，光斑、方法、南移行、东移列，单位 m|
|`full`|[B,17,17]，逐节点 D5 支持，失败时十法均 NaN|

中心节点 `[...,8,8]` 与独立名义盘在同支持下相差须不超过 10⁻⁶ m，名义值取回执。`spots[j].pressure["3"]` 和 `["6"]` 分别含 `slice=[4,13]` 和 `[0,17]`（行列相同，零基半开区间）。`circle_margin_m` 等于净空减盘半径再减位移半径，`circle_full` 检查连续圆域。`box_full` 检查方框和光斑外接框全部相邻节点，有时更保守。`nodes_full` 是离散节点的支持数，其全数通过仍不足以证明连续域完整。

仅当 `box_full` 为真时给 `interpolation_m,numerical_m` 十法向量，否则两字段均为 null。按 [beam_shift](../../04_月球数据/beam_shift/API.md) 的 P1 梯度余量 K 计算单斑界 K × min(δ/√2, δ²/(π×2.5))，δ = 0.75 m。数值保护为 10⁻⁹ × (1 + 局部绝对高程最大值)。边两端都需通过，再将两端两项界相加。按同一位移先差分并插值，后取绝对误差。两档压力分别保留原权重支持和失效。
