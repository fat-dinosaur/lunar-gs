# E008 交给评分端的数据字典

工件分三层。公开包只取 `out/sealed/`。主清单 `prediction.json` 和 `001.json` 至 `219.json` 共 220 件，按站点原顺序。可另行发布的压力盘表为 `out/NNN/pressure.npz`。本地核验层另有 `out/NNN/maps.npz` 和与公开单站回执逐字节相同的 `receipt.json`。没有原始或重投影影像数组。全部预测量单位为米，掩膜为布尔值，阈值和诊断另见下表。

## 公开回执读取

用标准库在独立评分进程中读取。`digest` 从事先单独保管的预测承诺取得。此只读接口不导入求解器、相机软件、影像或评分材料。评分协议还应核对它预先登记的作业摘要、源码摘要和外部预测承诺。

```python
from pathlib import Path
import sys
sys.path.insert(0, "05_算法代码/double_right_image")
from contract import read_seal
manifest, rows = read_seal(Path(folder), digest)
assert manifest["job_sha256"] == registered_job
```

主清单的 `schema=E008.image-only.1`。`job_sha256` 是隔离作业的 `job.json` 原始 SHA-256。`job` 保留冻结摘要、准入摘要、预测代码和资产清单及软件版本。`records` 固定 219 行，各含 `key,site,receipt_sha256,status`。由记录核对全部单站原始字节才返回。最终提交摘要不保存在包内。所有 JSON 规范化为 UTF-8、键排序、两格缩进、LF 和末尾换行。请勿重写 JSON、文本模式签出成 CRLF 或重新压缩要校验的 NPZ。

|单站字段|解释|
|---|---|
|`binding.position`|`key` 为原序三位站号，`site` 为公开测站键，`orbit` 为轨号，`frames` 为发射帧数，`lon_E,lat_N` 为站心经纬度，`point_keys` 为斑键有序列表，`same_edges` 为同帧边数。|
|`binding` 其他字段|角色 evaluation、作业 SHA、两景顺序、基准球与网格、盘直径、方法、域和压力轴。`signature` 为 binding 单独规范编码的 SHA-256。|
|`sensor`|按相机顺序有零高投影、计划与实际首行 `line0,actual_line0`、有效科学像元数 `finite`、输入图带数组身份 `strip_sha256`。仅有摘要。|
|`result`|保留求解器原有 `status,chosen,modes,sparse` 及按求解阶段可用的原峰、次峰、细化峰、否决、间隙和掩膜计数。`bias_px` 为第二景观测行减名义行。稀疏旁证不参与选解。`projected_images_sha256` 为重投影影像数组摘要，拒判为空。|
|`files`|`maps.npz`、`pressure.npz` 各有原字节 `sha256` 和 `arrays` 逐数组摘要。后者是对 dtype.str 和形状组成的列表规范 JSON 后接 C 序字节计算 SHA-256。|
|`center[域]`|`n,fraction` 为共同或固定掩膜格数和占 16,641 格的比例。`point_m,disc_m` 分别给站中心值和完整 D5 盘均值。|
|`spots`|严格按 `binding.position.point_keys` 排列。`key` 为原斑键，`record,spot` 从一开始，`lon_E,lat_N` 为地理度，`es_m` 为本站网格东、南偏移米。各斑都保留 `common,fixed,pressure`。|
|`same_edges`|每边 `key_a,key_b,bin15,inv_weight,baseline_m`。由 `key_b` 减 `key_a`，`baseline_m` 为网格重投影距离。按原键与原公开边表连接，禁止只靠行号。原同帧边权重为 `1/inv_weight`。跨帧差值可从两端回执按原跨帧清单另算，不能混入同帧主类。|

方法向量顺序为 `plane, stereo, prior, gs, inverse, joint`。每个 `spots[j][域]` 包含 `point_full, point_m[6]`、`disc_full, disc_m[6]`、`clearance_m, reason`。其中 `clearance_m` 为光斑中心到网格边界或无效邻格并集的最短距离。中心点要求严格正余量，D5 要求扣除半径 2.5 m 后仍严格为正，含数值保护。`reason` 指盘支持，空字符串为通过。允许点值有效而圆盘失效。站拒判则两种域的两类向量都为六个 null。缺失不记作零高程。全站失败仍保留所有键，不能用旁证或其他方法补点。

## 位移盘表

`spots[j].pressure["3"]` 和 `["6"]` 只针对 common。`circle_margin_m` 为名义净空减盘半径再减位移半径，`circle_full` 反映完整连续闭圆域的 D5 支持。`box_full` 还要求整个平移方框加光斑外接框的所有邻格都有效，可能更保守。`nodes_full` 是对应方框内有完整 D5 支持的离散节点数，不能代替连续域条件。`slice=[u,v]` 为两轴相同的零基半开切片，3 m 用 `4:13`，6 m 用 `0:17`。只有 `box_full` 为真才给 `interpolation_m[6]` 和 `numerical_m[6]`，分别为表插值界与数值保护量，单位米。缺失时这两项整体为 null。

|pressure.npz|形状与语义|
|---|---|
|`key`|`[B]` Unicode 数组，与回执 B 个斑的顺序完全相同。|
|`axis_m`|`[17]` 由 −6 到 6，步长 0.75 m，东西、南北两轴共用。|
|`disc_m`|`[B,6,17,17]`。方法、南移行、东移列。`[...,8,8]` 与回执名义 D5 采用独立积分，签发要求差值不超过 10⁻⁶ m。正式名义分数一律用回执。|
|`full`|`[B,17,17]`，逐节点严格 D5 支持。缺失节点在全部六路为 NaN。|

下例只读一站，检查签名并准备 `beam_shift.ShiftTable` 所需的一条同帧边。未交付时记录无效，原边及权重仍在。实际拼接须按完整边序，按轨与发射帧共享平移，比较两种方法时必须用同一个位移。

```python
from io import BytesIO
import numpy as np
from contract import sha

def edge_table(out, r, edge, radius):
    station = r["binding"]["position"]
    data = (Path(out)/station["key"]/"pressure.npz").read_bytes()
    if sha(data) != r["files"]["pressure.npz"]["sha256"]:
        raise ValueError("changed pressure file")
    keys = station["point_keys"]
    i, j = (keys.index(edge[k]) for k in ("key_a", "key_b"))
    a, b = (r["spots"][k]["pressure"][str(radius)] for k in (i, j))
    u, v = a["slice"]
    with np.load(BytesIO(data), allow_pickle=False) as t:
        if t["key"].tolist() != keys or t["axis_m"].tolist() != r["binding"]["pressure_axis_m"]:
            raise ValueError("wrong table layout")
        z = t["disc_m"][:, :, u:v, u:v]
        pred = z[j]-z[i]
    valid = np.full(6, a["box_full"] and b["box_full"], bool)
    err = np.full(6, np.inf)
    if valid.all():
        err = sum(np.asarray(x[k]) for x in (a, b)
                  for k in ("interpolation_m", "numerical_m"))
    return pred, valid, err
```

表值采用西北至东南三角剖分，先差分和插值再取绝对误差。表误差承接 [beam_shift](../../04_月球数据/beam_shift/API.md) 的 P1 梯度余量上界。对单斑 K 和步长 δ=0.75 m，插值项为 K × min(δ/√2, δ²/(π×2.5))。数值项为 10⁻⁹ × (1 + 局部绝对高程最大值)。这只限指定网格、位移与均匀盘模型，不涵盖其他仪器误差。两档一律分别列示原权重支持和失效，不能根据结果选择压力半径或重权。

[首个合成站回执](development_receipt.json)仅作格式示例，角色为 development，作业字段以指定合成输入摘要代替。它没有进入真实预测包，也不对应任何正式人工测试。
