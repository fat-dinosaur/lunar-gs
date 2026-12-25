# Apollo 11 双景小块接口与冻结约定 v1

本专题只新增 tiles。只读依赖为 [orbit](../orbit/pushbroom.py)、[相机导数](../../01_基础知识/affine_a11/build.py)、[CDR 格式](../imagery/nac.py)、[整正](../../05_算法代码/src/lunargs/rectify.py)、[E002 参数](../../06_实验与结果/protocols/E002.json) 和 [分区协议](../../06_实验与结果/protocols/A11_holdout.json)。只读取本地公开内核、选定影像的标签及通过屏蔽检查的原始像素窗口。外部缓存不在提交范围。

## 调用契约

从仓库根运行，依赖路径见 README。输入为东经、月心北纬（度）、事先指定的零面月心半径（米）。以同一半径和有序两景打开一次即可批处理多个不同中心。下例只处理已冻结的开发网格。

```python
import csv
import sys
from pathlib import Path
folder = Path("04_月球数据/tiles")
sys.path.insert(0, str(folder))
from a11_tiles import open_tiles, TileRejected

with (folder / "centres.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
local = Path("../../")  # 专题 12 工作树。合并后由调用方传 Path("local")
with open_tiles(local, pids=("M150361817RC", "M150368601RC"),
                radius_m=float(rows[0]["radius_m"]), context_m=0) as reader:
    for row in rows:
        try:
            pair, images, model, diag = reader.read(float(row["lon_deg"]), float(row["lat_deg"]))
        except TileRejected as exc:
            print(row["id"], exc.code, exc.details)
            continue
        print(row["id"], images.shape, diag["radius_m"], diag["validation_radius_m"])
```

- `open_tiles(local, *, pids, radius_m, context_m=0)` 只允许两条不同轨道的已登记 CDR。按输入次序返回。零面、相机顺序在一次批次中固定。进程独占 SPICE 池。配置、依赖或输入身份错误终止批次。几何、覆盖、像素或分区不合格拒绝整个小块，保留原因，正式实验须保留全部中心和失败分母。
- `reader.read(lon_deg, lat_deg)` 四元组沿用 E002 的接口顺序。第一项为 `rectify.Pair`，`b[2,2]` 是全幅零基 CDR 列行坐标，`A[2,2,3]` 对东、南、上求导（px/m）。第二项为 `float32[2,64,64]`，轴为景、行、列，0.6 m/格。各景分别按 2/98 百分位映射到 0.1/0.9 后截到 [0,1]。第三项含 `origin_m`、`axes`（列为东、南、径向上）、`pids`、`radius_m`。第四项含整正参数、验证范围、误差极值及各景读窗与散列。此接口不读取任何高程产品。
- 整正网格点 `(col,row,h)` 对应 `xyz=((col-31.5)*0.6,(row-31.5)*0.6,h)`，其中第二轴含剪切。东南上坐标为 `pair.ground(xyz)`，月固米制坐标为 `origin_m + axes @ esu`。反向用 `pair.local((moon-origin_m) @ axes)`。原图预测用 `pair.native(pair.uv(xyz,i,64,0.6),i,64,0.6)`，横向范围和 ±12 m 均须受检。固定经纬度到预测面可沿用 `rectify.surface_radius`，E002 评估边距为 12 格。月心半径减 1737400 m 才是相对参考球高程。

## 预先固定的几何核验

[配置](plan.json) 与 [25 个中心](centres.csv) 在投影和读图前锁定。[生成程序](freeze.py) 只将 LRRR 切平面 64 m 间距的 5×5 格点按月心方向归一至同一 LRRR 半径。每地块取该处切平面为局部零面。不用目标值调整中心、高度、相机或筛选点。只测 2011 RC 和 GRAIL 加共享内核，无随机抽样。

1. 首先要求半径 128 m 加额外上下文的保守范围完全落在开发区，接触更高优先级区域即拒绝。另在读像素前核对两景实际插值窗（含 18 px 外延）在高度范围内的地面覆盖。其他分区均关闭。
2. 取 `Pair.check` 地面棱柱及两景整正图四角在 ±12 m 处射线的最大水平半径，向上取整到米为验证半径。验证集为轴线和四圈（半径 1/4、1/2、3/4、1，各 16 个等间隔方位，从东向南起算），高度 −12、−6、0、6、12 m。另加地面棱柱八角及两景图角射线在 ±12 m 的 16 个交点。全体点均须处在两景科学成像范围内。
3. 用精确投影和仿射预测比较二维欧氏差。用精确像点做双景等权仿射最小二乘，检查上分量误差。另将仿射像点送回两台推扫相机，以两条视线最近点中点独立交会，检查上分量误差及光线间距。上述最大值分别乘 1.25 后不得超过 0.1 px、0.1 m、0.1 m、0.1 m。任一超限直接拒绝，不调参重试。
4. 精确投影生成的像点另做双射线交会及回投，两射线间距、三维闭合误差、重投影误差分别限 0.001 m、0.001 m、0.001 px。每景还取整正图首、中、末列行组合映回并四舍五入到原图像元中心，射线与 −12、0、12 m 切面相交，回投限 0.001 px。所有约束只检验数值几何，不能据此声称观测配准正确或高程精度。
5. 每个预定中心都计入结果。覆盖指投影入幅、包含插值支撑且 I/F 有效。无地形遮挡、纹理匹配或真实同名点精度判定。禁用外部真值和地形拟合。
