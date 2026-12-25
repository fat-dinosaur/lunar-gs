# JACKSONPK01 双右求解接口锁定

对接包名为 `jackson_pair`，路径为 `05_算法代码/jackson_pair`。调用方在同一份已合入源码的工作树根运行，将该树的 `04_月球数据`、`05_算法代码` 放在 Python 模块搜索路径上，使用 py312，单进程单 CPU 线程。库不切换工作目录，不修改模块搜索路径。总控负责孤立作业、输入身份与解码、压力变体、共同盘、评分和失败记账。本包不接触站表、真值或缓存。

```python
import jackson_pair as jp
from jackson_pair import diagnostics

assert jp.PIDS == ("M1112885551RC", "M1112899753RC")
assert jp.METHODS == ("plane", "stereo", "prior", "gs", "inverse", "joint",
                      "traditional", "p_direct", "p_gs", "p_inverse")
strips = (jp.Strip(data0, top0), jp.Strip(data1, top1))
with jp.rt.pair() as cams:
    result, maps = jp.solve_pair(cams, lon, lat, strips)
    # 以下旁证和几何核查可独立选用，均由调用方发起。
    annotated = jp.independent_route(cams, lon, lat, strips, result, bounds=windows_64_m)
    if result["status"] == "ok":
        views = jp.build_views(cams, lon, lat, strips)
        check = diagnostics.check_projection(views)
        errors = diagnostics.motion_errors(views, maps)
        keep = jp.orientation(maps["p_direct"], maps["plane"], maps["slopes"], step=1.5)
```

## 相机、参数与拒判

- `jp.rt` 延迟绑定 #12 的 `next_orbit.runtime`。求解只约定无参 `rt.pair()`，选主解（GRAIL、PDS3、v02），不传旧 `shared`，不使用其他解救回失败。待 #12 提交后按其源码和内核清单校验，当前对接不依赖其可选参数名。调用方持有上下文并负责串行使用、退出清池，不允许嵌套切池。相机核验失败直接报错，严禁改用旧区相机。压力与敏感性由总控另行记账。
- `lon,lat` 为东经、北纬度数。输入按上述 PID 固定顺序，各为原方向浮点 I/F 数组 `[400,5064]`，无效值用 NaN，`top` 是从零计的原始首行整数，范围 0 至 51824，`left=0`。科学列为 `[24,5024)`。数组无身份字段，调用方必须确认来源、窗口、朝向和配对，求解器不能靠形状识别暗中翻转。第二景行差正号为实测行减名义行。
- `solve_pair(cams,lon,lat,strips)` 返回 `(result, maps)`。搜索或可识别的几何失败保留 E008 的 `status` 和已取得的记录，`maps={}`。违反接口、错身份、未知异常抛错，由调用方保留失败和分母。禁止更改行号、裁切、填补、换峰或重试选优。
- `result` 沿用 E008 结构。搜索有 `status, modes, chosen`，进入竞争检查后有 `raw_challengers, refined_challengers, distinct_challengers, competitor_gap`。成功的 `chosen` 含 `height_m,bias_px,score`。成功的 `counts` 保留 `stereo,fixed,common,prior,gs,inverse,joint` 及旧六法中除平面外五个 `<name>_inside` 计数，`common` 对应返回的十法掩膜。旧交集数量用 `int(maps["common6"].sum())`。状态成功仍需外部检查盘支持，不代表盘可用。

## maps 清单与方向

| 键 | 尺寸与含义 |
|---|---|
| `METHODS` 十个同名键 | 各为 [129,129] 径向高程，单位 m，参考半径 1737400 m。列向东，行向南，中心 [64,64]，格距 1.5 m |
| `raw, peak, gap, residual_init_m` | 各 [129,129]，原始高程、峰值、竞争间隔、相对平面初值。保留缺测 |
| `plane_offset_es` | [3]，相对所选全局高度的截距、东坡度、南坡度 |
| `images, slopes` | [2,129,129] 平面正射影像、[2,129,129,2] 每增高 1 m 的东南位移，单位 m/m |
| `<name>_valid, <name>_usable, <name>_coverage` | 仅 `prior,gs,inverse,joint` 各有此三项，各 [129,129]。前两项布尔，末项为两景最小覆盖权 |
| `<name>_inside` | 除 `plane` 外九法各一项 [129,129] 布尔。定向检查入口为 `jackson_pair.orientation(height,plane,slopes,step=1.5)`，同 `jackson_pair.core.orientation` 的原 E008 定义。排除图外位置和局部反转，不保证无遮挡 |
| `fixed, common6, common` | 各 [129,129] 布尔。依次为原初值有效支持、完整旧交集、十法交集 |

旧六法及其交集先固定。随后只调用一次 `342b279` 的 `paired_innovation.refine(images,plane,stereo,prior,gs,inverse,slopes,gsd_m=1.5)`。其中 `p_direct` 取 `diagnostics["p_direct"]`。十法交集从 `common6.copy()` 开始，仅与四个新增高度的有限性和对应 `_inside` 求交。禁止把新增方法的接纳率、光度置信度或评价区域用于改变共同支持。十法比较使用 `common`，旧六法独立复核可用 `common6` 配合 `diagnostics.motion_errors(views,maps,six_only=True)`。

## 旁证责任

`jp.sparse_witness(cams,lon,lat,strips,bounds,chosen=None)` 返回独立稀疏字典。由调用方显式传入该站已批准的稳定 64 px 高度区间列表（m），绝不从旧站表推取。无区间传 `[]`。包装函数 `jp.independent_route(cams,lon,lat,strips,result,bounds=None)` 返回带 `sparse` 字段的结果副本，省略区间等价于空集。仅在双方成功时比较，差值超过 30 m 或 1.5 行报 `conflict`，否则 `consistent`，任一失败则 `unavailable`。求解器不自动运行旁证，旁证不能进入搜索、门控、复活、共同盘或重拟合。
