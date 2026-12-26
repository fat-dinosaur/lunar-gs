# E020 EIMMARTA 双右求解接口

在同一个整合树的绝对原生路径上导入 `04_月球数据` 和 `05_算法代码` 下的包。使用 py312 单进程、单线程 CPU。模块名为 `eimmart_pair`。产品顺序和相机身份换区，调用签名、数组和算法沿用 [E014 接口](../jackson_pair/INTERFACE.md)。下列调用由总控在正式冻结后管理。

```python
import eimmart_pair as model
from eimmart_pair import diagnostics

assert model.PIDS == ("M1098408548RC", "M1098422839RC")
assert model.METHODS == ("plane", "stereo", "prior", "gs", "inverse", "joint",
                         "traditional", "p_direct", "p_gs", "p_inverse")
strips = (model.Strip(data0, top0), model.Strip(data1, top1))
with model.rt.pair() as cams:
    result, maps = model.solve_pair(cams, lon, lat, strips)
    annotated = model.independent_route(cams, lon, lat, strips, result, bounds=windows_64_m)
    if result["status"] == "ok":
        views = model.build_views(cams, lon, lat, strips)
        checks = diagnostics.check_projection(views)
        motion6 = diagnostics.motion_errors(views, maps, six_only=True)
        motion10 = diagnostics.motion_errors(views, maps)
        inside = model.orientation(maps["p_direct"], maps["plane"], maps["slopes"], step=1.5)
```

- 调用方持有 #12 的 `eimmart_orbit.runtime.pair()` 主解上下文，无参、无跨区共享或备用解。正式绑定须带 `target.py` 和 `camera_sources.json`。不具备源码或身份时拒绝运行。人工相机经 `eimmart_pair.solver.Solver(runtime, identity)` 单独注入，正式入口没有人工回退。
- `lon,lat` 为东经、北纬度数。两景按所列次序传入未翻转原生行条，浮点 I/F，缺测 NaN，`top` 为从零计的原生首行。第二景行差为实测减名义。身份、解码、行窗和输入顺序由调用方负责，数组值本身不能证明来源。
- `solve_pair` 返回 `(result,maps)`。沿用原 ±11000 m 全域搜索、竞争峰、两层细化和固定支撑。失败保留状态与已获记录，空 maps，接口错误抛出。成功时 `result["counts"]["common"]` 为十法交集数，六法用 `maps["common6"].sum()`。沿用 `ROOT, N, SPACING, SIX, UPDATES, core, native_strips, build_views, orientation`。
- `maps` 含十个同名高程数组、`raw,peak,gap,residual_init_m,plane_offset_es,images,slopes`、四个原更新各自的 `_valid,_usable,_coverage`、除平面外九个 `_inside` 及 `fixed,common6,common`。径向高程基准 1737400 m，129×129，中心 [64,64]，格距 1.5 m，列东行南。先固定原六法交集，再仅与四个附加方法的有限和定向支持求交。固定顺序调用原 `paired_innovation.refine`。
- 旁证仅经调用方显式发起。`sparse_witness(cams,lon,lat,strips,bounds,chosen=None)` 只用传入的稳定 64 px 高度区间列表（m）。`independent_route` 返回附 `sparse` 的结果副本，省略 bounds 等于空列表。不得反馈至求解、重试或补回失败。D5、共同盘、压力试验、贴片、支持核查、记账及评分均由外层负责。

## 打包约定

`sources.json`、`camera_sources.json` 沿用 `commit,sha256_lf` 格式。前者除 E014 已登记的 19 个计算依赖外，另需同树 `05_算法代码/jackson_pair/` 的 `bindings.py,solver.py,sparse.py,diagnostics.py` 四份已发布源码。在新包自己的模块中绑定这四份源码，不需要导入旧包、旧相机或旧数据。白名单应逐项覆盖两个清单的所有相对路径、当前包的运行源码与本说明。仅自测的人工生成器与旧包对算不属于正式调用链。
