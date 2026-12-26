# E008 双右推扫的稀疏交会旁证

**可按位置给出一个绝对径向高程和一个次景行差，支撑不足则拒判。** 唯一获准的人工开发例返回 −1826.050 m 和 +5.37366 px，减去开发真值分别为 −0.80035 m 和 −0.00134 px。这里只验证离线接口、几何符号与人工样例。没有运行真实影像、测高数据、其他场景或读取封存参数。

[推理接口](lunokhod_sparse.py) · [参数登记](plan.json) · [冻结预测](prediction.json) · [开发核验](audit.json) · [控制测试](test_sparse.py)

## 总控调用

从整合仓根目录启动单线程 Python 进程。若已打开 E008 相机，直接复用 `cams`，不要嵌套打开 SPICE 池。以下示例中 `lon, lat, images, line0, bounds` 由调用方按当前获准位置提供。推理函数没有影像或真值路径参数。

```python
import sys
sys.path.insert(0, "04_月球数据")
from lunokhod_sparse import PIDS, Strip, coarse, single_cpu
from lunokhod_orbit import runtime as rt

strips = tuple(Strip(data, int(top)) for data, top in zip(images, line0))
with single_cpu(), rt.pair(solution="grail", timing="pds3", bus="v02") as cams:
    out = coarse(cams, lon, lat, strips, bounds)
    if out["status"] == "ok":
        print(out["height_m"], out["row_bias_px"], out["support"])
    else:
        print(out["status"], out["diagnostics"])
```

- `lon, lat` 为月心东经、北纬，单位度。两景按 `PIDS` 固定为 M1113965174RC、M1113986482RC。条带对象兼容 `wide_stereo.Strip` 的 `data, top, left` 字段。`data` 是未翻转、未正射的二维浮点 I/F，无效值放 NaN。`top, left` 是原始 CDR 零基首行、首列，全宽首列为 0。科学列为 [24,5024)。不可交换景序。裁块过窄时可能欠缺横向支撑。
- `bounds` 使用当前点的许可高度区间，单位 m，可传 `(lo, hi)` 或多个有序不相交区间。CSV 字段要先用 `json.loads` 解码。不得填平区间空隙或借用邻站边界。几何域为 [−11000,11000] m，空区间列表直接拒判，逆序、重叠、非有限值等非法输入报错。边界来自几何可见性，不提供地面高程先验。
- `height_m` 为 MOON_ME_DE421 月固位置模长减 1,737,400 m。固定首景，**次景观测行 = 次景名义投影行 + row_bias_px**。求射线时从次景观测行减去此值。`strip_xy` 为两景条带内部零基列行，已含偏差。`support` 为选中半径的估计依据，`diagnostics` 含匹配数、射线间距、半幅行差之差及多尺度检查。
- 仅 `status == "ok"` 可用。拒判时 `height_m` 和 `row_bias_px` 均为 `None`，不从诊断字段恢复高度。几何边界按 0.1 m 细化精度留保护带，距任一所在区间端点 ≤0.1 m 返回 `height_boundary`，区间外或空隙返回 `height_outside_bounds`。既不截断高度，也不把窗口当成各邻点的先验。最终反投影需两幅图均可见且双线性四邻有效。

## 推理方法

沿用 [wide_transfer](../wide_transfer/wide_coarse.py) 的稀疏流程及 [wide_ties](../wide_ties/wide_match.py) 的双向 SIFT。保留原图匹配，并以参考球面局部雅可比修正次景相对比例、方向后再匹配一轮。两批点转回原生坐标，按置信排序，任一景 5 px 内去重。未调用主线扫高、相关峰或其他解。

1. 按点的原生列行与条带起点求推扫射线。以光心差在视线公法线上的投影求有符号间距，通过两次线性化估计相对行差。要求至少 16 对、每景横跨至少 350 px 和三个 160 px 列区间。行差限 ±32 px，左右半幅估计差不超过 2 px。等效行残差绝对值 ≤1.5 px 的点至少占 60%，同时检查正深度及交会角。
2. 取最近点中点，按查询经纬度的东、北局部切平面组织邻域，拟合径向高程。依次检查 80、140、220、340、500 m，至少 8 点、3 个象限、最近距离 ≤160 m 且查询点位于凸包内。取首个空间支撑合格的半径，质量不合格时不靠扩大半径补救。
3. 检查残差 NMAD、绝对残差分位数和双层间隙。两个残差群各至少占 20% 且各有 2 点，间隙超过 20 m 时拒判。坡度过大、局部行残差中位数绝对值 >0.75 px、与下一有支撑且合格半径的中心差 >25 m 也拒判。统一沿视差方向错配、两景共同姿轨偏差仍可能漏检。

## 锁定顺序与单例实测

基线 `7640d19`。先登记参数与依赖散列，再运行 [predict.py](predict.py)。仅打开 `local/worktrees/stereo_validation/local/lunokhod_sim/dev/1/image.npz`。由图内经纬度在主仓 `04_月球数据/lunokhod_orbit/station_windows.csv` 中唯一匹配 `stable_64=1` 的 `windows_64_m`。使用 E008 右相机代码、标签和内核。人工图是 2×400×5064，首行分别为 17575、17871。许可区间为 [−9654.358,4092.651] m，实际判定保留原始精度。

- 方案 SHA-256 为 `b3d6d4bd8cce43873b9ca686ac86fb16e151004fc2ad1dda2e7e8d2366900bf9`。
- 推理独占新建 `prediction.json` 并暂存方案、预测及源码，预测 SHA-256 为 `9be631e7034c26f9b9f3805d79905908ded95c09dc3d898e18ae18a0fbd8bff6`。此后才核对同一开发例的 `truth.npz`。未按核验结果改参数。

|指标|独立估计|人工真值|估计减真值|预定绝对误差上限|
|---|---:|---:|---:|---:|
|径向高程 m|−1826.05035|−1825.25000|−0.80035|20|
|次景行差 px|+5.37366|+5.37500|−0.00134|1|

原图、方向比例调整后的匹配各 1144、1234 对，去重后 1635 对均通过几何检查。交会角中位数 39.39°。同批点射线间距中位数从 6.872 m 降至 0.066 m，左右半幅行差估计相差 0.0033 px。这些量反映内部闭合。80 m 半径内恰有 8 点，覆盖四象限，最近 20.8 m，P90−P10 高差 3.99 m，平面残差 NMAD 0.586 m。与 140 m 估计差 0.255 m。单例处在最小支持数上，不能把残差当成绝对高程误差界。

[核验脚本](audit.py) 使用 129×129、格距 1.5 m 的人工高度场中心 [64,64] 和 `row_bias_px`。中心或行差真值缺失时保留计划分母，标记未计分，不插值，不取邻格，不记零误差。非中心缺测只影响有效格点数。真值文件散列改变时停止，不能以替换文件复核。实测为预定 1 处、可评 1 处、通过 1 处。

## 复算

PowerShell 7 在 04 工作树根目录执行，整合仓中将 `$shared` 设为 `'.'`。需已有同版相机和人工开发例。下列命令默认核对已存文件。首次建档才使用 `predict.py --freeze` 和 `audit.py --write`。

```powershell
$d = '04_月球数据/lunokhod_sparse'
$shared = '../../..'
conda run -n py312 python -B "$d/predict.py" --shared $shared
conda run -n py312 python -B "$d/audit.py" --shared $shared
conda run -n py312 python -B "$d/test_sparse.py" --shared $shared -v
```

单线程 CPU，首次推理 8.217 s，复算 7.459 s，不含内核加载和读图。预测、评分逐字节一致，按包导入调用也得到相同结果。六项测试通过，覆盖多区间、端点、缺测、无效像素、常量拒判、双层高度及带裁块偏移的正负行差。注入测试只替换图像匹配环节，实际推扫相机对人工点恢复 −24、0、+24 px 的误差均小于 0.001 px，中心高度误差均小于 0.005 m。

实际应用时先分别锁定两条路径的结果，再核对坐标、行差符号和分歧。无支撑时保留拒判。两解共享相机和观测，接近也不能独立证明地形精度。真实处理留给主会话。
