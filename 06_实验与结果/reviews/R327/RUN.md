# R327　输入约定、运行与检查

[结论](README.md) · [数学证明](BOUND.md) · [首次登记](PLAN.md)

只用 Python 3.12 标准库，无随机数，无图像、扫描文件与其他数据依赖。所有例子为自造的有限向量或分布。下面的检查从仓库根目录执行。`$env:CONDA_EXE` 指向本机现有的 conda 程序，未设置时用该程序的完整路径。

```powershell
$dir = '06_实验与结果/reviews/R327'
$py = $env:CONDA_EXE
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
foreach ($name in 'check.py','check_modes.py','moments/check.py','twins/verify.py') {
    & $py run --no-capture-output -n py312 python -B -I -S "$dir/$name"
    if ($LASTEXITCODE -ne 0) { throw $name }
}
```

## 两个最小调用

将本目录加入导入路径。可直接从父目录按包导入 `R327.joint`、`R327.modes`。行由 `(i, j, raw_minus_scan, post_minus_scan, weight)` 组成，残差都是在 $i\to j$ 的高差上“估计减扫描”。若 $D x=x_j-x_i$，则两列为 $D(R-S),D(P-S)$。端点从 0 编号。统一单位，允许整数、`Fraction` 或十进制字符串，拒绝普通浮点。传正权，由程序按全表之和归一。显式剔除缺测，保留原图的端点身份。所有范围均为**精修减原始**。

```python
from fractions import Fraction as F
from joint import mse, mae, grid, mae_crossing
from modes import calibrated

rows = [(0, 1, -3, 5, 1), (1, 2, -3, 5, 1)]
box = [(-F(3, 4), F(3, 4))] * 3
assert [z.value for z in mse(rows, box)] == [4, 28]
assert [z.value for z in mae(rows, box)] == [F(1, 2), F(7, 2)]
assert grid(rows, box, F(1, 4)).outer_min == F(1, 2)
assert mae_crossing(rows, 3).tie_radius == 1

# 真值减扫描 h = z * (-2, 4, -2)，一维标定，|z| <= 1。
# 每边各两灯。扫描高差分别为 +60、-60。
r = [(0, 1, 42, 1, 1), (1, 2, 18, 49, 1),
     (0, 1, -18, -49, 1), (1, 2, -42, -1, 1)]
m = calibrated(r, (-20, 40, -20), [(-2, 4, -2)])
assert m.mae[1].value == 0
assert m.update_max.value < 0 and m.cost_min.value == 0
```

- [`joint.py`](joint.py) 的 `mse(rows,box,modes=())` 接受端点独立闭盒和可选共用误差方向，每一方向乘一个独立可取 $[-1,1]$ 的系数后加到盒上。`mae(rows,box)` 只接受端点盒。两者返回最小及最大值，各含 `value` 与整个端点见证 `h`。后者枚举树基，只适合小图。
- `mae_crossing(rows,n)` 对全部 $n$ 点使用同一半宽。`start` 是扫描增量，`tie_radius,tie` 为最早打平预算与见证，`strict_inf,opposite` 为反号下确界与某个严格反号见证。实际见证所需预算取 `max(map(abs, opposite.h))`。原决策为平或没有严格反号时后两项为空。
- `grid(rows,box,step,order=None,limit=1_000_000)` 按给定端点置换或自然序消元，盒宽均须为正步长的整数倍，允许宽零。`low,high` 是带见证的格点端，`outer_min,outer_max` 是连续域外包。两边分别相等则已有连续极值。局部状态数超过上限报错，该参数不是全程内存上限。
- [`modes.py`](modes.py) 的 `calibrated(rows,scan,modes=(),center=None,restrictions=())` 还需扫描**各点值**。`center` 是 $h$ 的已知中心，默认零。`modes` 逐列给定 $V$，令 $h=h_0+Vz$。每项 `(c,r)` 表示 $c^\top z\le r$，额外施加于 $|z_i|\le 1$。空集报错。可将小图端点盒写成中心加对角模式。两个损失各返回最小和最大，另有 `update_max,cost_min,post_min,headroom_min` 四个[真实方向判据](BOUND.md)。各自见证可能不同。不自动估计标定参数，不按给定真值寻找有利偏移。

## 已运行的复核

首次登记 `5e48fd21`，两条独立核查预案 `d0f19134`，反例与矩证明 `4bc6521a`，确定性接口与测试 `96f73454`。三条路线先独立固定问题，随后对照。所有断言均保留，未启用优化关断断言。

| 检查 | 构造和相互独立的核验 | 结果 |
|---|---|---|
| [`check.py`](check.py) | 3 点、两条等权记录，折点在 $-1,0,1$。3 种边布置乘 $3^4$。直接枚举预算与端点赋值 | 243 组。144 组起点非平，各 4,913 个端点向量，首次平局与严格下确界全符 |
| 同上 | 125 个有环、并行及反向记录系统，盒含固定点。半格直接穷举对树法、平方公式和不同次序的消元。再用粗格核外包 | 共 4,875 个细格赋值。分数逐项相等，粗格包住真端点 |
| 同上 | 原点错开的五点盒、对角边、孤点，非对齐折点 | 实际上端 $121/84$，外包上端 $94/63$，保留非紧例 |
| 同上 | 两次反向三点格点饱和例，另加一条记录 | 上下端可各漏半格。增补例格上最大 $-1/5$，连续最大 $+1/5$ |
| 同上 | 1,025 点同向路径，三状态动态规划与端点望远镜求和 | MAE 端点 $511/256,513/256$，内外相等 |
| [`check_modes.py`](check_modes.py) | 五列逐边构造。独立盒与模式法交叉，去趋势后的一维模式与三维加等式约束交叉 | 8 个预算含 4 个损失临界值。另有 50 个凸二次最小值通过全顶点切面验证 |
| [`twins/verify.py`](twins/verify.py) | 2、3、9 点、23 个分数探针、两世界各 128 个噪声组合 | 完整观测相等，单次指定包各占 $1/128$，两个非空曲率层均可反号 |
| [`moments/check.py`](moments/check.py) | 3 个已知方差世界各 64 行，2 个未知方差世界各 32 行，分组 128 行，独立误差 MAE 两世界各 192 行 | 扫描增量同零、真实 MSE 可取 $+1,-1,0$。分层和 MAE 的严格反号均复现 |

**第一个穷举的分辨率。** 对这 144 组，统一预算扫描只需到 1。树射线截距为整数，斜率为正负 1，划段点均在半格。每段未除以 2 的损失和斜率为 0、$\pm4$ 或 $\pm8$，截距为整数。因此候选首次平局和严格反号下确界都是八分之一的整数倍。每个八分之一格预算上，连续极值有同样在八分之一格上的顶点见证。所有更大预算均保留已经可行的严格反号例，下确界处本身只能打平。因此首个严格反号格点预算减去 $1/8$ 正好是严格下确界。穷举 $17^3$ 个整数刻度三元组，按所需预算排序或取最小值即可，不需要在对照程序中枚举树。其他权重或图规模不能直接沿用这个格距。

首次程序检查中，格点消息把正在消元的点也留在剩余作用域，回指不能复现目标。已去掉该点并加断言。两点平滑例也按实际邻接度更正了衰减系数，见反例说明。复核涵盖小实例和定理的边界，没有运行实际数据、计时竞赛或大幅面网格。
