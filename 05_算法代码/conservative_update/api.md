# 调用与复核

将同树的 05_算法代码 放在 Python 模块路径。下例从该目录中导入，仅使用 CPU。已有更新结果时略过第一次 refine。门控单独只依赖 NumPy 和 SciPy。

```python
from relief_update import refine
from conservative_update import conservative_update, feasible, restrict

candidate = refine(images, initial, slopes, gsd_m=2., device="cpu")["residual_m"]
answer = conservative_update(images, initial, candidate, slopes, gsd_m=2., psf_px=.60)
height = answer["residual_m"]

# 或先计算与提议无关的区间，再对不同候选重复使用。
interval = feasible(images, initial, slopes, gsd_m=2., psf_px=.60)
answer = restrict(interval, candidate)
```

* images 为 [2,H,W] 同亮度基准下的灰度图。initial、candidate 为 [H,W] 相对于同一基准面的高程，单位 m。第三个参数传更新后的完整高程，不传 delta。NumPy 数组或可转 NumPy 的 CPU 张量均可。slopes 只支持 [2,2] 局部常量，按两景分别给出每 +1 m 对应的向东、向南像面位移，单位 m/m。投影为 (列,行)+slopes[i]×高程/gsd_m。没有全图或逐像素相机外推。门控需 H、W 至少为 5，原拟合器另要求 8 至 256 正方形。
* psf_px 是两景相同的高斯标准差，默认 0.60 px，支持 0 至 4。gsd_m 为正，斜率每分量除以格距不超过 8 px/m。除缺测 NaN 外要求影像和初值有限。仅在共用亮度、亚像素配准和 ±6 m 初差假设可信时解释区间。原拟合器内部仿射只影响候选，门控不从拟合后图像重新估辐射。该研究没有验证新曝光变换。
* 输出均为 NumPy。residual_m 和 delta_m 以 m 表示结果与改变量，单点限 ±2.5 m。accepted 为原步全收，shrunk 为同向缩小，kept 为保留初值。初值缺测处保留 NaN，步长为零。候选不有限也不走。lower_m、upper_m 为相对初值的区间端点，不可用为 NaN。veto 含地面折叠、地面缺测与边界警报。support 要求无警报、具非零基线、全搜索都具探测支持。空可行集即使有支持也回退。sigma 为双景高通代理。区间与返回字典共享只读用途的数组，调用方勿原地修改。
* 不将每次筛选出的点单独当评价分母。不能把频繁拒更解释为成功恢复陡坎。若已知曝光或配准有系统偏差，建议先保留初值，独立约束参数后另做新合成验证。

## 本地复核

已在 97×97 解析线性亮度场、双分量斜率下核对公开接口。CPU PyTorch 张量直接调用和 NumPy 分两步调用的 residual_m 逐格相同，内区接受了真改正 1.25 m 范围内的 1 m 提议。

在该工作树顶层用 PowerShell 7 运行。下列环境变量只在本次 PowerShell 进程及子进程有效。使用与 [冻结记录](freeze.md) 相同的版本。study.py 会拒绝用不同内容覆盖既有表，重新预测时保留首次计时。score 对整个分组重算并核对预测摘要，吻合后才能访问评分函数。字节摘要不保证跨版本一致。只查看现有统计可只运行 summarize.py。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$dir = '05_算法代码/conservative_update'
& $conda run -n py312 python -B "$dir/test_gate.py" -v
if ($LASTEXITCODE) { throw 'tests failed' }
foreach ($split in 'dev','new') {
    foreach ($task in 'predict','score') {
        & $conda run -n py312 python -B "$dir/study.py" $task $split
        if ($LASTEXITCODE) { throw "$task $split failed" }
    }
    & $conda run -n py312 python -B "$dir/summarize.py" $split
    if ($LASTEXITCODE) { throw 'summary failed' }
}
& $conda run -n py312 python -B "$dir/study.py" speed
```

依赖相对路径为 [原前向实现](../relief_update/relief_update.py)、[反向实现](../relief_inverse/relief_inverse.py)、[斜向生成器](../oblique_control/synthetic.py)、[横向生成器](../anisotropic_control/surface.py)。没有导入其它实验协议。预测摘要提交仅存摘要，不存合成图像或整幅预测。独立复核需要重跑生成和拟合。
