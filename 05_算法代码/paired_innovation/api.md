# E014 接口与复核

把同树 05_算法代码 加入 Python 导入路径。生产 [refine](./__init__.py) 只用 NumPy 和 SciPy，不加载生成器、PyTorch 或项目数据。以下按 4b7d6e0 的 double_right/solver.py 中 optimize(a) 成功返回的字典映射。调用者事先约束进程为单线程，模块不改进程设置。

```python
from paired_innovation import refine

def additional_maps(maps):
    return refine(maps["images"], maps["plane"], maps["stereo"],
                  maps["prior"], maps["gs"], maps["inverse"],
                  maps["slopes"], gsd_m=1.5)
```

* images 为 [2,H,W]，已对同一基准平面正射。其余高程为 [H,W] 径向整高，m。斜率 [2,2] 或 [2,H,W,2]，每增加 1 m 高程在各景按列、行偏移的像面米数。像素中心索引为整数。正投影用 (列,行)+slopes×(prior−plane)/gsd_m，勿重复减平面或给结果再加平面。输入可以有 NaN，不支持无穷值或掩码数组。要求网格两边至少 12 点。
* 返回 p_gs、p_inverse、traditional，均为 float64 绝对高程。p_gs 和 p_inverse 始终在各自候选与 prior 的逐点线段上，缺候选值回退。traditional 对初始立体残差作稳健局部平面回归，不读光度提议，缺乏邻域支撑时回退 prior。三者保留 prior 的 NaN。生产代码不接收任何评价掩膜。单景影像孔边只限制光度路径。传统对照仍能利用可用高程。
* diagnostics.p_direct（字典键）为 prior 加影像证据并限制到 stereo±2.5 m 的对照。limit_m 为有符号的共同截步上限。support 是含完整采样和局部方向检查的可用格。eligible 还需局部质量与非零基线。plane_support 仅对应传统平面。gain_01 和 gain_10 是从一折估步、在另一折扣不确定性后得到的灰度平方收益代理。split=x 为原图列交错，split=y 为行交错。gs_step_m、inverse_step_m 是各自实际步长。诊断仅供检查，不能用于改变评分分母。
* 运行条件来自一次冻结的立体与三种更新。支持同一先验地形和两幅原图，无独立第三景。重用 prior 和冻结候选仍可能造成选择偏差。相机和增益剥离只适合小位移与低维扰动。不能把两折当成未参与拟合的独立观测。

## 复算命令

在该工作树顶层用 PowerShell 7 执行。开发脚本从同树已有 [前向](../relief_update/relief_update.py) 与 [反向](../relief_inverse/relief_inverse.py) 函数生成冻结候选。与 4b7d6e0 对这两个文件及 relief_adaptive/adaptive.py 作 git diff 均无变化。只读 CSV 可单跑 summarize.py。完整复算会核对字节摘要，保留第一次计时。不同硬件或库版本可能产生不同的浮点位模式。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$dir = '05_算法代码/paired_innovation'
& $conda run -n py312 python -B "$dir/test_innovation.py" -v
if ($LASTEXITCODE) { throw 'tests failed' }
foreach ($task in 'predict','score') {
    & $conda run -n py312 --no-capture-output python -B "$dir/study.py" $task
    if ($LASTEXITCODE) { throw "$task failed" }
}
& $conda run -n py312 python -B "$dir/summarize.py"
```

开发复核环境为 Python 3.12.13、NumPy 1.26.4、SciPy 1.17.1、PyTorch 2.2.2 CPU。上述线程环境变量作用于本次 PowerShell 进程及子进程。正式数据和评分均不属于本目录。
