# R383 · 输入边界和复核操作

[预案](PLAN.md) · [离线前测](PRECHECK.md) · [CPU 选择锁](cpu.json) · [训练前锁](ready.json) · [总锁](../../records/E077/predictions.json)

## 输入和运行

从项目根启动 PowerShell 7。`$CondaExe` 指向现有 conda 程序。参数 `$A30` 只指 T11 A_30 锁定训练包，`$E76` 为 R374 预测目录，`$R380` 为冻结无参考动作输出，`$Run` 为本次 E077 预测目录。运行时使用 E076 同版 py312 和已验证的本地 torch 2.5.1+cu124、OpenCV、DGR 模块。将 `$TorchOverlay` 与 `$DgrObjects` 分别设为既有库目录及含 diff_gaussian_rasterization 的既有父目录。CPU 审核不需要启动这套 GPU 后端。图像限 left、right、valid_left、valid_right、K 和 baseline_m。无任何参考输入。授权外禁止运行实物重建。

```powershell
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:NVIDIA_TF32_OVERRIDE='0'
$env:OMP_NUM_THREADS=$env:OMP_THREAD_LIMIT=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS=$env:VECLIB_MAXIMUM_THREADS='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=$TorchOverlay
$env:LUNAR_DGR=$DgrObjects
$env:CUDA_VISIBLE_DEVICES='-1'
$d='05_算法代码/ellipsoid_gs'
$t='06_实验与结果/reviews/R383'
function Invoke-ResearchPython {
    & $CondaExe run --no-capture-output -n py312 python -B -X utf8 @args
    if($LASTEXITCODE -ne 0){throw '保留现场并停止'}
}
Invoke-ResearchPython "$d/verify77.py"
Invoke-ResearchPython "$t/audit.py" --selftest
Invoke-ResearchPython "$d/verify77.py" $Run
Invoke-ResearchPython "$t/audit.py" $Run --ready
Invoke-ResearchPython "$t/audit.py" $Run
Invoke-ResearchPython "$t/pairs.py" $Run
```

- [verify77.py](../../../05_算法代码/ellipsoid_gs/verify77.py) 无参执行人工检查，临时目录仅在 R383 内，完成即删。带参数时只读锁定目录并核完整目录与总锁，复演 11 臂动作写回、投影、身份、双眼可见性、等价及顺序。CPU 复演不重建 CUDA 图。重新求解候选子集见下一节。
- [audit.py](audit.py) 未导入生成器，另从原生张量算物理量、核双眼通道与重读误差、字段合并、计划和时序。逐步核参数与二阶矩允许步幅，第 30 步按 Adam 终态的一二阶矩、偏差修正、裁限和单位四元数回算。使用 CPU 双精度算术及浮点容差。脚本仅读取所需字段，不替代总清单核对。时序和末态无法单独证明未曾伪造输出或初始动量为空。训练调用前另用 `pristine` 检查空 Adam、无梯度以及累计张量清零。
- [pairs.py](pairs.py) 只在最终锁后算同域预测差异。每组分别比较稳定到联合、keepA 到 keepB。`eyes` 依次为左、右，每眼按 `columns` 读共同有效、前独有、后独有、共同域轴深差 >0.1 mm 个数、平均及最大绝对差（mm）。有效定义遵照 R374，即有限正 Z 且有限 0<alpha≤1。`rows` 是原生 p、q、s、a、c 各自至少一项不同的核数，逐值差不等同于物理误差。

## 重新执行须使用新副本

已交付目录禁止再次调用生成命令，禁止在其中附加任何文件。另获授权后在独立项目副本中由 `c8622095` 的生成程序与 `9a6f434f` 的独立审计脚本启动，`$New` 指向全新目录。每步核实成功后才进入下一步。禁止将计时不同的新清单替换既有试验。以下为各进程参数，按行执行，非批量无人值守命令。

```powershell
Invoke-ResearchPython "$d/train77.py" cpu $A30 $E76 $R380 $New
# 在新副本中原字节保存并提交 R383/cpu.json，核对无越界或失败。
$env:CUDA_VISIBLE_DEVICES='0'
Invoke-ResearchPython "$d/train77.py" ready $A30 $New
# 单独核对初场与去重，再在新副本中原字节提交 R383/ready.json。
Invoke-ResearchPython "$t/audit.py" $New --ready
# 只有 training schedule 非空才训练。区组为左闭右开。
Invoke-ResearchPython "$d/train77.py" train $A30 $New 0 1
# 复核状态和空闲资源，满足条件再继续。
Invoke-ResearchPython "$d/train77.py" train $A30 $New 1 8
$env:CUDA_VISIBLE_DEVICES='-1'
Invoke-ResearchPython "$d/train77.py" seal $New
```

每次 GPU 启动前核设备空闲 ≥1332 MiB、普通空闲 ≥3 GiB。采用 E012 固定扩展，核模块指纹并禁用 TF32。E076 `train76.fit` 各次都创建新训练对象和原生起点副本，使用种子 62，原图两眼同权、每眼按有效位置平均平方差。Adam 的 p、q、s、a、c 学习率依次为 0.035、0.006、0.018、0.04、0.035，β=(0.9,0.999)，ε=10⁻¹⁰。无增删或拓扑变化。区组中若已落盘明确完成的 `clock.json`，会检验此前签名再跳过已完成项；半写、缺时钟或不一致的目录禁止覆盖，留存并报告。不得按结果改变抽签。第 0 块后单独重启进程，会重复后端冷启动，禁作速度排名。

## 读出合同

- `base.npz`、`base_view.npz`、`base_right.npz`、`camera.json` 取自 E076 输入，逐个核回 E073 zer 的原始字节。只从已选的训练照片取原生 x=[326,1607)、y=[408,793)，开方亮度，左右各 493,185 有效。光度训练再按 E073 左去左边、右去右边各 368 列，各 351,505。范围仅用于原光度代价，不能当作几何评价域。
- [train77_core.py](../../../05_算法代码/ellipsoid_gs/train77_core.py) 的独立 CPU 进程复用 R380 选择器，从 E076 `reason` 为 move、post_occluded、cascade 的非零 `proposed` 恢复候选。只在 plane 和 thin 重求四套选择并逐轮核原渲染，keep、volume、window 只重建原对照；image 和 sheet 只核已锁动作及计数。`cpu/角色/decision.npz` 中 reason 沿用 E076 原因，不是新判决。proposed 为筛后的输入步长，delta 为本次实际接受量（px）。`visibility.npz` 是按核行、左/右眼的原始与新场份额。`state.npz` 是 CPU 完整场，正定形状以联合坐标微分回写。
- [train77.py](../../../05_算法代码/ellipsoid_gs/train77.py) 对 11 角色各自保存 `ready/角色.npz` 的 p=(u左,v,d)、q=主动 wxyz、s=三对数半轴、a/c=透明度/灰度 logits 及 id、parent、born。每角色 `init.npz` 为真实训练器导出，`init_reload.npz` 为重新装载后再编码。**正式读取 `角色/init_view.npz` 左眼和 `角色/init_right.npz` 右眼**，含 image、alpha、z（米）。`*_native_*` 是重读前对照。`*_project.npz` 保留 q=(u左,v,d)、联合矩 G、世界协方差与深度秩，其中 q 在此文件指中心。`*_visibility.npz` 是 CPU 对首次导出及回读再编码场的独立合成检查。
- 训练路由由 `ready.json` 的 mapping、orders 指定。第 b 块的 `b{b}_角色/final_view.npz` 与 `final_right.npz` 为正式读出，`final.npz` 和 `final_reload.npz` 同上述定义。每次从原生副本恢复，不串联重复训练。`trace.npz` 含第 0 到 30 步五块及 30 次更新前 loss。`end.npz` 和 `history.npz` 保存终态及 Adam 历史。`b{b}.json` 含实际先后、计时、逐次子锁及前块指纹。第 0 步的 legacy 和 local3、共同对照 volume、window 无额外训练。未训练角色不借用他人终态。
