# R408 · 复算与证据边界

[结果](README.md) · [轻量汇总](evidence.json) · [第一次诊断前登记](PLAN.md) · [后验扩展](FOLLOWUP.md)

## 可执行检查

仓库根，PowerShell 7 和原有 py312。`$CondaExe` 指本机 conda。只看公开材料执行前两条，第一条重算合成反例和独立双眼逐层核验，第二条查 11 行主表、分区合计及共同答守恒。

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS=$env:OMP_THREAD_LIMIT=$env:VECLIB_MAXIMUM_THREADS='1'
$env:PYTHONNOUSERSITE='1'
$r='06_实验与结果/reviews/R408'
$d='05_算法代码/ellipsoid_gs'
function Invoke-Diagnostic {
    & $CondaExe run --no-capture-output -n py312 python -B -X utf8 @args
    if ($LASTEXITCODE -ne 0) {throw '保留结果并检查'}
}
Invoke-Diagnostic "$r/rays.py"
Invoke-Diagnostic "$r/check.py"
```

本次实物只按以下顺序执行。`$Old` 为主库的封存 R403 根，`$Out` 为获准同级新目录 R408。已有目录拒绝重新创建，复算须在另获准的独立副本进行。未调用原训练入口或任何评价程序。

```powershell
Invoke-Diagnostic "$d/restart88.py" $Old $Out
foreach ($part in 'trace','pixels','mech','timeline','explain','report') {
    Invoke-Diagnostic "$d/restart88_$part.py" $Old $Out
}
Invoke-Diagnostic "$r/check.py" $Out
```

[起点与身份](../../../05_算法代码/ellipsoid_gs/restart88.py)先核 R403 双锁、训练程序与允许文件的散列。核 b0/b1 各自订单、seed 78、60 步、五学习率、共同起点、全体槽位和 O/H 身份。右域 [18,1905)×[34,418)，左域 [1184,1696)×[34,418)。掩膜数组之外不调用来源答案。整包只作流式 SHA-256，未开峰表或直接答案。未经许可的现场文件、实物路径和单点完整数据不入库。

[轨迹](../../../05_算法代码/ellipsoid_gs/restart88_trace.py)只映射取得 NPY 头，每次每条轨迹仅读一帧。核 61 帧有限性、根深正值、端点、逐帧固定项及 60 行记录；对 Adam 只核封存文件指纹，未重建反传。每帧第 0…11 列依次 u、v、D、四元数、三 log 标准差、透明度 logit、灰度 logit。`first` 的 loss/grad 为该次更新前的聚合值；其余为更新后首个发生的步号。`scale` 表示任意参数首次超过预定分辨尺度，s 表示三轴参数。`temporal.pass_count` 是超过该尺度的行数，各块允许重复计核。原始 p 的 D 是正修正视差，fB=733.423523692 px·m，右列 u−D+209.059。投影中的横坐标差不能当成正 D。

[原生像素](../../../05_算法代码/ellipsoid_gs/restart88_pixels.py)的 quant_mm 依次为最小、中位、90%、95%、99%、99.9%、最大。每一层均在共同答上取值。质量用读取时颜色导数的全训练域和，非每像素占比。另做比最大中心位移更局部的界，令 mᵢ 为两次存档质量均值、a 为两次较小覆盖，Dₓ 是某格绝对轴深差（mm），dᵢ 是同一核中心轴深差（mm）。以 L 表示共同答中换权项绝对值之和，则对于 t>0 与 K≥0，

$$
L\ge \sum_x\min(1,a_x/t)(D_x-K)_+ - \sum_i m_i(d_i-K)_+/t.
$$

因为中心项的绝对值最多为 K 加两组平均归一权对 (dᵢ−K)₊ 的加权和，而较小覆盖乘平均归一权不超过两次未归一权均值。所用 t,K 只在固定诊断网格上取最紧界，不换分母。乘积和质量存在数值误差，故为条件量。photo 右眼网格界为 717.380 mm，弱于正文只用最大根差的 722.187 mm；即使将扣除项放大一倍，条件占比仍为 80.52%。不能宣称每种界一定有信息。

[射线分解](../../../05_算法代码/ellipsoid_gs/restart88_mech.py)调用[独立 CPU 近似](rays.py)。常规样本用 `linspace(0,n−1,1024,dtype=int64)` 取行优先共同点，压力样本按绝对差降序取 128，可重合，绝不拼成独立样本。固定顺序只在相同末态候选层间更换排列，按行号破同深平局，保留早停。常规、压力和删层后的无答分别统计。手算相同亮度同覆盖、中心不动反例得到 4.526316 和 24.736843 m。双眼各 96 条人工射线与独立逐核比较，亮度、覆盖、轴深最大差约 9.83×10⁻⁷、1.41×10⁻⁶、4.27×10⁻⁶ m（仅轴深有量纲）。人工结果不是实物误差上界。

[时间定位](../../../05_算法代码/ellipsoid_gs/restart88_timeline.py)由保存的参数重建近似物理状态和半径。首末步也走此分支，故末步结果可能与直接读物理场略有差异。[额外置换](../../../05_算法代码/ellipsoid_gs/restart88_explain.py)只在已选末态上替换对应参数，不修改封存场。`q10` 等的 10 指初始 Z≥10 m。相机、探针和另一份场固定。每对的第一个数是 0 取 1，第二个是 1 取 0。每项附共同答减少量和同址原生值；极值反查点不并入 8,192 的统计。CPU 近似与硬件的融合乘加、排序、指数、足迹边缘和截停会有差别，尤其不把小量差当作位级验证。[轻量发布](../../../05_算法代码/ellipsoid_gs/restart88_report.py)排除像素与根标识。`check.py` 比对本地汇总时略去运行时间；本次核对的是同次输出和公开副本，未将其当作第二次独立实物试验。
