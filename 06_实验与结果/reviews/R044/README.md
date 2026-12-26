# R044　正权矩数值复核与有限像元反向更新

**建议大修。** [E015](../../replication/E015/README.md) 的四项原判据通过。九法结果可逐字节重放，独立复步也支持正权实现。值得进一步审查的是有限格距下的反演。一个平面、八个无噪声像元、完全匹配的核，真实升高 10 mm，原九法的第一次更新全部向下。正权法给出 −6.395 mm。用相同格点的带限重建处理该例，更新为 +9.447 mm，代价是允许负权。另一个案例把可归于像方模糊失配的方向错误单独分离出来。

[原预言](PREDICTIONS.md)在运行前提交于 8533d79，已知作者概述和主结论。第一轮后新增[匹配核预言](extension.md)，于 2b457df 提交后才运行该例。逐法压力、幅度区间和带限对照属于事后分析。复核基线为 4239567。只用公开开发表和自造解析数据。以下是内部审稿证据，未检验实际月面、推扫相机、噪声或测高精度。

## 审稿判断

| 问题 | 判断 |
|---|---|
| 实现与规则是否相符 | [数值审计](audit.md)核对 19,440 个键、360 行分层、72 行阶次、165 行差分和全部原始输出摘要。原定中心值与导数斜率为 3.99454、3.93230。 |
| 导数正确吗 | [独立程序](reference.py)用射线与二次曲面求交、复步投影、带归一化截距的十元独立方程。9,720 次正权求积均通过。与归档比较，值和导数最大绝对差分别为 1.10e−13、4.90e−14 以内。 |
| 同物方核、无噪声是否保证方向 | [匹配核反例](cases.md#匹配核也能反向)中 20° 斜视、低于两种采样的奈奎斯特频率、最大协方差条件数 3.964 以内。八个像元一起反号。高低频各自方向正确，合成后强弱次序反转。提高面积求积阶数仍反号，固定物理宽度、加密地面格后恢复。 |
| 相机误差如何进入 | [模糊失配反例](cases.md#像方模糊引入两种失误)中 60° 斜视使圆形像方高斯在地面上的两个轴宽相差一倍。即使精确计算 E015 的连续物方核，八个响应也可全反。原材料还给出导数向量内积为正、零点偏移却压过信号的另一种失误。 |

建议将初始亮度偏差在模型导数上的投影、导数向量内积、单步真实损失、拒绝率和有效带宽纳入下一轮多像元设计。优先固定物理像元和模糊宽度，再单独加密表示格。对照须说明是否可读邻接、恢复相位、读取精确交点或引入频谱先验。没有材料带宽与模型偏差的安全界前，不应将这些阶次写作可靠的高度下降方向保证。

## 复核入口

从工作树根目录执行，Python 3.12.13，NumPy 1.26.4，CPU 单线程。下列命令只读仓库文件并打印结果。无需创建新训练目录。

~~~powershell
$p = '06_实验与结果/reviews/R044'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
foreach ($phase in 'audit','pressure') {
    $scripts = if ($phase -eq 'audit') { 'tables','geometry','replay' } else { 'oblique','sampling','controls','spectral' }
    $lines = foreach ($item in $scripts) {
        "=== $item.py ==="
        & $conda run --no-capture-output -n py312 python -B "$p/$item.py"
        if ($LASTEXITCODE -ne 0) { throw "failed $item" }
    }
    $expected = Get-Content -LiteralPath "$p/$phase.txt"
    if (($lines -join "|") -cne ($expected -join "|")) { throw "output changed $phase" }
}
~~~

对照 [audit.txt](audit.txt)、[pressure.txt](pressure.txt) 和 [oblique.csv](oblique.csv)。逐字节校验面向同环境。更换数值库后应先核对容差与逐项差异。代码中的断言须启用。这里的控制台结果按 UTF-8 文本行比较。
