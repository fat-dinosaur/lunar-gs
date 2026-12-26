# R061　斜向位移与双行临界值的独立审稿

**建议保留两个核心结论，补齐适用条件后再投稿。** 检查的对象为 `fb1535ec5b825b4c4ac9d2bd335bdae92331e78f` 内 R058 的两项追加命题。这里只讨论给定核的前向模型，所有计算均为解析推导或人工例。未使用实拍、测高或新实验结果。

|审稿问题|判断与限制|推导及可复核记录|
|---|---|---|
|两帧中心差分条件数低于 1.0031，光流线性方程有零残差，能否断言方向正确？|不能。单个共享场可以同时解释正交的两种位移。指定线性解会错 90°，必须答题的任意估计器在这两种假设上的最坏角误差至少 45°。仍可有与两者点积都为正的方向。|[斜位移报告](OBLIQUE.md) · [计算](oblique.json)|
|真实光学张量的最小特征值趋零是否等价于条件数发散？|不等价。原构造额外满足精确的指定线性解，首帧条件数乘 $t^2$ 趋于 0.01649298617。去掉该项可使两帧真条件数都趋于 9，同时保留高离散对比和方向歧义。上界只约束共同场的采样点。|[梯度界与反例](OBLIQUE.md) · [渐近系数](limits.py)|
|双行 9 列和 17 列的四个临界值是否成立？|四项均通过，向外舍入后区间最宽 $1.11\times10^{-28}$。允许两世界取不同的有界可测场。若强制连续，只能逼近临界值。行列式证明需限定中心网格，任意正中心存在反例。|[距离报告](DISTANCE.md) · [四个区间](bounds.json) · [程序交叉检查](audit.json)|

**实际用途。** 这些结果可以否决只看局部条件数和一阶拟合残差的方向保证，也能量化某个特定目标对半格歧义的容忍度。斜位移的上界要配合可验证的真梯度下界使用，双行临界值要求固定的亮度、位置、行数和逐读数误差模型。两者都不能直接用于判定实际图像的歧义频率或地形误差。

## 复核顺序和独立性

[预案](PLAN.md) 在 `956eb82` 先固定。已知原作者公布的数值区间和活跃集合。先独立提交有理见证与严格核验 `932f9a5`、斜位移重算及反例 `f86f911`，再读作者实现和结果。

- [prove.py](prove.py) 只需 Python 标准库和 [witnesses.json](witnesses.json)。每组给出全域可行场和任意场都满足的对偶下界。区间证明不依赖求解器收敛或原作者的 Newton 证书。[seek.py](seek.py) 另用 SciPy、NumPy 和 mpmath 找回见证。
- [oblique.py](oblique.py) 直接解缩放后的复系数系统，使用解析传递函数和 115 位十进制工作精度。数值抽查仅用于发现错误。全段依据为报告中的解析推导及程序内有理常数界。
- [audit.py](audit.py) 对照固定 Git 版本，核对公开文件后只读复跑作者程序。原 `extension.py` 构造辐射和 `texture.render` 成像复用同一 `optical`，除与乘可能抵消同源误差。因此额外比对解析传递函数下的反滤波预算、差分和真梯度。两侧都采用给定的理想核，不能据此声称已独立验证实际相机响应。

## 从工作树顶层复跑

Windows PowerShell 7，在同一版本工作树执行。只检查四个距离证书时，将循环的文件列表缩为 `'prove.py'`。若上游文件已经改动，`audit.py` 会拒绝，独立证书仍可核验。

```powershell
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:BLIS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONUTF8='1'
$py='D:\conda\miniconda3\Scripts\conda.exe'
Push-Location -LiteralPath '06_实验与结果/reviews/R061'
try {
    foreach ($name in 'seek.py','prove.py','oblique.py','limits.py','audit.py') {
        & $py run --no-capture-output -n py312 python -B -X utf8 $name
        if ($LASTEXITCODE -ne 0) { throw $name }
    }
} finally {
    Pop-Location
}
```

已有记录时程序进行比对。搜索、整数证书和斜位移记录要求逐字节相同，作者浮点复跑使用数值容差。优化器版本差异可能改变搜索轨迹，核验已有证书无需重做搜索。
