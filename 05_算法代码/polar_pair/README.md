# E046　同站双灯传统立体

[预案](../../06_实验与结果/protocols/E046_同站双灯.md) · [补充检查](../../06_实验与结果/protocols/E046_边缘复核.md) · [结果](../../06_实验与结果/records/E046/) · [原图与标定](../polar/README.md)

## 公开统计重放

从仓库根目录运行，输出目录选不存在的路径。只重放统计需 Python 3.12 标准库。命令使用 Windows PowerShell 7 和 py312。完整复算同 E042 使用 NumPy 1.26.4、OpenCV 4.13.0，单线程 CPU。

~~~powershell
$ErrorActionPreference = 'Stop'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONUTF8 = '1'
function Invoke-PairPython {
    conda run -n py312 python -B @args
    if ($LASTEXITCODE -ne 0) { throw 'E046 failed' }
}
$base = 'local/polar'
$code = '05_算法代码/polar_pair'
$out = 'local/E046'
$rec = '06_实验与结果/records/E046'
function Compare-PairRecord ($File, $Name) {
    if ((Get-FileHash $File).Hash -ne (Get-FileHash "$rec/$Name").Hash) { throw $Name }
}
Invoke-PairPython -S "$code/archive.py" "$out/public"
foreach ($f in 'summary.json','trials.csv') { Compare-PairRecord "$out/public/$f" $f }
~~~

[archive.py](archive.py) 的 build() 从分区统计与转移计数构造 15 行主比较。重查 E042 的两类分母、各分区的样本数、误差一阶与二阶矩、覆盖和错格转移。--manifest 只在提交全部输入后用于归档。此重放不读取照片或扫描。另用下段复算才能检验输入到预测和评分的算法。

## 从校正照片复算

先按 [E042](../polar/README.md) 准备 run/inputs 和 run/predictions。单独复用时可把 $base 改为已有 E042 本地输出根目录，仅读取两个照片相关目录和后续独立评分目录。预留约 300 MB 存放本次预测。签名不符时核对版本、平台和数组差异，保留原冻结值。

~~~powershell
Invoke-PairPython "$code/checks.py"
Invoke-PairPython "$code/registration.py" "$base/run" "$out/registration.json"
Invoke-PairPython "$code/edges.py" "$base/run" "$out/edges.json"
foreach ($f in 'registration.json','edges.json') { Compare-PairRecord "$out/$f" $f }
Invoke-PairPython "$code/predict.py" "$base/run" "$out/predictions"
Compare-PairRecord "$out/predictions/predictions.json" 'predictions.json'
~~~

[checks.py](checks.py) 对照逐窗线性插值与协方差计算，测试 2 px 和 1 m 边界、分块及反向损伤，验证公开统计拒绝计数不一致。[registration.py](registration.py) 与 [edges.py](edges.py) 的结果只作几何诊断。算法 [predict.py](predict.py) 不读取配准结果及任何扫描量。

**可复用初值。** 传入同一机位 A、B 或 C 的校正照片和下列所需的预测包。每个 npz 和 E042 兼容，键为 disparity_px、depth_m，1216 行 × 1936 列 float32，缺失为 NaN。T 为左图 400 ≤ u < 1904、32 ≤ v < 1184。数组 [v,u] 与整数像素中心对应。用同站 inputs 的 K、baseline_m 和有效掩膜，z 沿光轴向前为正，单位 m。两灯图像都参与了双灯预测，不能再把其中一灯宣称为留出检查。

| 例子 | 含义 |
|---|---|
| E042 的 run/predictions/A_30.npz、A_270.npz | L 与 R 两个单灯输入，均在左眼视角 |
| 本次 predictions/A_P.npz、A_S.npz | 按 30° 或 270° 优先，以另一灯填洞 |
| predictions/A_F.npz | 置信融合。近视差取均值，冲突时用两灯的左右窗得分选单灯 |
| predictions/A_J.npz | 两灯联合 SGBM，仅保留直接匹配的输出 |
| predictions/A_H.npz | 主对手 T1，先用 J，缺失才回退 F |

冻结后方可向评分程序提供 E042 的 eval。评分逐个核对 15 个新包与 12 个旧包的 SHA-256、深度换算和候选支持关系，再核验三站参考包签名。地形参考、评分区、失败点和后续统计均不得用于反向选点或训练。

~~~powershell
Invoke-PairPython "$code/score.py" "$base/run" "$out/predictions" "$base/eval" "$out/eval"
foreach ($f in 'scores.csv','pairs.csv','counterexamples.json') {
    Compare-PairRecord "$out/eval/$f" $f
}
~~~
