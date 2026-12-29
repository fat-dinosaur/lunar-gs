# E042　从 NASA POLAR 双目照片到可评分深度

[数据来源与边界](../../04_月球数据/polar/README.md) · [开发协议](../../06_实验与结果/protocols/E042_POLAR.md) · [实测和失败项](../../06_实验与结果/records/E042/README.md)

## 只重放公开统计

在仓库根目录运行下列 PowerShell 7 命令，目录名选未使用的路径。只需 Python 3.11 以上标准库。先生成六行表，再核对两件文件与公库中的散列。这个入口不联网，也不会读本机照片或扫描。

~~~powershell
$ErrorActionPreference = 'Stop'
function Invoke-PolarPython {
    conda run -n py312 python -B @args
    if ($LASTEXITCODE -ne 0) { throw 'E042 step failed' }
}
$record = '06_实验与结果/records/E042'
$code = '05_算法代码/polar'
$root = 'local/polar'
Invoke-PolarPython -S "$code/archive.py" "$root/public"
foreach ($file in 'trials.csv','summary.json') {
    if ((Get-FileHash "$root/public/$file").Hash -ne (Get-FileHash "$record/$file").Hash) {
        throw $file
    }
}
~~~

[archive.py](archive.py) 的 build() 按协议重查分母和各对判据，返回 rows、summary。它使用归档的预测、位姿和评分统计。仅在整理新版本、所有统计和代码都已提交时，才需额外指定 --manifest 生成新的版本记录。

## 从仪器文件复算

沿用上段变量。原运行使用 Windows、CPython 3.12.13、OpenCV 4.13.0、NumPy 1.26.4、requests 2.34.2，CPU 单线程，OpenCL 关闭。HTTP 服务须支持字节区间。默认共取约 113 MB，预留约 1.5 GB 存放原始切片、中间结果与评分参考。重复执行可沿用通过散列检查的 raw 和 scans，run、eval 与派生 JSON 另取新路径。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONUTF8 = '1'
Invoke-PolarPython "$code/fetch.py" images "$root/raw"
Invoke-PolarPython "$code/stereo.py" "$root/raw" "$root/run"
Invoke-PolarPython "$code/poses.py" "$root/run" "$root/poses.json"

function Compare-PolarOutput ($Path, $File) {
    if ((Get-FileHash $Path).Hash -ne (Get-FileHash "$record/$File").Hash) {
        throw "Different output $File"
    }
}
Compare-PolarOutput "$root/run/predictions.json" 'predictions.json'
Compare-PolarOutput "$root/poses.json" 'poses.json'
~~~

到此为止可以封存训练输入和算法输出。之后的评分使用独立路径，并强制匹配归档的影像与初值摘要。不同平台的数值实现和数组容器可能导致字节差异，若遇到签名不符先检查环境与逐数组差异，不用新文件覆盖公库原值。

~~~powershell
Invoke-PolarPython "$code/fetch.py" scans "$root/scans"
Invoke-PolarPython "$code/score.py" "$root/run" "$root/raw/stereo.calibration" "$root/scans" "$root/eval"
Compare-PolarOutput "$root/eval/scores.json" 'scores.json'
Invoke-PolarPython "$code/diagnose.py" "$root/run" "$root/eval" "$root/checks.json"
Compare-PolarOutput "$root/checks.json" 'checks.json'
~~~

这是复算次序。首次开发先做单站评分，之后才提出跨站检查。后者是[事后诊断](../../06_实验与结果/protocols/E042_追加.md)。diagnose.py 使用已签入的同一份照片姿态表和本地重算扫描，核对姿态表一致后才比较结果。

## 高斯训练接口

只向训练程序提供 run/inputs 内所选照片包、需要的 run/predictions 初值包与可选的 poses.json。相机系 x 向右、y 向下、z 向前，单位 m。整数 (u,v) 是像素中心，数组下标为 [v,u]。选定的灯位只描述曝光条件，不能据此推断光源在局部相机系中的严格方向。

| 文件 | 字段和约定 |
|---|---|
| run/inputs/A_30.npz 等六件 | left、right 是校正后 1216 × 1936 的 uint16 灰度。valid_left、valid_right 为布尔双线性支撑，roi 是预定左格矩形。建议以 DN/4095 作相对强度，另标 DN ≥4094 的高亮区。这不是辐照度标定。 |
| 同一输入包 | K 为两眼共用 3 × 3 针孔内参，baseline_m 是标量 b。fx=fy≈2073.6065 px，主点 (966.20965,600.08239) px，b≈0.30156027 m。裁剪时从主点减去左、上边距，缩放时用相应像素中心约定。 |
| run/predictions/A_30.npz 等 | disparity_px、depth_m 为 float32 视差和光轴深度，缺失用 NaN，不将视线长度当深度。直接用有限格初始化，需另行固定错误深度的处置方式。 |
| poses.json | 每个 B、C 条目的 pooled.transform 为齐次矩阵，将 PosA 校正左相机中的列向量变到目标站校正左相机。右眼变换在其左侧乘以 x 平移 −b 的矩阵。30 与 270 条目可分开使用，合并解用了两灯照片，不适用于声称另一灯完全留出的实验。 |
| eval/A.npz 等三件 | 只在评分阶段读。depth_m 为左格最近扫描 z，disparity_px 与之对应，q 为主评分域。评分时先保留整个 q 作覆盖分母，再报告算法共有位置及各自缺失。禁止将 q、投影参考或扫描边界用于挑选训练视窗。 |

用 NumPy 把初值还原为 PosA 校正左相机中的点，并组装 PosB 右眼外参。此例不访问评分目录。

~~~python
import json
from pathlib import Path
import numpy as np

root = Path("local/polar")
with np.load(root / "run/inputs/A_30.npz") as cam, np.load(root / "run/predictions/A_30.npz") as init:
    z = init["depth_m"]
    v, u = np.where(cam["roi"] & cam["valid_left"] & np.isfinite(z))
    ray = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(cam["K"]).T
    xyz = ray * z[v, u, None]
    left_to_right = np.eye(4)
    left_to_right[0, 3] = -cam["baseline_m"].item()

poses = json.loads((root / "poses.json").read_text(encoding="utf8"))
a_left_to_b_right = left_to_right @ np.array(poses["B"]["pooled"]["transform"])
~~~

只从照片得到的初值仍有米级错配，近景帧的遮挡也会随视角变化。对上游训练至少保留不动的同一初值对照，单独看可评覆盖、大误差占比和共同像素上的变化。跨站相对姿态是当前算法估计，不能当作外部精确定位。
