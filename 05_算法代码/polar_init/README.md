# E044　同覆盖的传统双目修正

[预案和判据](../../06_实验与结果/protocols/E044_POLAR.md) · [数据角色](../../06_实验与结果/protocols/E044.json) · [记录与局限](../../06_实验与结果/records/E044/) · [E042 相机和数据](../polar/README.md)

用局部面代替可疑初值，原来有深度的格全部保留，原来空缺的格仍空缺。plane 仅检查初值的邻域一致性。photo 再核左右一致性、纹理及相关峰，用亚像素重估后的支点拟合。edge 只在原视差贴近两端时采用 plane。所有方法在单对校正图像上运算，同一机位另一灯的照片也不读入这对的估计。

## 复算顺序

在仓库根目录使用 PowerShell 7。公开摘要只需 Python 3.11 以上标准库。下列命令逐字节核对六行表与汇总，使用新建目录。原环境为 E042 相同的 Windows、Python 3.12.13、NumPy 1.26.4、OpenCV 4.13.0，完整复算还须具备 E042 的 Python 依赖。OpenCV 关闭 OpenCL，单线程。无 GPU。

~~~powershell
$ErrorActionPreference = 'Stop'
function Invoke-InitPython {
    conda run -n py312 python -B @args
    if ($LASTEXITCODE -ne 0) { throw 'E044 运行失败' }
}
$code = '05_算法代码/polar_init'
$rec = '06_实验与结果/records/E044'
$out = 'local/polar_init_replay'
function Compare-InitFile ($Path, $Name) {
    if ((Get-FileHash $Path).Hash -ne (Get-FileHash "$rec/$Name").Hash) { throw $Name }
}
Invoke-InitPython -S "$code/archive.py" "$out/public"
foreach ($file in 'summary.json','trials.csv') { Compare-InitFile "$out/public/$file" $file }
~~~

[archive.py](archive.py) 的 build() 只从公开的 E042、E044 输入签名与评分统计重算。另加 --manifest 仅用于整理论证记录，要求源文件已提交。真正的影像重放沿用核验过的 [E042](../polar/README.md) 本地 run 目录。下面的预测入口无需扫描目录。若父目录另存，替换 $polar 即可。切勿覆盖原件和初次输出。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENCV_FOR_THREADS_NUM = '1'
$env:OPENCV_OPENCL_RUNTIME = 'disabled'
$env:PYTHONUTF8 = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$polar = 'local/polar'
Invoke-InitPython "$code/test_synthetic.py" -v
Invoke-InitPython "$code/predict.py" "$polar/run" "$out/run"
Compare-InitFile "$out/run/predictions.json" 'predictions.json'
~~~

到这里可以把输入和初值交给后续方法。完成所有预测冻结后再单独评分，使用 E042 已核验的 eval。评分入口首先核对全部输入及输出签名，在读取每个参考前检查其文件散列，并逐一复核 E042 的原样分母和误差。不在线下载。数组容器、库或平台改变可能造成字节差异，遇到不符先保留并核验原环境。

~~~powershell
Invoke-InitPython "$code/score.py" "$polar/run" "$out/run" "$polar/eval" "$out/scores.json"
Compare-InitFile "$out/scores.json" 'scores.json'
Invoke-InitPython "$code/diagnose.py" "$polar/run" "$out/run" "$polar/eval" "$out/diagnosis.json"
Compare-InitFile "$out/diagnosis.json" 'diagnosis.json'
~~~

最后两行是[首评后追加的失败诊断](../../06_实验与结果/protocols/E044_诊断.md)，不参与预测。主评分表中的形状统计采用右、下相距 16 px 的所有同域有向边，强变化边按参考绝对视差变化 ≥ 4 px 选取，仅在评分阶段使用。

## 给高斯重建的接口

用 E042 的同名 run/inputs 包和本次 run/predictions 包。主字段与 E042 兼容，光轴深度按左目像素中心索引。无须访问评分域。例中只选一对，六个名称见[角色表](../../06_实验与结果/protocols/E044.json)。

~~~python
from pathlib import Path
import numpy as np

photo = Path("local/polar_init_replay/run/predictions/A_30.npz")
with np.load("local/polar/run/inputs/A_30.npz") as cam, np.load(photo) as init:
    z = init["depth_m"]
    v, u = np.where(cam["roi"] & np.isfinite(z))
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(cam["K"]).T
    xyz_m = rays * z[v, u, None]
~~~

| 相对于 E044 的 run 目录 | 数组（均为 1216 × 1936，[v,u]） |
|---|---|
| predictions/每对.npz | disparity_px、depth_m 为 float32，单位 px 和 m，缺失为 NaN。x 向右、y 向下、z 向前。 |
| 同一包 | anchor 为通过检验的支点，reverse_border 为超出反向完整搜索域的原有效位置，protected 为保留支点值的阶跃保护，fallback 为退回原值，均为 bool。 |
| 同一包 | radius_px 为 uint16，表示曾采用的方窗半径，包括阶跃保护位置。0 表示原输入空缺或回退。 |
| controls/每对.npz | edge_px 和 plane_px 为两个对照的 float32 视差，光轴深度用 E042 的 K[0,0] × baseline_m 除以相应视差。 |

支点、半径和回退标志不表示精度置信界。若只用部分点训练，另记训练输入覆盖和最终预测覆盖，对照也要走相同采样步骤。不要把仅支点得分当作原覆盖成绩。
